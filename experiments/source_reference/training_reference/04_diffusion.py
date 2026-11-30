def cosine_betas(num_steps, max_beta=.999):
    # Same alpha_bar and cap as diffusers betas_for_alpha_bar / squaredcos_cap_v2.
    def alpha_bar(t):
        return math.cos((t + .008) / 1.008 * math.pi / 2) ** 2
    return np.asarray([min(1-alpha_bar((i+1)/num_steps)/alpha_bar(i/num_steps), max_beta)
                       for i in range(num_steps)], dtype=np.float64)

class DDPMScheduler:
    def __init__(self, device):
        self.betas = torch.tensor(cosine_betas(CFG['diffusion_steps'], CFG['max_beta']), dtype=torch.float32, device=device)
        self.alphas = 1-self.betas
        self.abar = self.alphas.cumprod(0)
        self.prev = torch.cat([torch.ones(1, device=device), self.abar[:-1]])
        self.variance = (self.betas * (1-self.prev) / (1-self.abar)).clamp_min(1e-20)
    def add_noise(self, clean, noise, t):
        return self.abar[t].sqrt()[:, None, None] * clean + (1-self.abar[t]).sqrt()[:, None, None] * noise
    def step(self, epsilon, t, x, generator=None):
        # Full 100-step DDPM, epsilon prediction, fixed_small variance; no x0 clipping.
        x0 = (x - (1-self.abar[t]).sqrt() * epsilon.float()) / self.abar[t].sqrt()
        mean = (self.betas[t] * self.prev[t].sqrt() / (1-self.abar[t])) * x0
        mean = mean + ((1-self.prev[t]) * self.alphas[t].sqrt() / (1-self.abar[t])) * x
        if t == 0:
            return x0  # Exact t=0 posterior; avoid FP32 cancellation drift.
        noise = torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype)
        return mean + self.variance[t].sqrt() * noise

DIFFUSION = DDPMScheduler(DEVICE)
assert float(DIFFUSION.abar[-1]) < 1e-6, 'Cosine schedule regression: terminal noise must dominate.'

def lr_factor(completed_steps):
    # LR used by the NEXT successful update; skip incidents do not advance it.
    update_number = completed_steps + 1
    if update_number <= CFG['warmup_steps']:
        return update_number / CFG['warmup_steps']
    p = min((update_number-CFG['warmup_steps']) / (CFG['lr_schedule_steps']-CFG['warmup_steps']), 1.)
    return CFG['min_lr_ratio'] + (1-CFG['min_lr_ratio']) * .5 * (1+math.cos(math.pi*p))

def make_optimizer(model):
    encoder, policy = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (encoder if name.startswith(('agentview_encoder', 'wrist_encoder')) else policy).append(p)
    assert encoder and policy and len({id(p) for p in encoder+policy}) == len(encoder)+len(policy)
    return torch.optim.AdamW([
        {'params': policy, 'lr': CFG['policy_lr'], 'name': 'policy'},
        {'params': encoder, 'lr': CFG['encoder_lr'], 'name': 'encoder'}],
        betas=tuple(CFG['adam_betas']), eps=CFG['adam_eps'], weight_decay=CFG['weight_decay'], foreach=False)

def make_scaler():
    return torch.amp.GradScaler('cuda', enabled=CFG['amp'], init_scale=CFG['initial_amp_scale'])

def backoff_scaler(scaler):
    if scaler.is_enabled():
        scaler.scale(torch.ones((), device=DEVICE))
        scaler.update(new_scale=max(scaler.get_scale()/2., 1.))

def autocast(enabled=None):
    return torch.autocast('cuda', dtype=torch.float16, enabled=CFG['amp'] if enabled is None else enabled)

@torch.no_grad()
def update_ema(ema, model, completed_steps):
    decay = min(CFG['ema_max_decay'], 1-(1+completed_steps/CFG['ema_inv_gamma'])**(-CFG['ema_power']))
    for dst, src in zip(ema.parameters(), model.parameters()):
        dst.lerp_(src.detach(), 1-decay)
    # Buffers are copied, including integer counters. They are never silently left stale.
    for dst, src in zip(ema.buffers(), model.buffers()):
        dst.copy_(src)
    return decay

def capture_rng():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()}

def restore_rng(state):
    random.setstate(state['python']); np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch']); torch.cuda.set_rng_state_all(state['cuda'])

@contextlib.contextmanager
def isolated_rng():
    state = capture_rng()
    try:
        yield
    finally:
        restore_rng(state)

def trainable_finite(model):
    # Includes EMA parameters (requires_grad=False) and floating point buffers.
    flags = [torch.isfinite(v).all() for v in model.state_dict().values() if v.is_floating_point()]
    return bool(torch.stack(flags).all().item())

def bn_snapshot(model):
    return {n: b.detach().clone() for n, b in model.named_buffers()}

def assert_bn_frozen(model, before=None):
    assert all(not m.training for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm))
    if before is not None:
        assert all(torch.equal(before[n], b) for n, b in model.named_buffers()), 'BatchNorm buffers changed.'

@torch.inference_mode()
def sample_actions(model, batch, seed=0):
    model.eval()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    x = torch.randn((len(batch['actions']), 16, 7), device=DEVICE, generator=gen)
    with autocast():
        cond = model.encode_observation(batch)
    for t in range(CFG['diffusion_steps']-1, -1, -1):
        ts = torch.full((len(x),), t, device=DEVICE, dtype=torch.long)
        with autocast():
            eps = model.unet(x, cond, ts)
        x = DIFFUSION.step(eps, t, x, gen)
        assert torch.isfinite(x).all(), f'Non-finite sampled action at diffusion step {t}'
    return x * torch.tensor(act_std, device=DEVICE) + torch.tensor(act_mean, device=DEVICE)


def model_fingerprint(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
