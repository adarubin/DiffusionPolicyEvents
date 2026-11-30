def target_stratum_summary(rows):
    """Descriptive breakdown only; every target still participates in ordinary epsilon MSE."""
    result={}
    for label,padded in [('fully_recorded',False),('endpoint_repeated',True)]:
        selected=[r for r in rows if (r['recorded_target_slots']<16)==padded]
        demos={}
        for row in selected:demos.setdefault(row['demo_id'],[]).append(row['loss'])
        result[label]={'rows':len(selected),'demos':len(demos),
            'demo_mean':float(np.mean([np.mean(v) for v in demos.values()])) if demos else None}
    return result

def stable_seed(*parts):
    return int(hashlib.sha256('|'.join(map(str, parts)).encode()).hexdigest()[:15], 16)

def fixed_draw(batch, draw=0, forced_t=None):
    # One CPU generator per sample. Results do not depend on batch ordering/size.
    noise, timesteps = [], []
    for demo, index in zip(batch['demo_id'], batch['local_index'].tolist()):
        gen = torch.Generator().manual_seed(stable_seed(CFG['validation_seed'], demo, index, draw))
        noise.append(torch.randn((16, 7), generator=gen))
        t = int(torch.randint(CFG['diffusion_steps'], (1,), generator=gen)) if forced_t is None else forced_t
        timesteps.append(t)
    return torch.stack(noise).to(DEVICE), torch.tensor(timesteps, device=DEVICE, dtype=torch.long)

@torch.inference_mode()
def evaluate(model, dataset, indices=None, draws=None, crop_mode='center', use_amp=None, forced_t=None):
    was_training = model.training
    model.eval()
    rows = []
    indices = list(range(len(dataset))) if indices is None else list(indices)
    draws = CFG['validation_draws'] if draws is None else draws
    try:
        with isolated_rng():
            for start in range(0, len(indices), CFG['eval_batch']):
                ids = indices[start:start+CFG['eval_batch']]
                # Crop RNG is keyed by sample, not batch, for diagnostics too.
                items = [dataset.get(i, crop_mode, random.Random(stable_seed(CFG['diagnostic_seed'], *dataset.samples[i]))) for i in ids]
                batch = to_device(default_collate(items))
                with autocast(use_amp):
                    condition = model.encode_observation(batch)
                for draw in range(draws):
                    noise, ts = fixed_draw(batch, draw, forced_t)
                    noisy = DIFFUSION.add_noise(batch['actions'], noise, ts)
                    with autocast(use_amp):
                        prediction = model.unet(noisy, condition, ts)
                    losses = (prediction.float()-noise).square().mean((1, 2)).cpu().tolist()
                    local_ids = batch['local_index'].cpu().tolist()
                    timestep_ids = ts.cpu().tolist()
                    if not all(math.isfinite(v) for v in losses):
                        raise FloatingPointError('Non-finite deterministic validation loss')
                    for j, value in enumerate(losses):
                        rows.append({'demo_id': batch['demo_id'][j], 'sample': int(local_ids[j]),
                                     'draw': draw, 'timestep': int(timestep_ids[j]), 'loss': value,
                                     'recorded_target_slots':int(CACHE[batch['demo_id'][j]]['action_is_recorded'][local_ids[j]].sum())})
    finally:
        model.train(was_training)
    per_demo = {}
    for row in rows:
        per_demo.setdefault(row['demo_id'], []).append(row['loss'])
    per_demo = {d: float(np.mean(v)) for d, v in per_demo.items()}
    return {'sample_mean': float(np.mean([r['loss'] for r in rows])),
            'demo_mean': float(np.mean(list(per_demo.values()))),
            'demo_std': float(np.std(list(per_demo.values()), ddof=1)) if len(per_demo) > 1 else 0.,
            'per_demo': per_demo, 'rows': rows, 'target_strata':target_stratum_summary(rows)}

def evenly_spaced_by_demo(dataset, count):
    groups = {}
    for i, (demo, _) in enumerate(dataset.samples):
        groups.setdefault(demo, []).append(i)
    return [ids[j] for ids in groups.values() for j in sorted(set(np.linspace(0, len(ids)-1, min(count, len(ids))).astype(int).tolist()))]

TRAIN_DIAG_INDICES = evenly_spaced_by_demo(train_eval_dataset, CFG['diagnostic_train_per_demo'])
PROFILE_INDICES = evenly_spaced_by_demo(val_dataset, CFG['profile_samples_per_val_demo'])

def write_csv(path, rows):
    path = Path(path)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
        if keys:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader(); writer.writerows(rows)
    os.replace(tmp, path)

class EarlyStopping:
    def __init__(self):
        self.reference = None
        self.bad_checks = 0
    def observe(self, metric, step):
        if self.reference is None or metric < self.reference-CFG['early_stop_min_delta']:
            self.reference, self.bad_checks = metric, 0
        else:
            self.bad_checks += 1
        return CFG['early_stop_enabled'] and step >= CFG['early_stop_min_step'] and self.bad_checks >= CFG['early_stop_patience']
    def state_dict(self):
        return {'reference': self.reference, 'bad_checks': self.bad_checks}
    def load_state_dict(self, state):
        self.reference, self.bad_checks = state['reference'], state['bad_checks']


def common_validation_mean(evaluation):
    assert all(d in evaluation['per_demo'] for d in COMMON_VAL_IDS)
    return float(np.mean([evaluation['per_demo'][d] for d in COMMON_VAL_IDS]))
