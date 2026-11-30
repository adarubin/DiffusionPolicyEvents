# Disposable model: test actual CUDA forward/backward, one AdamW update, EMA,
# frozen BN buffers, deterministic validation, scheduler, and save/load behavior.
# Then DELETE everything. Fresh production initialization is in the training cell.
def run_preflight():
    report = {'utc': utc_now(), 'run_id': RUN_ID, 'checks': {}, 'runtime': RUNTIME}
    seed_everything(CFG['seed'])
    probe = VisualConditionedDiffusionPolicy().to(DEVICE).train()
    report['initial_model_sha256'] = model_fingerprint(probe)
    ema_probe = copy.deepcopy(probe).eval().requires_grad_(False)
    optimizer_probe = make_optimizer(probe)
    scaler_probe = make_scaler()
    before_bn = bn_snapshot(probe)
    assert_bn_frozen(probe)
    assert all(p.requires_grad == ('.layer4.' in n) for n, p in probe.named_parameters()
               if n.startswith(('agentview_encoder', 'wrist_encoder')))
    batch = batch_from(train_eval_dataset, range(CFG['micro_batch']), 'center')
    assert batch['proprio'].shape == (CFG['micro_batch'], 36)
    assert batch['actions'].shape == (CFG['micro_batch'], 16, 7)
    assert batch['agentview'].shape == (CFG['micro_batch'], 2, 3, CFG['crop_size'], CFG['crop_size'])
    noise, ts = fixed_draw(batch)
    noisy = DIFFUSION.add_noise(batch['actions'], noise, ts)
    start = time.perf_counter()
    optimizer_probe.zero_grad(set_to_none=True)
    for _ in range(CFG['accumulation']):
        with autocast():
            prediction = probe.predict_noise(batch, noisy, ts)
            loss = F.mse_loss(prediction.float(), noise) / CFG['accumulation']
        assert torch.isfinite(loss)
        scaler_probe.scale(loss).backward()
    scaler_probe.unscale_(optimizer_probe)
    norm = torch.nn.utils.clip_grad_norm_([p for p in probe.parameters() if p.requires_grad], CFG['grad_clip_norm'], error_if_nonfinite=True)
    assert float(norm) > 0
    scaler_probe.step(optimizer_probe); scaler_probe.update()
    optimizer_probe.zero_grad(set_to_none=True)
    update_ema(ema_probe, probe, 1)
    assert_bn_frozen(probe, before_bn)
    assert all(torch.equal(a, b) for a, b in zip(probe.buffers(), ema_probe.buffers()))
    assert trainable_finite(probe)
    torch.cuda.synchronize()
    report['checks']['cuda_backward_optimizer_ema_bn'] = 'PASS'
    report['one_optimizer_step_benchmark_seconds'] = time.perf_counter()-start
    report['benchmark_note'] = f"One disposable {CFG['accumulation']}x{CFG['micro_batch']} accumulation block; cold start, not sustained throughput."
    report['peak_allocated_gib'] = torch.cuda.max_memory_allocated()/2**30
    # Actual model gradients: FP32 batch of 16 vs four chunks of 4.
    # BN statistics are frozen and GroupNorm acts per sample, so grouping should agree numerically.
    optimizer_probe.zero_grad(set_to_none=True)
    with autocast(False):
        full_loss = F.mse_loss(probe.predict_noise(batch, noisy, ts).float(), noise)
    full_loss.backward()
    full_grads = [p.grad.detach().clone() for p in probe.parameters() if p.requires_grad]
    optimizer_probe.zero_grad(set_to_none=True)
    for lo in range(0, len(noise), 4):
        hi = min(lo+4, len(noise))
        sub = {k: (v[lo:hi] if torch.is_tensor(v) or isinstance(v, list) else v) for k,v in batch.items()}
        with autocast(False):
            part_loss = F.mse_loss(probe.predict_noise(sub, noisy[lo:hi], ts[lo:hi]).float(), noise[lo:hi])
        (part_loss*(hi-lo)/len(noise)).backward()
    diffs = torch.stack([(p.grad-g).float().square().sum() for p,g in zip(
        [p for p in probe.parameters() if p.requires_grad], full_grads)]).sum().sqrt()
    denom = torch.stack([g.float().square().sum() for g in full_grads]).sum().sqrt().clamp_min(1e-12)
    gradient_relative_error = float(diffs/denom)
    assert gradient_relative_error < 1e-3, gradient_relative_error
    report['checks']['real_model_microbatch_gradient_agreement'] = 'PASS'
    report['gradient_partition_relative_error'] = gradient_relative_error
    del full_grads
    optimizer_probe.zero_grad(set_to_none=True)
    # Fixed evaluation repeats without advancing global RNG state.
    rng_before = torch.get_rng_state().clone()
    a = evaluate(ema_probe, val_dataset, range(4), draws=1)
    b = evaluate(ema_probe, val_dataset, range(4), draws=1)
    assert abs(a['sample_mean']-b['sample_mean']) < 1e-7
    assert torch.equal(rng_before, torch.get_rng_state())
    report['checks']['repeatable_validation'] = 'PASS'
    original_eval_batch = CFG['eval_batch']
    try:
        CFG['eval_batch'] = 4
        small_eval = evaluate(ema_probe, val_dataset, range(min(20,len(val_dataset))), draws=1)
        CFG['eval_batch'] = original_eval_batch
        large_eval = evaluate(ema_probe, val_dataset, range(min(20,len(val_dataset))), draws=1)
        assert abs(small_eval['sample_mean']-large_eval['sample_mean']) < 2e-4
        report['checks']['validation_batch_partition_agreement'] = 'PASS'
    finally:
        CFG['eval_batch'] = original_eval_batch
    # Analytic diffusion checks: terminal prior and exact epsilon inversion at t=0.
    sample0 = DIFFUSION.add_noise(batch['actions'], noise, torch.zeros_like(ts))
    recovered = DIFFUSION.step(noise, 0, sample0)
    torch.testing.assert_close(recovered, batch['actions'], rtol=2e-4, atol=2e-4)
    assert 0 < float(DIFFUSION.abar[-1]) < 1e-6
    report['checks']['ddpm_terminal_and_t0'] = 'PASS'
    # Stateful shuffle roundtrip is tested across an epoch boundary.
    stream = BatchStream(7, 42)
    stream.next_indices(6)
    saved_stream = stream.state_dict()
    expected = stream.next_indices(11)
    restored = BatchStream(7, 123); restored.load_state_dict(saved_stream)
    assert restored.next_indices(11) == expected
    report['checks']['sampler_resume'] = 'PASS'
    # Lightweight real torch serialization/RNG/optimizer test, independent of policy model size.
    tiny = nn.Linear(2, 1).to(DEVICE)
    tiny_opt = torch.optim.AdamW(tiny.parameters(), lr=.001)
    tiny(torch.ones(2, 2, device=DEVICE)).sum().backward(); tiny_opt.step(); tiny_opt.zero_grad()
    p = Path('/content') / ('nb05-preflight-' + uuid.uuid4().hex + '.pt')
    torch.save({'model': tiny.state_dict(), 'optimizer': tiny_opt.state_dict(), 'rng': capture_rng()}, p)
    payload = torch.load(p, map_location='cpu', weights_only=False)
    twin = nn.Linear(2, 1).to(DEVICE); twin.load_state_dict(payload['model'])
    twin_opt = torch.optim.AdamW(twin.parameters(), lr=.001); twin_opt.load_state_dict(payload['optimizer'])
    for module, opt in [(tiny, tiny_opt), (twin, twin_opt)]:
        module(torch.ones(2, 2, device=DEVICE)).sum().backward(); opt.step(); opt.zero_grad()
    for left, right in zip(tiny.parameters(), twin.parameters()):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    restore_rng(payload['rng']); r1 = torch.randn(4, device=DEVICE)
    restore_rng(payload['rng']); r2 = torch.randn(4, device=DEVICE)
    assert torch.equal(r1, r2)
    p.unlink()
    report['checks']['checkpoint_optimizer_rng_roundtrip'] = 'PASS'
    # Independent arithmetic check for the 1/accumulation loss scaling.
    tiny_opt.zero_grad(); twin_opt.zero_grad()
    x = torch.tensor([[1., 2.], [3., -1.], [2., 1.], [-2., 4.]], device=DEVICE)
    tiny(x).square().mean().backward()
    for micro_x in x.chunk(2):
        (twin(micro_x).square().mean()/2).backward()
    for left, right in zip(tiny.parameters(), twin.parameters()):
        torch.testing.assert_close(left.grad, right.grad, rtol=2e-5, atol=2e-5)
    report['checks']['gradient_accumulation_scaling'] = 'PASS'
    # Exercise the actual generation publisher/loader with a tiny trusted payload.
    # Its files are isolated from production RUN_DIR and deleted afterward.
    global RUN_DIR
    production_dir = RUN_DIR
    test_dir = Path('/content') / ('nb05-checkpoint-test-' + uuid.uuid4().hex)
    try:
        RUN_DIR = test_dir
        test_dir.mkdir()
        test_payload = checkpoint_header(1)
        test_payload.update({'kind': 'full_resume', 'model': tiny.state_dict(), 'optimizer': tiny_opt.state_dict()})
        good = test_dir / 'resume/step_000001_0001.ckpt'
        digest = atomic_torch_save(test_payload, good)
        publish_pointer('last', good, digest, 1)
        newer = test_dir / 'resume/step_000002_0002.ckpt'
        atomic_torch_save(dict(test_payload, global_step=2), newer)
        newer.write_bytes(b'interrupted transfer')
        recovered_path, recovered = load_latest_verified('last')
        assert recovered_path == good and recovered['global_step'] == 1
        report['checks']['actual_checkpoint_corruption_fallback'] = 'PASS'
    finally:
        RUN_DIR = production_dir
        shutil.rmtree(test_dir, ignore_errors=True)
    # Force a numerical incident: weights must stay unchanged and scale must recover.
    tiny_opt.zero_grad()
    forced_scaler = make_scaler()
    previous_weights = [p.detach().clone() for p in tiny.parameters()]
    forced_scaler.scale(tiny(x).square().mean()).backward()
    next(tiny.parameters()).grad.fill_(float('inf'))
    forced_scaler.unscale_(tiny_opt)
    bad_norm = torch.nn.utils.clip_grad_norm_(tiny.parameters(), 1., error_if_nonfinite=False)
    assert not torch.isfinite(bad_norm)
    tiny_opt.zero_grad(set_to_none=True)
    old_scale = forced_scaler.get_scale()
    backoff_scaler(forced_scaler)
    assert all(torch.equal(p, q) for p, q in zip(tiny.parameters(), previous_weights))
    if forced_scaler.is_enabled():
        assert forced_scaler.get_scale() == max(old_scale/2, 1.)
    report['checks']['nonfinite_skip_and_scale_recovery'] = 'PASS'
    report['parameters_total'] = sum(p.numel() for p in probe.parameters())
    report['parameters_trainable'] = sum(p.numel() for p in probe.parameters() if p.requires_grad)
    if CFG['unet_dims'] == [128, 256, 512]:
        assert report['parameters_total'] == 33894535
        assert report['parameters_trainable'] == 28328967
    report['parameters_unet'] = sum(p.numel() for p in probe.unet.parameters())
    report['parameters_encoders'] = sum(p.numel() for enc in [probe.agentview_encoder, probe.wrist_encoder] for p in enc.parameters())
    report['parameter_count_matches_rgb_run4'] = True
    # Two full generations, worst-case best improvement at every validation, all EMA milestones.
    checkpoints = CFG['max_steps']//CFG['validation_every']
    full_bytes = report['parameters_total']*8 + report['parameters_trainable']*8
    report['checkpoint_parameter_bytes_upper_gib'] = (2*full_bytes +
        report['parameters_total']*(8+2)*checkpoints)/2**30
    report['storage_note'] = 'Conservative parameter-only budget; add temporary full save and metadata. All best improvements retained.'
    return report

resume_preflight_path, resume_preflight_payload = load_latest_verified('last')
terminal_run = resume_preflight_payload is not None and resume_preflight_payload['training_state']['status'] in ['COMPLETED', 'FAILED']
if MODE == 'evaluate' or terminal_run:
    PREFLIGHT = {'status': 'NOT_REQUESTED_NO_TRAINING', 'parameters_total': 33894535,
                 'parameters_trainable': 28328967, 'checks': {}, 'runtime': RUNTIME}
    print('No disposable optimizer preflight: evaluation or terminal run.')
else:
    try:
        PREFLIGHT = run_preflight()
        PREFLIGHT['status'] = 'PASS'
    except Exception as exc:
        atomic_json(SESSION_DIR / 'preflight_failure.json', {'status': 'FAILED', 'error': str(exc), 'traceback': traceback.format_exc()})
        raise
    print('Preflight PASS. Disposable models released; production will be rebuilt from seed.')
del resume_preflight_payload
# No live preflight objects remain in the production training namespace.
gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
atomic_json(SESSION_DIR / 'preflight.json', PREFLIGHT)
print(json.dumps(PREFLIGHT, indent=2, default=json_default))
