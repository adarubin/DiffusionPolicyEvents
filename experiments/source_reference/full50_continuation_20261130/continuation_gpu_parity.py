"""Disposable next-update comparison using the actual parent and policy engine.

Invoke only after the matching GPU runtime and dataset have been checked. This
never saves changed weights as experiment checkpoints. A failing check blocks
continuation and must retain its diagnostic report.
"""
import copy
import gc


def check_actual_policy(ns, parent, child, torch):
    from continuation_train import assert_runtime
    assert_runtime(parent['runtime'], ns['RUNTIME'])
    assert child['runtime'] == parent['runtime']
    assert parent['global_step'] == child['global_step'] == 4500
    outcomes = []
    ns['seed_everything'](42)
    for payload in [parent, child]:
        model = ns['VisualConditionedDiffusionPolicy']().to(ns['DEVICE'])
        ema = copy.deepcopy(model).eval().requires_grad_(False)
        optimizer, scaler = ns['make_optimizer'](model), ns['make_scaler']()
        stream = ns['BatchStream'](len(ns['train_dataset']), ns['CFG']['seed'])
        early = ns['EarlyStopping']()
        # The original strict restore function is used for BOTH full states.
        ns['restore_training'](model, ema, optimizer, scaler, stream, early, copy.deepcopy(payload))
        model.train(); ns['assert_bn_frozen'](model)
        before_bn = ns['bn_snapshot'](model)
        optimizer.zero_grad(set_to_none=True)
        factor = ns['lr_factor'](4500)
        for group, lr in zip(optimizer.param_groups, [ns['CFG']['policy_lr'], ns['CFG']['encoder_lr']]):
            group['lr'] = lr * factor
        indexes, losses = [], []
        for _ in range(ns['CFG']['accumulation']):
            ids = stream.next_indices(ns['CFG']['micro_batch']); indexes.extend(ids)
            batch = ns['batch_from'](ns['train_dataset'], ids)
            clean = batch['actions']; noise = torch.randn_like(clean)
            timesteps = torch.randint(ns['CFG']['diffusion_steps'], (len(clean),), device=ns['DEVICE'])
            noisy = ns['DIFFUSION'].add_noise(clean, noise, timesteps)
            with ns['autocast']():
                predicted = model.predict_noise(batch, noisy, timesteps)
                loss = ns['F'].mse_loss(predicted.float(), noise)
            assert bool(torch.isfinite(loss)), 'Nonfinite disposable parity loss.'
            scaler.scale(loss / ns['CFG']['accumulation']).backward()
            losses.append(float(loss.detach()))
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], ns['CFG']['grad_clip_norm'], error_if_nonfinite=True)
        scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
        decay = ns['update_ema'](ema, model, 4501)
        ns['assert_bn_frozen'](model, before_bn)
        torch.cuda.synchronize()
        outcomes.append({'model': ns['cpu_state'](model), 'ema': ns['cpu_state'](ema),
                         'optimizer': cpu_tree(optimizer.state_dict(), torch), 'scaler': scaler.state_dict(),
                         'rng': ns['capture_rng'](), 'sampler': stream.state_dict(),
                         'indexes': indexes, 'losses': losses, 'gradient_norm': float(norm), 'ema_decay': decay})
        del model, ema, optimizer, scaler, batch
        gc.collect(); torch.cuda.empty_cache()
    assert equal_tree(*outcomes, torch=torch, np=ns['np']), 'Actual policy next update is not bitwise equivalent.'
    return {'status': 'PASS_ACTUAL_POLICY_GPU_NEXT_UPDATE_BITWISE', 'global_step_before': 4500,
            'global_step_after_disposable_probe': 4501, 'disposable_updates': 2,
            'persisted_training_updates': 0, 'resume_function': 'Original strict restore_training',
            'comparison': 'raw/EMA/Adam moments/counters/scaler/RNG/sampler/minibatch/loss/norm',
            'runtime': ns['RUNTIME'], 'limitation': 'One next-update equivalence; not whole10000trajectory or multi-device equivalence.'}


def cpu_tree(value, torch):
    if isinstance(value, torch.Tensor): return value.detach().cpu().clone()
    if isinstance(value, dict): return {k: cpu_tree(v, torch) for k, v in value.items()}
    if isinstance(value, list): return [cpu_tree(v, torch) for v in value]
    if isinstance(value, tuple): return tuple(cpu_tree(v, torch) for v in value)
    return copy.deepcopy(value)


def equal_tree(left, right, torch, np):
    if isinstance(left, torch.Tensor): return torch.equal(left.cpu(), right.cpu())
    if isinstance(left, np.ndarray): return np.array_equal(left, right)
    if isinstance(left, dict): return left.keys() == right.keys() and all(equal_tree(left[k], right[k], torch, np) for k in left)
    if isinstance(left, (tuple, list)): return len(left) == len(right) and all(equal_tree(a, b, torch, np) for a, b in zip(left, right))
    return left == right
