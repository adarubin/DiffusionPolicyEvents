def train_run():
    resume_path, resume_payload = load_latest_verified('last')
    if MODE == 'evaluate':
        assert resume_payload is not None, 'Evaluation requires an existing same-ID paired checkpoint.'
        print('Evaluation mode: no optimizer created, no training updates.')
        return resume_payload['training_state']
    if resume_payload is not None and resume_payload['training_state']['status'] in ['COMPLETED', 'FAILED']:
        print('Terminal PAIRED D200 TAIL; optimizer loop will not restart.')
        return resume_payload['training_state']
    assert MODE == 'train'
    # Critical reset AFTER all disposable probes: fresh ImageNet encoders / fresh random U-Net.
    seed_everything(CFG['seed'])
    model = VisualConditionedDiffusionPolicy().to(DEVICE)
    assert model_fingerprint(model) == PREFLIGHT['initial_model_sha256'], 'Preflight contaminated fresh initialization.'
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer, scaler = make_optimizer(model), make_scaler()
    stream = BatchStream(len(train_dataset), CFG['seed'])
    early = EarlyStopping()
    state = {'step': 0, 'best_step': None, 'best_metric': None, 'status': 'RUNNING',
             'stop_reason': None, 'started_utc': utc_now(), 'ended_utc': None,
             'progress': [], 'history': [], 'per_demo': [], 'incidents': [],
             'consecutive_nonfinite': 0, 'attempts': 0, 'successful_microbatches': 0,
             'samples_consumed': 0, 'training_runtime': copy.deepcopy(RUNTIME)}
    if resume_payload is not None:
        state = restore_training(model, ema, optimizer, scaler, stream, early, resume_payload)
        del resume_payload
        print('Resumed SAME PAIRED D200 TAIL ID from durable step', state['step'])
    else:
        assert all(torch.equal(a, b) for a, b in zip(model.parameters(), ema.parameters()))
        print('Fresh PAIRED D200 TAIL from ImageNet; policy random initialization. No old checkpoint loaded.')
    if state['status'] in ['COMPLETED', 'FAILED']:
        print('Terminal run:', state['status'], state['stop_reason'], '- training will not restart.')
        return state
    state['status'], state['stop_reason'] = 'RUNNING', None
    model.train(); assert_bn_frozen(model)
    fixed_bn = bn_snapshot(model)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print('=== PAIRED D200 TAIL TRAINING ===', MODALITY, RUN_ID)
    print('LR:', CFG['policy_lr'], '/', CFG['encoder_lr'], '| effective batch:', CFG['micro_batch']*CFG['accumulation'])
    print('Max steps:', CFG['max_steps'], '| LR schedule horizon:', CFG['lr_schedule_steps'], '| validation:', CFG['validation_every'], '| robot-only state:', PROPRIO_DIM)
    print('Denoising early stopping enabled:', CFG['early_stop_enabled'], '| common validation demos:', len(COMMON_VAL_IDS))
    append_event('training_start', {'step': state['step'], 'config_hash': CONFIG_HASH})
    if resume_path is None:
        # A step-0 recovery point exists even if the first 500 updates are interrupted.
        save_resume(model, ema, optimizer, scaler, stream, early, state)
    session_start, session_first_step = time.perf_counter(), state['step']
    window_losses, window_norms, window_post_norms = [], [], []
    training_seconds = 0.0
    window_training_seconds = 0.0
    unsafe_exception = False
    try:
        while state['step'] < CFG['max_steps']:
            state['attempts'] += 1
            update_start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            factor = lr_factor(state['step'])
            for group, lr in zip(optimizer.param_groups, [CFG['policy_lr'], CFG['encoder_lr']]):
                group['lr'] = lr * factor
            block_loss, issue = torch.zeros((), device=DEVICE), None
            all_losses_finite = torch.ones((), device=DEVICE, dtype=torch.bool)
            for micro in range(CFG['accumulation']):
                batch = batch_from(train_dataset, stream.next_indices(CFG['micro_batch']))
                state['samples_consumed'] += len(batch['actions'])
                clean = batch['actions']
                noise = torch.randn_like(clean)
                ts = torch.randint(CFG['diffusion_steps'], (len(clean),), device=DEVICE)
                noisy = DIFFUSION.add_noise(clean, noise, ts)
                with autocast():
                    prediction = model.predict_noise(batch, noisy, ts)
                    loss = F.mse_loss(prediction.float(), noise)
                all_losses_finite.logical_and_(torch.isfinite(loss.detach()))
                scaler.scale(loss / CFG['accumulation']).backward()
                block_loss += loss.detach() / CFG['accumulation']
            # One host read per accumulation block. A nonfinite backward only affects disposable gradients.
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(trainable, CFG['grad_clip_norm'], error_if_nonfinite=False)
            post_norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad.detach().float())
                         for p in trainable if p.grad is not None]))
            block_loss_value, norm_value, post_norm_value, losses_ok = torch.stack(
                [block_loss, norm.float(), post_norm.float(), all_losses_finite.float()]).detach().cpu().tolist()
            if not losses_ok:
                issue = 'nonfinite_loss'
            elif not math.isfinite(norm_value) or not math.isfinite(post_norm_value):
                issue = 'nonfinite_gradient_norm'
            if issue is not None:
                # Entire accumulation block discarded. No optimizer/EMA/LR/global-step advancement.
                optimizer.zero_grad(set_to_none=True)
                before_scale = float(scaler.get_scale())
                backoff_scaler(scaler)
                state['consecutive_nonfinite'] += 1
                row = {'run_id': RUN_ID, 'step': state['step'], 'attempt': state['attempts'],
                       'kind': issue, 'scale_before': before_scale, 'scale_after': float(scaler.get_scale()),
                       'consecutive': state['consecutive_nonfinite'], 'utc': utc_now()}
                state['incidents'].append(row); append_event('nonfinite', row)
                print('Skipped unsafe accumulation block:', row)
                if (state['consecutive_nonfinite'] >= CFG['max_consecutive_nonfinite'] or
                        len(state['incidents']) >= CFG['max_total_nonfinite']):
                    state['status'], state['stop_reason'] = 'FAILED', 'nonfinite_limit'
                    state['ended_utc'] = utc_now()
                    save_resume(model, ema, optimizer, scaler, stream, early, state)
                    break
                continue
            scaler.step(optimizer); scaler.update()
            optimizer.zero_grad(set_to_none=True)
            state['step'] += 1
            state['successful_microbatches'] += CFG['accumulation']
            state['consecutive_nonfinite'] = 0
            decay = update_ema(ema, model, state['step'])
            window_losses.append(block_loss_value); window_norms.append(norm_value)
            window_post_norms.append(post_norm_value)
            # Synchronize once per optimizer update so EMA time is charged to training.
            torch.cuda.synchronize()
            update_seconds = time.perf_counter()-update_start
            training_seconds += update_seconds; window_training_seconds += update_seconds
            step = state['step']
            if step % CFG['evidence_every'] == 0:
                elapsed = time.perf_counter()-session_start
                row = {'run_id': RUN_ID, 'step': step, 'train_loss': float(np.mean(window_losses)),
                       'grad_norm_mean': float(np.mean(window_norms)), 'grad_norm_max': max(window_norms),
                       'post_clip_norm_mean': float(np.mean(window_post_norms)),
                       'grad_norm_over_clip': float(np.mean(window_norms))/CFG['grad_clip_norm'],
                       'clip_fraction': float(np.mean(np.array(window_norms) > CFG['grad_clip_norm'])),
                       'policy_lr': optimizer.param_groups[0]['lr'], 'encoder_lr': optimizer.param_groups[1]['lr'],
                       'ema_decay': decay, 'amp_scale': float(scaler.get_scale()),
                       'optimizer_steps_per_hour': (step-session_first_step)/elapsed*3600,
                       'training_only_steps_per_hour': (step-session_first_step)/max(training_seconds, 1e-9)*3600,
                       'window_training_steps_per_hour': len(window_losses)/max(window_training_seconds, 1e-9)*3600,
                       'window_training_sec_per_update': window_training_seconds/max(len(window_losses),1),
                       'session_elapsed_h': elapsed/3600, 'data_epochs_started': stream.epochs,
                       'successful_sample_exposures': step*64, 'samples_consumed': state['samples_consumed'],
                       'equivalent_data_passes': step*64/len(train_dataset),
                       'gpu_peak_allocated_gib': torch.cuda.max_memory_allocated()/2**30,
                       'gpu_reserved_gib': torch.cuda.memory_reserved()/2**30,
                       'nonfinite_total': len(state['incidents'])}
                state['progress'].append(row); append_event('progress', row)
                print(f"step={step} | train={row['train_loss']:.6f} | grad={row['grad_norm_mean']:.4f} | "
                      f"lr={row['policy_lr']:.3e} | clipped={row['clip_fraction']:.0%} | "
                      f"{row['optimizer_steps_per_hour']:.0f} steps/h")
                window_losses, window_norms, window_post_norms = [], [], []
                window_training_seconds = 0.0
            if step % CFG['validation_every'] == 0 or step == CFG['max_steps']:
                assert_bn_frozen(model, fixed_bn)
                validation_start = time.perf_counter()
                ema_eval = evaluate(ema, val_dataset)
                raw_eval = evaluate(model, val_dataset)
                train_eval = evaluate(ema, train_eval_dataset, TRAIN_DIAG_INDICES)
                validation_seconds = time.perf_counter()-validation_start
                checkpoint_start = time.perf_counter()
                metric = ema_eval['demo_mean']
                improved = state['best_metric'] is None or metric < state['best_metric']
                if improved:
                    state['best_metric'], state['best_step'] = metric, step
                    save_best(model, ema, step)
                stop_early = early.observe(metric, step)
                row = {'run_id': RUN_ID, 'step': step, 'ema_demo_mean': metric,
                       'raw_demo_mean': raw_eval['demo_mean'],
                       'ema_common_demo_mean': common_validation_mean(ema_eval),
                       'raw_common_demo_mean': common_validation_mean(raw_eval),
                       'ema_sample_mean': ema_eval['sample_mean'],
                       'raw_sample_mean': raw_eval['sample_mean'], 'ema_demo_std': ema_eval['demo_std'],
                       'train_diag_ema': train_eval['demo_mean'], 'best_metric': state['best_metric'],
                       'best_step': state['best_step'], 'bad_checks': early.bad_checks,
                       'validation_seconds': validation_seconds,
                       'ema_fully_recorded_demo_mean':ema_eval.get('target_strata',{}).get('fully_recorded',{}).get('demo_mean'),
                       'ema_endpoint_repeated_demo_mean':ema_eval.get('target_strata',{}).get('endpoint_repeated',{}).get('demo_mean')}
                state['history'].append(row); append_event('validation', row)
                for d in val_ids:
                    state['per_demo'].append({'run_id': RUN_ID, 'step': step, 'demo_id': d,
                                             'ema_loss': ema_eval['per_demo'][d], 'raw_loss': raw_eval['per_demo'][d]})
                write_csv(EVIDENCE_DIR / f'validation_samples_step_{step:06d}.csv', ema_eval['rows'])
                if stop_early or step == CFG['max_steps']:
                    state['status'] = 'COMPLETED'
                    state['stop_reason'] = 'early_stopping' if stop_early else 'budget_exhausted'
                    state['ended_utc'] = utc_now()
                save_weights(MILESTONE_DIR / f'step_{step:06d}_ema_fp16.ckpt', model, ema, step, milestone=True)
                save_resume(model, ema, optimizer, scaler, stream, early, state)
                checkpoint_seconds = time.perf_counter()-checkpoint_start
                export_start = time.perf_counter()
                export_core(state)
                append_event('cycle_timing', {'step': step, 'validation_seconds': validation_seconds,
                    'checkpoint_seconds': checkpoint_seconds, 'evidence_seconds': time.perf_counter()-export_start,
                    'session_wall_seconds': time.perf_counter()-session_start})
                print(f"VALIDATION step={step} | EMA demo={metric:.6f} | raw={raw_eval['demo_mean']:.6f} | "
                      f"common10={row['ema_common_demo_mean']:.6f} | best={state['best_metric']:.6f}@{state['best_step']} | early_stop_enabled={CFG['early_stop_enabled']}")
                print('Saved best.json/last.json + verified generations/milestone + CSV/graphs:', RUN_DIR)
                if state['status'] == 'COMPLETED':
                    break
    except KeyboardInterrupt:
        # Interrupt may land inside optimizer.step. Never serialize uncertain live weights.
        unsafe_exception = True
        state['status'], state['stop_reason'], state['ended_utc'] = 'ABORTED', 'keyboard_interrupt', utc_now()
        append_event('interrupted', {'logged_step': state['step'], 'reason': 'use_previous_durable_last_only'})
        print('Interrupted. Last completed checkpoint is preserved; up to 499 updates may need replay.')
    except Exception as exc:
        unsafe_exception = True
        state['status'], state['stop_reason'], state['ended_utc'] = 'FAILED', type(exc).__name__, utc_now()
        append_event('exception', {'logged_step': state['step'], 'error': str(exc), 'traceback': traceback.format_exc()})
        print('TRAINING FAILED:', repr(exc), '\nPrevious durable checkpoints remain available.')
    finally:
        optimizer.zero_grad(set_to_none=True)
        durable = json.loads((RUN_DIR / 'status.json').read_text()).get('durable_step', 0) if (RUN_DIR / 'status.json').exists() else 0
        atomic_json(SESSION_DIR / 'result.json', {'run_id': RUN_ID, 'status': state['status'],
                    'stop_reason': state['stop_reason'], 'observed_step': state['step'], 'durable_step': durable,
                    'unsafe_live_weights_discarded': unsafe_exception, 'utc': utc_now(),
                    'training_seconds_this_session': training_seconds,
                    'wall_seconds_this_session': time.perf_counter()-session_start})
        export_core(state)
    return state

TRAINING_STATE = train_run()
gc.collect(); torch.cuda.empty_cache()
print('Training cell ended:', TRAINING_STATE['status'], TRAINING_STATE['stop_reason'])
