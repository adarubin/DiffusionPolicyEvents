def condition_donor_map(dataset):
    groups = {}
    for i, (demo, _) in enumerate(dataset.samples):
        groups.setdefault(demo, []).append(i)
    demos = sorted(groups)
    assert len(demos) > 1
    donors = {}
    for d, demo in enumerate(demos):
        recipient, donor = groups[demo], groups[demos[(d+1)%len(demos)]]
        for j, index in enumerate(recipient):
            donors[index] = donor[min(int(j*len(donor)/len(recipient)),len(donor)-1)]
    assert all(dataset.samples[i][0] != dataset.samples[j][0] for i,j in donors.items())
    return donors

@torch.inference_mode()
def condition_sensitivity(model, label, step):
    """Fixed clean actions/noise, mismatched observations from a different validation demo.
    These counterfactual inputs may be off-distribution; sensitivity is not rollout competence.
    """
    model.eval()
    donors = condition_donor_map(val_dataset)
    rows = []
    for start in range(0,len(PROFILE_INDICES),CFG['eval_batch']):
        ids = PROFILE_INDICES[start:start+CFG['eval_batch']]
        base = batch_from(val_dataset, ids, 'center')
        donor = batch_from(val_dataset, [donors[i] for i in ids], 'center')
        noise, _ = fixed_draw(base, draw=0)
        for mode in ['matched', 'vision_swapped', 'proprio_swapped', 'both_swapped']:
            altered = dict(base)
            if mode in ['vision_swapped','both_swapped']:
                for camera in ['agentview','robot0_eye_in_hand']:
                    altered[camera] = donor[camera]
            if mode in ['proprio_swapped','both_swapped']:
                altered['proprio'] = donor['proprio']
            with autocast():
                condition = model.encode_observation(altered)
            for t in CFG['condition_probe_timesteps']:
                ts = torch.full((len(noise),), t, device=DEVICE, dtype=torch.long)
                noisy = DIFFUSION.add_noise(base['actions'], noise, ts)
                with autocast():
                    pred = model.unet(noisy, condition, ts)
                errors = (pred.float()-noise).square().mean((1,2)).cpu().tolist()
                assert all(math.isfinite(e) for e in errors)
                for j,err in enumerate(errors):
                    rows.append({'run_id':RUN_ID, 'checkpoint':label, 'step':step,
                        'mode':mode, 'timestep':t, 'demo_id':base['demo_id'][j],
                        'sample':int(base['local_index'][j]), 'donor_demo':donor['demo_id'][j], 'loss':err})
    return rows

@torch.inference_mode()
def timestep_profile(model, label, checkpoint_step):
    model.eval()
    rows = []
    for start in range(0, len(PROFILE_INDICES), CFG['eval_batch']):
        batch = batch_from(val_dataset, PROFILE_INDICES[start:start+CFG['eval_batch']], 'center')
        with autocast():
            condition = model.encode_observation(batch)
        noise, _ = fixed_draw(batch, draw=0)
        for timestep in range(CFG['diffusion_steps']):
            ts = torch.full((len(noise),), timestep, device=DEVICE, dtype=torch.long)
            noisy = DIFFUSION.add_noise(batch['actions'], noise, ts)
            with autocast():
                prediction = model.unet(noisy, condition, ts)
            losses = (prediction.float()-noise).square().mean((1, 2)).cpu().tolist()
            assert all(math.isfinite(v) for v in losses)
            for j, loss in enumerate(losses):
                rows.append({'run_id': RUN_ID, 'checkpoint': label, 'step': checkpoint_step,
                             'demo_id': batch['demo_id'][j], 'sample': int(batch['local_index'][j]),
                             'timestep': timestep, 'loss': loss})
    return rows

def final_diagnostics():
    summary = {'run_id': RUN_ID, 'status': 'RUNNING', 'utc': utc_now(), 'checkpoints': {}}
    profiles, demo_rows, sensitivity_rows = [], [], []
    labels = ['best', 'last']
    seen_steps = set()
    for label in labels:
        path, saved = load_latest_verified(label)
        if saved is None:
            summary['checkpoints'][label] = {'status': 'MISSING'}
            continue
        step = saved['global_step']
        if step in seen_steps:
            summary['checkpoints'][label] = {'status': 'SAME_STEP_AS_BEST', 'step': step}
            del saved
            continue
        seen_steps.add(step)
        model = VisualConditionedDiffusionPolicy().to(DEVICE).eval()
        model.load_state_dict(saved['model'])
        raw_metrics = evaluate(model, val_dataset)
        model.load_state_dict(saved['ema'])
        del saved
        ema_metrics = evaluate(model, val_dataset)
        train_metrics = evaluate(model, train_eval_dataset, TRAIN_DIAG_INDICES)
        center = evaluate(model, val_dataset, PROFILE_INDICES, draws=1)
        random_crop = evaluate(model, val_dataset, PROFILE_INDICES, draws=1, crop_mode='random')
        fp32 = evaluate(model, val_dataset, PROFILE_INDICES, draws=1, use_amp=False)
        per_demo = np.asarray(list(ema_metrics['per_demo'].values()))
        rng = np.random.default_rng(CFG['diagnostic_seed'])
        means = per_demo[rng.integers(0, len(per_demo), (2000, len(per_demo)))].mean(1)
        details = {'status': 'COMPLETED', 'step': step, 'raw_demo_mean': raw_metrics['demo_mean'],
                   'ema_demo_mean': ema_metrics['demo_mean'], 'ema_sample_mean': ema_metrics['sample_mean'],
                   'ema_target_strata':ema_metrics['target_strata'],'raw_target_strata':raw_metrics['target_strata'],
                   'ema_common_demo_mean': common_validation_mean(ema_metrics),
                   'raw_common_demo_mean': common_validation_mean(raw_metrics),
                   'ema_train_subset_demo_mean': train_metrics['demo_mean'],
                   'descriptive_demo_bootstrap_95pct': np.quantile(means, [.025, .975]).tolist(),
                   'ci_scope': f'{len(val_ids)} held-out demos, fixed trained model/noise; not training-seed or rollout uncertainty',
                   'crop_subset_center': center['demo_mean'], 'crop_subset_random': random_crop['demo_mean'],
                   'amp_subset': center['demo_mean'], 'fp32_subset': fp32['demo_mean'],
                   'profile_samples': len(PROFILE_INDICES), 'profile_draws': 1, 'profile_timesteps': 100,
                   'checkpoint_path': str(path), 'checkpoint_sha256': sha256_file(path),
                   'config_hash': CONFIG_HASH, 'data_fingerprint': DATA_FINGERPRINT}
        for d in val_ids:
            demo_rows.append({'run_id': RUN_ID, 'checkpoint': label, 'step': step, 'demo_id': d,
                             'ema_loss': ema_metrics['per_demo'][d], 'raw_loss': raw_metrics['per_demo'][d]})
        profiles.extend(timestep_profile(model, label, step))
        sensitivity_rows.extend(condition_sensitivity(model, label, step))
        summary['checkpoints'][label] = details
        atomic_json(EVIDENCE_DIR / 'final_diagnostics.json', summary)
        print(label, '@', step, details)
        del model
        gc.collect(); torch.cuda.empty_cache()
    write_csv(EVIDENCE_DIR / 'timestep_profile.csv', profiles)
    write_csv(EVIDENCE_DIR / 'final_per_demo.csv', demo_rows)
    write_csv(EVIDENCE_DIR / 'conditioning_sensitivity.csv', sensitivity_rows)
    if 'best' in summary['checkpoints'] and 'last' in summary['checkpoints']:
        best_details, last_details = summary['checkpoints']['best'], summary['checkpoints']['last']
        if best_details.get('status') == last_details.get('status') == 'COMPLETED':
            best_d = {r['demo_id']:r['ema_loss'] for r in demo_rows if r['checkpoint']=='best'}
            last_d = {r['demo_id']:r['ema_loss'] for r in demo_rows if r['checkpoint']=='last'}
            bp = [np.mean([r['loss'] for r in profiles if r['checkpoint']=='best' and r['timestep']==t]) for t in range(100)]
            lp = [np.mean([r['loss'] for r in profiles if r['checkpoint']=='last' and r['timestep']==t]) for t in range(100)]
            summary['best_to_last'] = {
                'validation_increase_pct': 100*(last_details['ema_demo_mean']/best_details['ema_demo_mean']-1),
                'demos_worsened': sum(last_d[d]>best_d[d] for d in best_d), 'total_demos': len(best_d),
                'profile_timesteps_worsened': sum(b>a for a,b in zip(bp,lp)),
                'profile_scope': f'{len(PROFILE_INDICES)} fixed samples, 1 noise draw, all 100 timesteps; descriptive'}
    if sensitivity_rows:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        modes = ['vision_swapped','proprio_swapped','both_swapped']
        for ax,label in zip(axes,['best','last']):
            rows = [r for r in sensitivity_rows if r['checkpoint']==label]
            for mode in modes:
                values = []
                for t in CFG['condition_probe_timesteps']:
                    base = [r['loss'] for r in rows if r['mode']=='matched' and r['timestep']==t]
                    alt = [r['loss'] for r in rows if r['mode']==mode and r['timestep']==t]
                    values.append(float(np.mean(alt)-np.mean(base)) if base else float('nan'))
                ax.plot(CFG['condition_probe_timesteps'], values, marker='.', label=mode)
            ax.axhline(0,color='gray',lw=.7)
            ax.set(title=label+' EMA: swapped minus matched',xlabel='diffusion timestep',ylabel='delta epsilon MSE')
            ax.legend(fontsize=7); ax.grid(alpha=.2)
        fig.suptitle('Counterfactual sensitivity; not closed-loop success',fontsize=11)
        fig.tight_layout(); fig.savefig(EVIDENCE_DIR / 'conditioning_sensitivity.png',dpi=180)
        fig.savefig(EVIDENCE_DIR / 'conditioning_sensitivity.pdf'); plt.close(fig)
    if demo_rows:
        fig, axes = plt.subplots(1, 2, figsize=(18, 6))
        for label in sorted({r['checkpoint'] for r in demo_rows}):
            rows = [r for r in demo_rows if r['checkpoint'] == label]
            axes[0].plot([r['demo_id'] for r in rows], [r['ema_loss'] for r in rows], marker='o', label=label+' EMA')
            profile = [r for r in profiles if r['checkpoint'] == label]
            values = [np.mean([r['loss'] for r in profile if r['timestep']==t]) for t in range(100)]
            axes[1].plot(range(100), values, label=label+' EMA')
        axes[0].tick_params(axis='x', rotation=55)
        axes[0].set(title='Full validation / equal fixed draws', ylabel='epsilon MSE')
        axes[1].set(title='100 timesteps / fixed 2 samples per demo', xlabel='diffusion timestep', ylabel='epsilon MSE')
        for ax in axes:
            ax.grid(alpha=.2); ax.legend()
        fig.tight_layout(); fig.savefig(EVIDENCE_DIR / 'diagnostics.png', dpi=160); plt.close(fig)
    summary['status'] = ('COMPLETED' if all(v.get('status') in ['COMPLETED','SAME_STEP_AS_BEST']
        for v in summary['checkpoints'].values()) else 'PARTIAL' if seen_steps else 'NOT_AVAILABLE_NO_CHECKPOINT')
    atomic_json(EVIDENCE_DIR / 'final_diagnostics.json', summary)
    return summary

try:
    DIAGNOSTICS = final_diagnostics()
except Exception as exc:
    # Diagnostic failure must not erase completed training or prevent the final provenance summary.
    DIAGNOSTICS = {'run_id': RUN_ID, 'status': 'FAILED', 'error': str(exc), 'traceback': traceback.format_exc()}
    atomic_json(EVIDENCE_DIR / 'diagnostic_failure.json', DIAGNOSTICS)
    print('Diagnostics failed; checkpoints/core CSV/graphs remain saved:', repr(exc))
gc.collect(); torch.cuda.empty_cache()

