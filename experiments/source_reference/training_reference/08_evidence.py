# Historical CPU runs are never used as this new paired comparison reference.
atomic_json(EVIDENCE_DIR/'paired_recipe_audit.json',{
    'dataset_id':EXPECTED_DATASET_ID,'shared_data_fingerprint':DATA_FINGERPRINT,
    'shared_normalization_hash':NORMALIZATION_HASH,'modality':MODALITY,
    'new_rgb_reference_run_id':REFERENCE_RUN_ID if MODALITY=='events' else None,
    'comparison_scope':'NEW NVIDIA source only; shared architecture/optimizer/noise/selection, modality-specific visual normalization; no task success claim',
    'historical_checkpoints_loaded':False})

def export_core(state):
    write_csv(EVIDENCE_DIR / 'training_progress.csv', state['progress'])
    write_csv(EVIDENCE_DIR / 'validation_history.csv', state['history'])
    write_csv(EVIDENCE_DIR / 'numerical_incidents.csv', state['incidents'])
    write_csv(EVIDENCE_DIR / 'per_demo_history.csv', state['per_demo'])
    p, h = state['progress'], state['history']
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    ax = axes[0, 0]
    if p:
        ax.plot([r['step'] for r in p], [r['train_loss'] for r in p], label='train / random crop / random noise', alpha=.65)
    if h:
        for field, label in [('ema_demo_mean','EMA val / equal demo weight'), ('raw_demo_mean','raw val / equal demo weight'), ('train_diag_ema','EMA train subset / fixed evaluation')]:
            ax.plot([r['step'] for r in h], [r[field] for r in h], marker='.', label=label)
    ax.set(title=MODALITY.upper()+' D200: paired denoising objective', ylabel='epsilon MSE'); ax.legend(fontsize=7)
    ax = axes[0, 1]
    if p:
        ax.plot([r['step'] for r in p], [r['grad_norm_mean'] for r in p], label='mean pre-clip norm')
        ax.plot([r['step'] for r in p], [r['grad_norm_max'] for r in p], alpha=.6, label='max pre-clip norm')
        ax.plot([r['step'] for r in p], [r['post_clip_norm_mean'] for r in p], ls=':', label='measured mean post-clip norm')
    ax.axhline(CFG['grad_clip_norm'], color='black', ls='--', label='clip threshold')
    ax.set(title='Gradient clipping evidence', ylabel='L2 norm'); ax.legend(fontsize=7)
    ax = axes[0, 2]
    if p:
        for field in ['policy_lr','encoder_lr']:
            ax.plot([r['step'] for r in p], [r[field] for r in p], label=field)
    ax.set(title='Learning rates used for updates', ylabel='LR'); ax.legend(fontsize=7)
    ax = axes[1, 0]
    if p:
        ax.plot([r['step'] for r in p], [r['clip_fraction'] for r in p], label='fraction of updates clipped')
    ax.set(title='Clipping frequency', ylabel='fraction', ylim=(0, 1)); ax.legend(fontsize=7)
    ax = axes[1, 1]
    if p:
        ax.plot([r['step'] for r in p], [r['optimizer_steps_per_hour'] for r in p], label='session incl. validation/saves')
        ax.plot([r['step'] for r in p], [r['training_only_steps_per_hour'] for r in p], label='successful training blocks')
        ax.legend(fontsize=7)
    ax.set(title='Session throughput including validation / saves', ylabel='optimizer steps/hour')
    ax = axes[1, 2]
    if h:
        ax.plot([r['step'] for r in h], [r['ema_demo_mean']-r['train_diag_ema'] for r in h], marker='.')
    ax.axhline(0, color='gray', lw=.7)
    ax.set(title='EMA generalization gap (fixed protocol)', ylabel='val - train subset MSE')
    for ax in axes.flat:
        ax.set_xlabel('successful optimizer steps'); ax.grid(alpha=.2)
    fig.suptitle(RUN_ID, fontsize=11); fig.tight_layout()
    fig.savefig(EVIDENCE_DIR / 'training_dashboard.png', dpi=180)
    fig.savefig(EVIDENCE_DIR / 'training_dashboard.pdf'); plt.close(fig)
    fig,axes = plt.subplots(1,2,figsize=(13,4.5))
    if RGB_HISTORY: axes[0].plot([r['step'] for r in RGB_HISTORY],[r['ema_demo_mean'] for r in RGB_HISTORY],marker='.',label='NEW paired RGB EMA')
    if h:axes[0].plot([r['step'] for r in h],[r['ema_demo_mean'] for r in h],marker='.',label=MODALITY.upper()+' EMA')
    axes[0].set(title='Full validation: same fixed noise and demo weights',ylabel='epsilon MSE')
    if p:axes[1].plot([r['step'] for r in p],[r['train_loss'] for r in p],label=MODALITY.upper()+' training / random noise')
    if h:axes[1].plot([r['step'] for r in h],[r['train_diag_ema'] for r in h],label=MODALITY.upper()+' train subset / fixed noise')
    axes[1].set(title='Different noise/crop protocols are labelled',ylabel='epsilon MSE')
    for ax in axes:ax.set_xlabel('successful optimizer steps');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('RGB vs Events D200 development denoising; not task success',fontsize=11)
    fig.tight_layout();fig.savefig(EVIDENCE_DIR/'rgb_events_comparison.png',dpi=170)
    fig.savefig(EVIDENCE_DIR/'rgb_events_comparison.pdf');plt.close(fig)
    # The common ten are a reporting subset of the full evaluation, never a refit.
    fig,axes=plt.subplots(1,2,figsize=(13,4.5))
    for rows,label in [(RGB_HISTORY,'matched RGB reference'),(h,MODALITY.upper())]:
        if not rows:continue
        xs=[r['step'] for r in rows]
        axes[0].plot(xs,[r['ema_demo_mean'] for r in rows],marker='.',label=label+' full40 EMA')
        axes[1].plot(xs,[r['ema_common_demo_mean'] for r in rows],marker='.',label=label+' common10 EMA')
    for ax,title in zip(axes,['Full D200 validation: 40 demos','Original held-out subset: 10 demos']):
        ax.set(title=title,xlabel='successful optimizer updates',ylabel='epsilon MSE');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Same D200 normalization; denoising curves are not rollout success')
    fig.tight_layout();fig.savefig(EVIDENCE_DIR/'validation_full_common.png',dpi=170)
    fig.savefig(EVIDENCE_DIR/'validation_full_common.pdf');plt.close(fig)

def export_efficiency(state):
    timing = []
    for log in sorted((EVIDENCE_DIR / 'sessions').glob('*/events.jsonl')):
        for line in log.read_text().splitlines():
            try:
                event = json.loads(line)
                if event.get('kind') == 'cycle_timing':
                    timing.append(event)
            except ValueError:
                continue  # a killed runtime can leave only its final JSONL line incomplete
    write_csv(EVIDENCE_DIR / 'cycle_timing.csv', timing)
    progress = state['progress']
    if not progress:
        return
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    steps = [r['step'] for r in progress]
    axes[0,0].plot(steps, [r['gpu_peak_allocated_gib'] for r in progress], label='peak allocated')
    axes[0,0].plot(steps, [r['gpu_reserved_gib'] for r in progress], label='reserved')
    axes[0,0].set(title='CUDA memory', ylabel='GiB'); axes[0,0].legend()
    axes[0,1].plot(steps, [r['amp_scale'] for r in progress], label='GradScaler scale')
    axes[0,1].set(title='AMP numerical scale', ylabel='scale'); axes[0,1].set_yscale('log')
    axes[1,0].plot(steps, [r['grad_norm_over_clip'] for r in progress])
    axes[1,0].axhline(1,ls='--',color='gray')
    axes[1,0].set(title='Pre-clip norm / clipping threshold', ylabel='ratio (not gradient normalization)')
    if timing:
        last_session = timing[-1]['session_id']
        rows = [r for r in timing if r['session_id'] == last_session]
        xs = [r['step'] for r in rows]
        for key in ['validation_seconds','checkpoint_seconds','evidence_seconds']:
            axes[1,1].plot(xs, [r[key] for r in rows], marker='.', label=key)
        axes[1,1].legend(fontsize=7)
    axes[1,1].set(title='Last session: validation/save/plot costs', ylabel='seconds per validation cycle')
    for ax in axes.flat:
        ax.set_xlabel('successful optimizer steps'); ax.grid(alpha=.2)
    fig.suptitle(RUN_ID, fontsize=10); fig.tight_layout()
    fig.savefig(EVIDENCE_DIR / 'efficiency_dashboard.png', dpi=180)
    fig.savefig(EVIDENCE_DIR / 'efficiency_dashboard.pdf'); plt.close(fig)
