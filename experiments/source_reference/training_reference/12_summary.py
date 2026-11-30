export_efficiency(TRAINING_STATE)
durable=json.loads((RUN_DIR/'status.json').read_text()) if (RUN_DIR/'status.json').exists() else {'durable_step':0}
best=DIAGNOSTICS.get('checkpoints',{}).get('best',{})
best_metric=best.get('ema_demo_mean',TRAINING_STATE['best_metric'])
reference_best=min(RGB_HISTORY,key=lambda r:r['ema_demo_mean']) if RGB_HISTORY else None
SUMMARY={'run_id':RUN_ID,'session_id':SESSION_ID,'mode':MODE,'utc':utc_now(),'modality':MODALITY,'dataset_id':EXPECTED_DATASET_ID,
    'status':TRAINING_STATE['status'],'stop_reason':TRAINING_STATE['stop_reason'],
    'pipeline_status':'COMPLETED' if TRAINING_STATE['status']=='COMPLETED' and DIAGNOSTICS['status']=='COMPLETED' and SAMPLING['status']=='COMPLETED' else 'PARTIAL',
    'started_utc':TRAINING_STATE['started_utc'],'ended_utc':TRAINING_STATE['ended_utc'],
    'observed_step':TRAINING_STATE['step'],'durable_step':durable['durable_step'],
    'best_step':best.get('step',TRAINING_STATE['best_step']),'best_metric':best_metric,
    'selection_metric':'full40_validation_ema_equal_demo_mean_fixed_3_draws',
    'training_budget_updates':CFG['max_steps'],'lr_schedule_horizon':CFG['lr_schedule_steps'],
    'denoising_early_stopping_enabled':CFG['early_stop_enabled'],
    'common_validation_demos':COMMON_VAL_IDS,
    'best_common_validation':best.get('ema_common_demo_mean'),
    'final_common_validation':TRAINING_STATE['history'][-1].get('ema_common_demo_mean') if TRAINING_STATE['history'] else None,'training_seed':CFG['seed'],'split_seed':CFG['split_seed'],
    'config_hash':CONFIG_HASH,'data_fingerprint':DATA_FINGERPRINT,'normalization_hash':NORMALIZATION_HASH,
    'code_version':CODE_VERSION,'code_sha256':CODE_SHA256,'training_runtime':TRAINING_STATE['training_runtime'],'report_runtime':RUNTIME,
    'parameters_total':PREFLIGHT['parameters_total'],'parameters_trainable':PREFLIGHT['parameters_trainable'],
    'tail_target_policy':CFG['tail_target_policy'],'export_schema':3,
    'training_samples':len(train_dataset),'validation_samples':len(val_dataset),
    'equivalent_data_passes':TRAINING_STATE['step']*64/len(train_dataset),
    'preflight_status':PREFLIGHT['status'],'diagnostics_status':DIAGNOSTICS['status'],'sampling_status':SAMPLING['status'],
    'new_rgb_reference_run_id':REFERENCE_RUN_ID if reference_best else None,'new_rgb_reference_best':reference_best,
    'relative_best_denoising_change_pct':None if reference_best is None or best_metric is None else 100*(best_metric/reference_best['ema_demo_mean']-1),
    'closed_loop_evaluated':False,'final_test_performed':False,'outputs_root':str(RUN_DIR),
    'session_wall_seconds':time.perf_counter()-NOTEBOOK_START_PERF,
    'next_step':'Review both NEW matched training runs; update Notebook07 to these exact dataset/checkpoint/normalization identities and the validated NVIDIA source before development rollouts.'}
atomic_json(EVIDENCE_DIR/'run_summary.json',SUMMARY);atomic_json(SESSION_DIR/'run_summary.json',SUMMARY)
report=f'''# Notebook {'04' if MODALITY=='rgb' else '05'} — NEW paired NVIDIA D200 TAIL execution

- Modality: {MODALITY}; Run ID: `{RUN_ID}`; session: `{SESSION_ID}`; mode: `{MODE}`.
- Training: **{SUMMARY['status']}** / `{SUMMARY['stop_reason']}`; whole pipeline: {SUMMARY['pipeline_status']}.
- Fixed budget / LR schedule horizon: {CFG['max_steps']} / {CFG['lr_schedule_steps']}; denoising early stopping: {CFG['early_stop_enabled']}.
- Common10 best/final EMA validation: {SUMMARY['best_common_validation']} / {SUMMARY['final_common_validation']}.
- Optimizer updates observed/durable: {SUMMARY['observed_step']}/{SUMMARY['durable_step']}.
- Best EMA equal-demo denoising loss: {best_metric} at {SUMMARY['best_step']}.
- Diagnostics: {DIAGNOSTICS['status']}; sampling: {SAMPLING['status']}.
- Total/trainable parameters: {SUMMARY['parameters_total']:,}/{SUMMARY['parameters_trainable']:,}.
- Effective batch: {CFG['micro_batch']} x {CFG['accumulation']} = 64. Equivalent overlapping-window passes: {SUMMARY['equivalent_data_passes']:.2f}.
- Dataset: `{EXPECTED_DATASET_ID}`; samples: {len(train_dataset)} train / {len(val_dataset)} validation.
- Paired data fingerprint: `{DATA_FINGERPRINT}`; normalization hash: `{NORMALIZATION_HASH}`.
- Config hash: `{CONFIG_HASH}`; shared code build: `{CODE_SHA256}`.
- New paired RGB reference: {reference_best}; relative denoising change: {SUMMARY['relative_best_denoising_change_pct']}%.
- Artifacts: `{RUN_DIR}`.

Both modalities use the same schema3 tail-complete rows, action targets, robot-only36D state, fixed validation noise, architecture and training/selection protocol. RGB uses fixed ImageNet constants; Events use saved training-only per-camera channel z-score without another log transform or division by255. No preprocessing statistics are refitted here. Endpoint-repeated targets participate in ordinary unmasked epsilon MSE; action_is_recorded is provenance, not a loss mask. Validation includes descriptive fully-recorded versus endpoint-repeated input strata without changing the primary metric. Historical schema2 denoising metrics cover a different population and normalization and are not directly comparable to these schema3 losses. Historical CPU runs are separate experiments.

Disposable CUDA preflight is followed by a seeded production rebuild. Only this same-ID verified resume may load optimizer/model state; ImageNet is the only pretrained encoder initialization. Two verified full resume generations survive publication; all strict best improvements and every500-step EMA milestone remain. A completed/failed terminal run and evaluate mode do not start another optimizer loop. Default training stops at4,500 successful updates with the10,000-step LR schedule retained; denoising early stopping is disabled. Numerical/preflight failures still stop safely. Both best and fixed-budget final checkpoints require behavioral evaluation before deployment selection. Changing code/config/data produces a new identity. Never open concurrent sessions for one Run ID.

Gradients are reported before/after clipping, with clip frequency and threshold ratios. Unsafe accumulation blocks are discarded without advancing optimizer/EMA/LR counters. Diagnostics include per-demo losses, all100 diffusion timesteps on80 fixed windows, crop/AMP probes and swapped visual/proprio conditioning. FP32 paired sampling compares unbounded DDPM to empirical train-range x0 projection; range compliance is not action accuracy or Lift success.

Synthetic Events come from interpolated simulator visual states, not physical Event-camera measurements. Source preparation passed; D200 task performance remains unknown until matched development rollouts. D50 denoising degradation did not predict the observed late RGB rollout improvement. D200 is development data used for selection. Descriptive forty-demo bootstrap intervals do not include model-selection, training-seed or rollout uncertainty. No closed-loop episode or final evaluation was performed here. The old Notebook07 checkpoint/source configuration is not automatically updated.

{SUMMARY['next_step']}
'''
for folder in [EVIDENCE_DIR,SESSION_DIR]: (folder/'run_summary.md').write_text(report,encoding='utf-8')
handoff=f'''Actual NEW paired NVIDIA D200 TAIL training update. Use the attached evidence, preserve historical experiment records.
Modality={MODALITY}; Run ID={RUN_ID}; session={SESSION_ID}; mode={MODE}.
Training={SUMMARY['status']}/{SUMMARY['stop_reason']}; pipeline={SUMMARY['pipeline_status']}; best={best_metric}@{SUMMARY['best_step']}.
Observed/durable updates={SUMMARY['observed_step']}/{SUMMARY['durable_step']}.
Dataset={EXPECTED_DATASET_ID}; paired fingerprint={DATA_FINGERPRINT}; normalization={NORMALIZATION_HASH}; config={CONFIG_HASH}; code={CODE_SHA256}.
Diagnostics={DIAGNOSTICS['status']}; sampling={SAMPLING['status']}; output={RUN_DIR}.
No policy rollout or final test. Do not infer Lift success from denoising or bounded sampling. Do not compare historical CPU runs as if they used the new NVIDIA source.
Update PROJECT_STATUS/EXPERIMENT_LOG/DECISIONS/DATA_DICTIONARY only from actual evidence. Preserve split20260927, training42/43/44, final evaluation1000–1049. No assumed modality winner. Future Notebook07 must use exact new checkpoints, normalization and the accepted source protocol.
'''
prompt_name='PROMPT_Notebook04_EN.md' if MODALITY=='rgb' else 'PROMPT_Notebook05_EN.md'
for name in ['PROMPT_Project_Control_EN.md',prompt_name]: (EVIDENCE_DIR/name).write_text(handoff,encoding='utf-8')
for name in ['final_diagnostics.json','diagnostic_failure.json','sampling_diagnostics.json','sampling_failure.json','PROMPT_Project_Control_EN.md',prompt_name]:
    path=EVIDENCE_DIR/name
    if path.exists(): shutil.copyfile(path,SESSION_DIR/name)
manifest=[]
for path in sorted(EVIDENCE_DIR.rglob('*')):
    if path.is_file() and path.name not in ['artifact_manifest.csv','evidence_bundle.zip'] and '.tmp' not in path.name:
        manifest.append({'run_id':RUN_ID,'relative_path':str(path.relative_to(EVIDENCE_DIR)),'bytes':path.stat().st_size,'sha256':sha256_file(path)})
write_csv(EVIDENCE_DIR/'artifact_manifest.csv',manifest)
import zipfile
bundle=RUN_DIR/'evidence_bundle.zip'
with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for path in sorted(EVIDENCE_DIR.rglob('*')):
        if path.is_file() and '.tmp' not in path.name: z.write(path,str(path.relative_to(EVIDENCE_DIR)))
print(report)
from IPython.display import display,Image
for name in ['visual_input_preview.png','training_dashboard.png','validation_full_common.png','rgb_events_comparison.png','efficiency_dashboard.png','diagnostics.png','conditioning_sensitivity.png','sampling_diagnostics.png']:
    path=EVIDENCE_DIR/name
    if path.exists(): display(Image(filename=str(path)))
print('Share this evidence bundle:',bundle)
