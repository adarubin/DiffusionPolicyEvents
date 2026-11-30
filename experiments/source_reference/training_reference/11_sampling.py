# Paired sampling diagnostics only: weights stay fixed, no optimizer and no simulator.
# Clipping here is an explicit inference intervention, not the training objective.
RAW_ACTION_LO = np.concatenate([CACHE[d]['action_targets'].reshape(-1,7) for d in train_ids]).min(0).astype(np.float32)
RAW_ACTION_HI = np.concatenate([CACHE[d]['action_targets'].reshape(-1,7) for d in train_ids]).max(0).astype(np.float32)
Z_ACTION_LO = torch.tensor((RAW_ACTION_LO-act_mean)/act_std,device=DEVICE)
Z_ACTION_HI = torch.tensor((RAW_ACTION_HI-act_mean)/act_std,device=DEVICE)

@torch.inference_mode()
def paired_sampling(model,batch,seed):
    model.eval()
    condition = model.encode_observation(batch).float()
    generator_a = torch.Generator(device=DEVICE).manual_seed(seed)
    generator_b = torch.Generator(device=DEVICE).manual_seed(seed)
    shape = (len(batch['actions']),16,7)
    unbounded = torch.randn(shape,device=DEVICE,generator=generator_a)
    bounded = torch.randn(shape,device=DEVICE,generator=generator_b)
    assert torch.equal(unbounded,bounded)
    traces = []
    for t in range(CFG['diffusion_steps']-1,-1,-1):
        ts = torch.full((len(bounded),),t,device=DEVICE,dtype=torch.long)
        eps_unbounded = model.unet(unbounded,condition,ts).float()
        eps_bounded = model.unet(bounded,condition,ts).float()
        x0 = (bounded-(1-DIFFUSION.abar[t]).sqrt()*eps_bounded)/DIFFUSION.abar[t].sqrt()
        clipped = torch.minimum(torch.maximum(x0,Z_ACTION_LO),Z_ACTION_HI)
        mean = DIFFUSION.betas[t]*DIFFUSION.prev[t].sqrt()/(1-DIFFUSION.abar[t])*clipped
        mean = mean+(1-DIFFUSION.prev[t])*DIFFUSION.alphas[t].sqrt()/(1-DIFFUSION.abar[t])*bounded
        if t > 0:
            noise = torch.randn(shape,device=DEVICE,generator=generator_b)
            bounded = mean+DIFFUSION.variance[t].sqrt()*noise
        else:bounded = clipped  # Exact t=0 clean posterior, as in the RGB pilot.
        unbounded = DIFFUSION.step(eps_unbounded,t,unbounded,generator_a)
        flags = torch.stack([torch.isfinite(bounded).all(),torch.isfinite(unbounded).all()])
        assert bool(flags.all()), f'Non-finite sampled trajectory at diffusion timestep {t}'
        projection_fraction = ((x0 < Z_ACTION_LO)|(x0 > Z_ACTION_HI)).float().mean()
        rms = bounded.square().mean().sqrt()
        traces.append({'timestep':t,'projection_fraction':float(projection_fraction),'bounded_latent_rms':float(rms)})
    std = torch.tensor(act_std,device=DEVICE);mean = torch.tensor(act_mean,device=DEVICE)
    return {'unbounded':(unbounded*std+mean).cpu().numpy(),'train_range_x0':(bounded*std+mean).cpu().numpy()},traces

def run_sampling_diagnostics():
    path,saved = load_latest_verified('best')
    assert saved is not None, 'No trained best checkpoint is available.'
    model = VisualConditionedDiffusionPolicy().to(DEVICE).eval()
    model.load_state_dict(saved['ema'],strict=True);del saved
    before = model_fingerprint(model)
    indices = PROFILE_INDICES[:EVAL_OPTIONS['sampling_windows']]
    assert indices and len(EVAL_OPTIONS['sampling_seeds']) >= 2, 'Diversity requires at least two sampling seeds.'
    batch = batch_from(val_dataset,indices,'center')
    outputs = {'unbounded':[],'train_range_x0':[]};trace_rows = []
    with isolated_rng():
        for seed in EVAL_OPTIONS['sampling_seeds']:
            values,trace = paired_sampling(model,batch,seed)
            for mode,value in values.items():outputs[mode].append(value)
            trace_rows.extend({'run_id':RUN_ID,'seed':seed,**row} for row in trace)
    assert model_fingerprint(model) == before, 'Sampling mutated model weights.'
    metrics = {}
    for mode,draws in outputs.items():
        value = np.stack(draws)
        outside = (value < RAW_ACTION_LO-1e-5)|(value > RAW_ACTION_HI+1e-5)
        boundary = np.isclose(value,RAW_ACTION_LO,atol=1e-5,rtol=0)|np.isclose(value,RAW_ACTION_HI,atol=1e-5,rtol=0)
        metrics[mode] = {'max_abs_raw_action':float(np.abs(value).max()),'fraction_outside_train_range':float(outside.mean()),
            'boundary_fraction':float(boundary.mean()),'boundary_fraction_per_action':boundary.mean((0,1,2)).tolist(),
            'seed_diversity_pairwise_raw_rms':float(np.sqrt(np.mean((value[0]-value[1])**2))),
            'normalized_action_rms':float(np.sqrt(np.mean(((value-act_mean)/act_std)**2)))}
        if mode == 'train_range_x0':assert not outside.any(), 'Bounded sampler failed its range contract.'
    with open(EVIDENCE_DIR/'sampling_outputs.npz','wb') as f:
        np.savez_compressed(f,**{k:np.stack(v) for k,v in outputs.items()},raw_lo=RAW_ACTION_LO,raw_hi=RAW_ACTION_HI,
                            sample_indices=np.asarray(indices),seeds=np.asarray(EVAL_OPTIONS['sampling_seeds']))
    write_csv(EVIDENCE_DIR/'sampling_projection_trace.csv',trace_rows)
    report = {'status':'COMPLETED','run_id':RUN_ID,'checkpoint':str(path),'checkpoint_sha256':sha256_file(path),
        'model':'EMA FP32','windows':len(indices),'seeds':EVAL_OPTIONS['sampling_seeds'],'metrics':metrics,
        'paired_noise':True,'bounds_scope':'empirical training targets only, transformed to saved z-score coordinates',
        'limitations':'Range compliance is expected by construction, not action accuracy, controller certification or Lift success. No rollout is performed.'}
    atomic_json(EVIDENCE_DIR/'sampling_diagnostics.json',report)
    fig,axes = plt.subplots(1,2,figsize=(11,4))
    for seed in EVAL_OPTIONS['sampling_seeds']:
        rows = [r for r in trace_rows if r['seed'] == seed]
        axes[0].plot([r['timestep'] for r in rows],[r['projection_fraction'] for r in rows],label=f'seed {seed}')
    axes[0].set(xlabel='diffusion timestep',ylabel='projected fraction',title='Bounded x0 projection',ylim=(0,1));axes[0].invert_xaxis();axes[0].legend()
    axes[1].bar(list(metrics),[metrics[k]['fraction_outside_train_range'] for k in metrics])
    axes[1].set(ylabel='fraction outside empirical training bounds',title='Sampling diagnostic only',ylim=(0,1))
    for ax in axes:ax.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(EVIDENCE_DIR/'sampling_diagnostics.png',dpi=150);plt.close(fig)
    del model;gc.collect();torch.cuda.empty_cache()
    return report

try:
    SAMPLING = run_sampling_diagnostics()
except Exception as exc:
    SAMPLING = {'status':'FAILED','error':str(exc),'traceback':traceback.format_exc(),'run_id':RUN_ID}
    atomic_json(EVIDENCE_DIR/'sampling_failure.json',SAMPLING)
    print('Sampling diagnostics failed; training evidence and checkpoints remain available:',repr(exc))
print('Sampling status:',SAMPLING['status'])
