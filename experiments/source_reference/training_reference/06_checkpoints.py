# Immutable generations + atomic pointers. Two full resume generations survive a failed save.
SESSION_ID = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:8]
SESSION_DIR = EVIDENCE_DIR / 'sessions' / SESSION_ID
SESSION_DIR.mkdir(parents=True, exist_ok=True)
atomic_json(SESSION_DIR / 'runtime.json', RUNTIME)

def append_event(kind, payload):
    row = {'utc': utc_now(), 'run_id': RUN_ID, 'session_id': SESSION_ID, 'kind': kind, **payload}
    with open(SESSION_DIR / 'events.jsonl', 'a', encoding='utf-8') as f:
        f.write(json.dumps(row, allow_nan=False, default=json_default) + '\n')

def atomic_torch_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    local = Path('/content') / ('nb05-' + uuid.uuid4().hex + '.pt')
    remote_tmp = path.with_name(path.name + '.tmp-' + uuid.uuid4().hex)
    try:
        torch.save(value, local)
        digest = sha256_file(local)
        shutil.copyfile(local, remote_tmp)
        assert sha256_file(remote_tmp) == digest, 'Checkpoint transfer hash mismatch'
        os.replace(remote_tmp, path)
        atomic_json(path.with_suffix(path.suffix + '.sha256.json'), {'sha256': digest, 'bytes': path.stat().st_size})
        return digest
    finally:
        local.unlink(missing_ok=True)
        remote_tmp.unlink(missing_ok=True)

def load_verified(path):
    path = Path(path)
    meta = json.loads(path.with_suffix(path.suffix + '.sha256.json').read_text())
    assert sha256_file(path) == meta['sha256'], f'Checkpoint checksum mismatch: {path}'
    # Trusted files produced by this notebook only. Pickle is not a sandbox.
    saved = torch.load(path, map_location='cpu', weights_only=False)
    assert saved['run_id'] == RUN_ID and saved['config_hash'] == CONFIG_HASH
    assert saved['dataset_id'] == EXPECTED_DATASET_ID and saved['paired_normalization_hash'] == NORMALIZATION_HASH
    assert saved.get('modality') == MODALITY, 'Checkpoint modality mismatch.'
    assert digest_json(saved['normalization']) == digest_json(NORMALIZATION), 'Normalization changed.'
    assert saved['schema'] == CFG['checkpoint_schema'] and saved['data_fingerprint'] == DATA_FINGERPRINT
    return saved

def checkpoint_candidates(kind):
    assert kind in ['best', 'last']
    folder = RUN_DIR / ('resume' if kind == 'last' else 'best')
    candidates = list(folder.glob('step_*.ckpt')) if folder.exists() else []
    # A verified generation may exist even when a disconnect interrupted pointer publication.
    return sorted(candidates, key=lambda p: (int(p.name.split('_')[1]), p.name), reverse=True)

def load_latest_verified(kind):
    candidates = checkpoint_candidates(kind)
    for path in candidates:
        try:
            payload = load_verified(path)
            return path, payload
        except (OSError, ValueError, AssertionError, RuntimeError, EOFError) as exc:
            append_event('checkpoint_rejected', {'kind_checked': kind, 'path': str(path), 'error': str(exc)})
            print('Rejected checkpoint generation; checking earlier one:', path.name)
    if candidates:
        raise RuntimeError(f'No verified {kind} checkpoint. Refusing to silently restart this RUN_ID.')
    return None, None

def publish_pointer(kind, path, digest, step):
    atomic_json(RUN_DIR / f'{kind}.json', {'run_id': RUN_ID, 'config_hash': CONFIG_HASH,
        'relative_path': str(path.relative_to(RUN_DIR)), 'sha256': digest, 'step': step, 'utc': utc_now()})

def cpu_state(model, half=False):
    return {k: (v.detach().to('cpu', dtype=torch.float16).clone() if half and v.is_floating_point()
                else v.detach().cpu().clone()) for k, v in model.state_dict().items()}

def checkpoint_header(step):
    return {'modality': MODALITY, 'dataset_id': EXPECTED_DATASET_ID, 'paired_normalization_hash': NORMALIZATION_HASH, 'paired_sample_fingerprint': PAIRED_SAMPLE_FINGERPRINT, 'schema': CFG['checkpoint_schema'], 'run_id': RUN_ID, 'config_hash': CONFIG_HASH,
            'data_fingerprint': DATA_FINGERPRINT, 'code_version': CODE_VERSION, 'code_sha256': CODE_SHA256,
            'config': CFG, 'normalization': NORMALIZATION, 'global_step': step, 'utc': utc_now(), 'runtime': RUNTIME}

def save_weights(path, model, ema, step, milestone=False):
    payload = checkpoint_header(step)
    payload.update({'kind': 'ema_fp16_milestone' if milestone else 'best_raw_ema_fp32',
                    'ema': cpu_state(ema, half=milestone)})
    if not milestone:
        payload['model'] = cpu_state(model)
    digest = atomic_torch_save(payload, path)
    return digest

def save_best(model, ema, step):
    path = RUN_DIR / 'best' / f'step_{step:06d}_{time.time_ns():020d}_{uuid.uuid4().hex[:8]}.ckpt'
    digest = save_weights(path, model, ema, step)
    publish_pointer('best', path, digest, step)
    # Keep each strict improvement: an old generation remains an exact FP32 evaluation artifact.
    return path

def save_resume(model, ema, optimizer, scaler, stream, early, state):
    assert trainable_finite(model) and trainable_finite(ema), 'Refusing non-finite checkpoint'
    payload = checkpoint_header(state['step'])
    payload.update({'kind': 'full_resume', 'model': model.state_dict(), 'ema': ema.state_dict(),
                    'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict(),
                    'sampler': stream.state_dict(), 'rng': capture_rng(),
                    'early_stopping': early.state_dict(), 'training_state': state})
    path = RUN_DIR / 'resume' / f"step_{state['step']:06d}_{time.time_ns():020d}_{uuid.uuid4().hex[:8]}.ckpt"
    digest = atomic_torch_save(payload, path)
    publish_pointer('last', path, digest, state['step'])
    atomic_json(RUN_DIR / 'status.json', {'run_id': RUN_ID, 'status': state['status'],
                'stop_reason': state['stop_reason'], 'durable_step': state['step'],
                'best_step': state['best_step'], 'best_metric': state['best_metric'], 'utc': utc_now()})
    # Prune only this paired D200 run's old FULL RESUME generations after successful publication.
    # All milestones and best weights are retained. No historical directory is modified.
    others = [p for p in checkpoint_candidates('last') if p != path]
    # Check the newest predecessor before deleting anything older.
    keep = []
    for older in others:
        try:
            meta = json.loads(older.with_suffix(older.suffix + '.sha256.json').read_text())
            if sha256_file(older) == meta['sha256']:
                keep.append(older)
        except (OSError, ValueError):
            continue
        if len(keep) >= CFG['resume_generations_to_keep']-1:
            break
    if len(keep) == CFG['resume_generations_to_keep']-1:
        for older in others:
            if older not in keep:
                older.unlink(missing_ok=True)
                older.with_suffix(older.suffix + '.sha256.json').unlink(missing_ok=True)

def restore_training(model, ema, optimizer, scaler, stream, early, saved):
    assert saved['kind'] == 'full_resume', 'Weight-only checkpoint cannot resume training.'
    for key in ['torch', 'torchvision', 'cuda', 'gpu', 'capability']:
        assert saved['runtime'][key] == RUNTIME[key], f'Runtime changed ({key}); use a new replicate_tag.'
    model.load_state_dict(saved['model']); ema.load_state_dict(saved['ema'])
    optimizer.load_state_dict(saved['optimizer']); scaler.load_state_dict(saved['scaler'])
    stream.load_state_dict(saved['sampler']); early.load_state_dict(saved['early_stopping'])
    restore_rng(saved['rng'])
    return saved['training_state']
