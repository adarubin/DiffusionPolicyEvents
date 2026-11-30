# Run All entry point. Uses the existing Colab torch/torchvision CUDA pair.
import os, sys, json, math, time, random, hashlib, copy, gc, csv, shutil
import importlib.util, subprocess, platform, contextlib, traceback, uuid
from pathlib import Path
from datetime import datetime, timezone
NOTEBOOK_START_PERF = time.perf_counter()

for module, package in [('numpy', 'numpy'), ('h5py', 'h5py'), ('matplotlib', 'matplotlib')]:
    if importlib.util.find_spec(module) is None:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', package])
try:
    import torch
    import torchvision
except Exception as exc:
    raise RuntimeError('Select a fresh Colab GPU runtime with its matching torch/torchvision pair.') from exc
import numpy as np
import h5py
import matplotlib.pyplot as plt
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, default_collate
from torchvision.models import resnet18, ResNet18_Weights
from google.colab import drive

assert torch.cuda.is_available(), 'Runtime > Change runtime type > T4 GPU, then Run All.'
DEVICE = torch.device('cuda')
drive.mount('/content/drive')
PROJECT_ROOT = Path('/content/drive/MyDrive/DiffusionPolicyEvents')
RAW_DATASET = PROJECT_ROOT / 'data/raw/lift_ph_raw.hdf5'
SOURCE_INDEX = PROJECT_ROOT / 'configs/processed_sources/paired_gpu_d200_tail_training_ready.json'
DEV_SPLIT_PATH = PROJECT_ROOT / 'configs/training/d200_rgb_event_train_val.json'
CHECKPOINT_ROOT = PROJECT_ROOT / 'artifacts/checkpoints' / MODALITY
for path in [RAW_DATASET, SOURCE_INDEX, DEV_SPLIT_PATH]:
    assert path.is_file(), f'Missing paired source input: {path}. Complete the corrected tail-export Notebook03 first; Notebook02 source stays unchanged.'

CODE_VERSION = 'notebook04-05-paired-gpu-d200-tail-v1'
CODE_SHA256 = '__BUILD_CODE_SHA256__'
# ALL experiment choices live here. Editing any value creates a different RUN_ID.
MODE = 'train'  # Run All trains/resumes only this new paired experiment; evaluate never trains.
EVAL_OPTIONS = {'sampling_windows': 20, 'sampling_seeds': [90413, 90414]}
CFG = {
    'modality': MODALITY, 'visual_normalization': ('fixed_imagenet' if MODALITY == 'rgb' else 'per_camera_channel_train_pixel_zscore'),
    'event_std_floor': 1e-3, 'event_channels': ['positive', 'negative', 'time_surface'],
    'event_window_ms': 50.0, 'time_surface_tau_s': .05,
    'experiment': 'paired_gpu_d200_tail_fixed4500_v1', 'seed': 42, 'split_seed': 20260927,
    'policy_lr': 5e-5, 'encoder_lr': 5e-6, 'weight_decay': 1e-6,
    'adam_betas': [0.95, 0.999], 'adam_eps': 1e-8,
    'micro_batch': 16, 'accumulation': 4, 'eval_batch': 32, 'max_steps': 4500,
    'warmup_steps': 500, 'lr_schedule_steps': 10000, 'min_lr_ratio': 0.1,
    'validation_every': 500, 'evidence_every': 100,
    'early_stop_enabled': False, 'early_stop_patience': 6, 'early_stop_min_step': 3000,
    'early_stop_min_delta': 0.001,
    'diffusion_steps': 100, 'max_beta': 0.999, 'clip_predicted_x0': False,
    'unet_dims': [128, 256, 512], 'time_embed_dim': 128,
    'unet_kernel': 5, 'group_norm_groups': 8, 'crop_size': 76,
    'prediction_horizon': 16, 'observation_horizon': 2, 'execution_horizon': 8,
    'action_dim': 7, 'state_per_observation': 18,
    'state_contract': 'robot_and_gripper_qpos9_qvel9_without_cube',
    'tail_target_policy': {'first_input': 2, 'last_input': 'T-1', 'observation_horizon': 2, 'prediction_horizon': 16, 'execution_horizon': 8, 'action_alignment': 'actions[t:t+16]; execute indices0:8', 'tail_padding': 'repeat_last_recorded_action_within_demo', 'observation_padding': 'none', 'loss_policy': 'unmasked_epsilon_MSE_all_16_targets_including_endpoint_repeats', 'action_is_recorded_scope': 'provenance indicator; NOT a training loss mask', 'normalization_scope': 'TRAIN_ONLY_OVERLAPPING_WINDOWS_INCLUDING_ENDPOINT_REPEATS', 'statistic_estimator': 'same overlapping-window mean/std method as historical export', 'terminal_semantics': 'Endpoint continuation convention; repeated command is not a measured post-demo action or guaranteed zero-motion hold.'},
    'export_schema': 3, 'dataset_id': 'd200_paired_tail_v1_88bac96f5257',
    'bn_policy': 'imagenet_running_statistics_frozen_all_layers',
    'ema_max_decay': 0.9999, 'ema_power': 0.75, 'ema_inv_gamma': 1.0,
    'amp': True, 'initial_amp_scale': 1024.0, 'grad_clip_norm': 1.0,
    'max_consecutive_nonfinite': 8, 'max_total_nonfinite': 50,
    'validation_draws': 3, 'validation_seed': 70301,
    'diagnostic_train_per_demo': 4, 'profile_samples_per_val_demo': 2,
    'diagnostic_seed': 90413,
    'milestone_kind': 'ema_fp16_weights_only_not_resumable',
    'checkpoint_schema': 6, 'replicate_tag': 'main',
    'resume_generations_to_keep': 2,
    'condition_probe_timesteps': [0, 10, 25, 50, 75, 99],
}
assert MODE in ['train', 'evaluate']
assert CFG['event_std_floor'] > 0
assert EVAL_OPTIONS['sampling_windows'] > 0 and len(EVAL_OPTIONS['sampling_seeds']) >= 2
assert CFG['micro_batch'] * CFG['accumulation'] == 64
assert 0 < CFG['warmup_steps'] < CFG['max_steps'] <= CFG['lr_schedule_steps']
assert CFG['max_steps'] % CFG['validation_every'] == 0
assert isinstance(CFG['early_stop_enabled'], bool)
assert CFG['prediction_horizon'] == 16 and CFG['observation_horizon'] == 2
assert CFG['validation_every'] % CFG['evidence_every'] == 0
assert CFG['early_stop_patience'] > 0 and CFG['validation_draws'] > 0
assert not CFG['clip_predicted_x0'], 'z-score actions require unclipped diffusion x0.'
assert CFG['resume_generations_to_keep'] >= 2
assert all(d % CFG['group_norm_groups'] == 0 for d in CFG['unet_dims'])
assert CFG['seed'] in [42, 43, 44] and CFG['split_seed'] == 20260927
EXPECTED_DATASET_ID = 'd200_paired_tail_v1_88bac96f5257'
EXPECTED_PAIRED_FINGERPRINT = '7e86659ebc890c6ce6aa7ec6907b3bfa63d0045ed30a580aac475b89384e15c7'
EXPECTED_NORMALIZATION_HASH = '8cfb1b1d216f5c0c9752628ef745fa601c7ee1667c445e5c0d7b5a6dfc1355a5'
EXPECTED_SOURCE_PROTOCOL_HASH = '93f4f6bf54a9469be3ae4e41e2d98dda71850f41a4ca863e865f152a052e3ab3'
EXPECTED_PREPARATION_BUILD = '0dba021949ead3a91c4c40bf9ffe20e79b067061ae7c202c5e3188d09c28ae2d'
EXPECTED_TRAIN_DEMOS, EXPECTED_VAL_DEMOS = 160, 40
EXPECTED_TRAIN_SAMPLES, EXPECTED_VAL_SAMPLES = 7460, 1806
EXPECTED_RAW_SHA256 = '68f2a8cfe2502de1224f0708fb82e46da07abce108c63e721d72fc1618272f37'
EXPECTED_EXPORT_PROTOCOL_HASH = '88bac96f525758fdee4b2f059324bc90cce81f1255af30352fb8d6ecea49820e'
EXPECTED_EXPORT_BUILD = '91f30c3f7c12b3b7ba79a2b4667f8613167ef6c1d0e1a8bd55ea2107b9757302'
EXPECTED_PARENT_DATA_FINGERPRINT = '79257cd4b409d4125f682ee8517006d65ca3ff54dae9803aae06b480e2e3623b'
EXPECTED_PARENT_NORMALIZATION_HASH = '65a31662ca4501984c1f40d7226a70c5d5e5b9752718f91c2e1f27e6ca34d193'
assert CFG['tail_target_policy']['loss_policy']=='unmasked_epsilon_MSE_all_16_targets_including_endpoint_repeats'
assert MODALITY in ['rgb', 'events'] and CFG['dataset_id'] == EXPECTED_DATASET_ID

def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def utc_now():
    return datetime.now(timezone.utc).isoformat()

def json_default(value):
    if isinstance(value, np.integer): return int(value)
    if isinstance(value, np.floating): return float(value)
    if isinstance(value, np.bool_): return bool(value)
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, Path): return str(value)
    raise TypeError(f'Unsupported evidence type: {type(value).__name__}')

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp-' + uuid.uuid4().hex)
    try:
        tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False, default=json_default), encoding='utf-8')
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

RUNTIME = {
    'python': platform.python_version(), 'torch': torch.__version__,
    'torchvision': torchvision.__version__, 'numpy': np.__version__, 'h5py': h5py.__version__,
    'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0),
    'capability': list(torch.cuda.get_device_capability(0)),
}
print('Runtime:', RUNTIME)
print('Paired NVIDIA D200:', MODALITY, '| fresh ImageNet / fresh policy | dataset:', EXPECTED_DATASET_ID)
print('Mode:', MODE)
print('Run All includes real CUDA preflight. Full Colab execution has not been verified before delivery.')
