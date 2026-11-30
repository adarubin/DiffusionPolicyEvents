# Load only the reviewed schema3 tail export. No legacy dataset or checkpoint fallback.
CAMERAS = ['agentview', 'robot0_eye_in_hand']
IMAGE_KEYS = [c+'_'+s for c in CAMERAS for s in ['previous','current']]
COMMON_KEYS = ['control_steps','control_timestamps','proprio_previous','proprio_current','action_targets','action_is_recorded','action_source_indices']
ARRAY_KEYS = set(IMAGE_KEYS + COMMON_KEYS)

def safe_child(root, relative):
    root = Path(root).resolve(); relative = Path(relative)
    assert not relative.is_absolute() and '..' not in relative.parts, 'Unsafe artifact path.'
    result = (root/relative).resolve()
    assert result.is_relative_to(root)
    return result

def verify_robot_state_layout(model_xml):
    import xml.etree.ElementTree as ET
    root = ET.fromstring(model_xml); world = root.find('worldbody'); assert world is not None
    joints = [e for e in world.iter() if e.tag in ['joint','freejoint']]
    names = [f'robot0_joint{i}' for i in range(1,8)] + ['gripper0_right_finger_joint1','gripper0_right_finger_joint2','cube_joint0']
    assert [e.get('name') for e in joints] == names
    assert [('free' if e.tag=='freejoint' else e.get('type','hinge')) for e in joints] == ['hinge']*7+['slide']*2+['free']

def validate_event_array(array, n):
    assert array.shape == (n,3,84,84) and array.dtype == np.float32
    assert np.isfinite(array).all() and (array>=0).all() and (array[:,2]<=1+1e-6).all()
    active = (array[:,0]+array[:,1])>0
    assert np.array_equal(active,array[:,2]>0), 'Event channel support mismatch.'
    if active.any(): assert array[:,2][active].min() >= math.exp(-1)-1e-4

def verify_paired_identity(index, dataset, protocol, normalization):
    assert index['status']==dataset['status']=='COMPLETED' and index['schema']==dataset['schema']==3
    assert index['dataset_id']==dataset['dataset_id']==EXPECTED_DATASET_ID==CFG['dataset_id']
    assert digest_json(protocol)==dataset['export_protocol_hash']==index['export_protocol_hash']==EXPECTED_EXPORT_PROTOCOL_HASH
    assert protocol['version']==dataset['code_version']=='paired-gpu-tail-export-d200-v1'
    assert protocol['build_sha256']==dataset['export_code_sha256']==EXPECTED_EXPORT_BUILD
    assert protocol['source_protocol_hash']==dataset['source_protocol_sha256']==EXPECTED_SOURCE_PROTOCOL_HASH
    assert protocol['raw_sha256']==EXPECTED_RAW_SHA256
    assert protocol['parent_data_fingerprint']==EXPECTED_PARENT_DATA_FINGERPRINT
    assert protocol['parent_normalization_hash']==EXPECTED_PARENT_NORMALIZATION_HASH
    assert protocol['policy']==dataset['tail_target_policy']==index['tail_target_policy']==CFG['tail_target_policy']
    assert dataset['parent_dataset_id']==protocol['parent_dataset_id']=='d200_paired_gpu_v2_93f4f6bf54a9'
    split=dataset['split'];training=split['train_demos'];validation=split['validation_demos']
    assert len(training)==len(set(training))==EXPECTED_TRAIN_DEMOS
    assert len(validation)==len(set(validation))==EXPECTED_VAL_DEMOS and set(training).isdisjoint(validation)
    assert split['source_split']=='D200' and split['source_split_seed']==CFG['split_seed']==20260927
    assert len(split['common_validation_demos'])==10 and set(split['common_validation_demos'])<=set(validation)
    assert set(split['historical_d50_train_demos'])<=set(training)
    assert split['common_validation_demos']==dataset['common_validation_demos']
    assert normalization['schema']==3 and normalization['train_demos']==training
    assert normalization['tail_target_policy']==CFG['tail_target_policy']
    assert normalization['scope']=='TRAIN_ONLY_OVERLAPPING_WINDOWS_INCLUDING_ENDPOINT_REPEATS'
    assert set(normalization['train_export_manifest_sha256'])==set(training)
    assert digest_json(normalization)==index['normalization_hash']==dataset['normalization_hash']==EXPECTED_NORMALIZATION_HASH
    assert normalization['proprio_sample_count']==EXPECTED_TRAIN_SAMPLES
    assert normalization['action_target_count']==EXPECTED_TRAIN_SAMPLES*16
    assert normalization['endpoint_repeat_action_target_count']==EXPECTED_TRAIN_DEMOS*120
    identity={'export_protocol':digest_json(protocol),'export_schema':3,'parent_data_fingerprint':EXPECTED_PARENT_DATA_FINGERPRINT,
        'demos':[{k:v for k,v in r.items() if k not in ['absolute_directory','relative_directory']} for r in dataset['demos']],
        'normalization':digest_json(normalization),'split':split}
    assert identity==dataset['fingerprint_basis']
    assert digest_json(identity)==index['paired_data_fingerprint']==dataset['paired_data_fingerprint']==EXPECTED_PAIRED_FINGERPRINT
    assert len(dataset['demos'])==len({r['demo_id'] for r in dataset['demos']})==EXPECTED_TRAIN_DEMOS+EXPECTED_VAL_DEMOS
    assert {r['demo_id'] for r in dataset['demos']}==set(training+validation)
    assert dataset['train_samples']==EXPECTED_TRAIN_SAMPLES and dataset['validation_samples']==EXPECTED_VAL_SAMPLES
    assert dataset['state_per_observation']==18 and dataset['state_total']==36
    assert dataset['observation_horizon']==2 and dataset['prediction_horizon']==16 and dataset['action_dim']==7
    return split


def verify_arrays(arrays, companion, states, actions):
    assert set(arrays)==set(companion)==ARRAY_KEYS
    for key in COMMON_KEYS:np.testing.assert_array_equal(arrays[key],companion[key])
    steps=arrays['control_steps'];times=arrays['control_timestamps'];n=len(steps);T=len(actions)
    assert states.shape==(T,32) and actions.shape==(T,7) and T>=18
    assert np.isfinite(states).all() and np.isfinite(actions).all() and (np.abs(actions)<=1+1e-6).all()
    assert steps.dtype==np.int64 and steps.ndim==1 and times.shape==(n,)
    np.testing.assert_array_equal(steps,np.arange(2,T,dtype=np.int64));assert n==T-2
    np.testing.assert_allclose(times,steps/20.,atol=1e-6,rtol=0)
    robot=np.c_[states[:,1:10],states[:,17:26]].astype(np.float32)
    for key,offset in [('proprio_previous',-1),('proprio_current',0)]:
        assert arrays[key].shape==(n,18) and arrays[key].dtype==np.float32
        np.testing.assert_allclose(arrays[key],robot[steps+offset],atol=1e-6,rtol=1e-6)
    requested=steps[:,None]+np.arange(16,dtype=np.int64)
    assert arrays['action_is_recorded'].dtype==np.bool_ and arrays['action_is_recorded'].shape==(n,16)
    assert arrays['action_source_indices'].dtype==np.int64 and arrays['action_source_indices'].shape==(n,16)
    np.testing.assert_array_equal(arrays['action_is_recorded'],requested<T)
    np.testing.assert_array_equal(arrays['action_source_indices'],np.minimum(requested,T-1))
    assert int((~arrays['action_is_recorded']).sum())==120
    assert arrays['action_targets'].shape==(n,16,7) and arrays['action_targets'].dtype==np.float32
    np.testing.assert_array_equal(arrays['action_targets'],np.asarray(actions,np.float32)[np.minimum(requested,T-1)])
    for key in IMAGE_KEYS:
        if MODALITY=='rgb':assert arrays[key].shape==(n,84,84,3) and arrays[key].dtype==np.uint8
        else:validate_event_array(arrays[key],n)
    assert all(np.isfinite(arrays[k]).all() for k in COMMON_KEYS)
    return n


SOURCE_RECORD = json.loads(SOURCE_INDEX.read_text())
DATASET_ROOT = safe_child(PROJECT_ROOT,SOURCE_RECORD['relative_root'])
DATASET_MANIFEST_PATH = DATASET_ROOT/'paired_dataset.json'
assert sha256_file(DATASET_MANIFEST_PATH)==SOURCE_RECORD['dataset_manifest_sha256']
DATASET_RECORD = json.loads(DATASET_MANIFEST_PATH.read_text())
SOURCE_PROTOCOL = json.loads((DATASET_ROOT/'protocol.json').read_text())
NORMALIZATION_PATH = safe_child(DATASET_ROOT,DATASET_RECORD['normalization_file'])
assert sha256_file(NORMALIZATION_PATH)==DATASET_RECORD['normalization_sha256']
NORMALIZATION = json.loads(NORMALIZATION_PATH.read_text())
split = verify_paired_identity(SOURCE_RECORD,DATASET_RECORD,SOURCE_PROTOCOL,NORMALIZATION)
assert json.loads(DEV_SPLIT_PATH.read_text())==split
assert sha256_file(RAW_DATASET)==EXPECTED_RAW_SHA256
train_ids,val_ids=split['train_demos'],split['validation_demos']
COMMON_VAL_IDS=split['common_validation_demos']
PAIRED_SAMPLE_FINGERPRINT=EXPECTED_PAIRED_FINGERPRINT
DATA_FINGERPRINT=EXPECTED_PAIRED_FINGERPRINT
NORMALIZATION_HASH=digest_json(NORMALIZATION)
CACHE,DATA_AUDIT,EXCLUSIONS={ },[],[]
with h5py.File(RAW_DATASET,'r') as raw:
    for record in DATASET_RECORD['demos']:
        demo=record['demo_id'];folder=safe_child(DATASET_ROOT,record['relative_directory'])
        assert folder.is_dir() and sha256_file(folder/'manifest.json')==record['manifest_sha256']
        manifest=json.loads((folder/'manifest.json').read_text())
        assert manifest['status']=='COMPLETED' and manifest['schema']==3 and manifest['dataset_id']==EXPECTED_DATASET_ID
        assert manifest['demo_id']==demo and manifest['dataset_role']==record['dataset_role']
        assert manifest['source_candidate_fingerprint']==record['source_candidate_fingerprint']
        assert manifest['export_code_sha256']==EXPECTED_EXPORT_BUILD and manifest['export_protocol_hash']==EXPECTED_EXPORT_PROTOCOL_HASH
        assert manifest['tail_target_policy']==CFG['tail_target_policy']
        assert manifest['visual_validation']['all_source_window_reconstruction']=='PASS'
        assert manifest['visual_validation']['historical_prefix_parity']=='PASS'
        assert manifest['visual_validation']['independent_event_max_abs']<=1e-5
        role='train' if demo in train_ids else 'validation'; assert record['dataset_role']==role
        if role=='train': assert NORMALIZATION['train_export_manifest_sha256'][demo]==record['manifest_sha256']
        pointer=json.loads((DATASET_ROOT/'paired_exports'/demo/'complete.json').read_text())
        assert pointer['status']=='COMPLETED' and pointer['kind']=='paired_tail_export' and pointer['schema']==3 and pointer['dataset_id']==EXPECTED_DATASET_ID and pointer['demo_id']==demo
        assert safe_child(DATASET_ROOT,pointer['relative_directory'])==folder.resolve() and pointer['manifest_sha256']==record['manifest_sha256']
        for modality,key in [('rgb','rgb_sha256'),('events','events_sha256')]:
            name=modality+'_policy_samples.npz'
            assert sha256_file(folder/name)==record[key]==manifest['files'][name]
        chosen=MODALITY+'_policy_samples.npz';other=('events' if MODALITY=='rgb' else 'rgb')+'_policy_samples.npz'
        with np.load(folder/chosen,allow_pickle=False) as z: arrays={k:z[k].copy() for k in z.files}
        # Companion camera bytes were hashed above; only shared arrays need decompression.
        with np.load(folder/other,allow_pickle=False) as z:
            assert set(z.files)==ARRAY_KEYS
            companion={k:z[k].copy() for k in COMMON_KEYS}; companion.update({k:None for k in IMAGE_KEYS})
        group=raw['data/'+demo];verify_robot_state_layout(group.attrs['model_file'])
        n=verify_arrays(arrays,companion,group['states'][:],group['actions'][:]); assert n==record['samples']
        arrays['source_indices']=np.arange(n,dtype=np.int64);CACHE[demo]=arrays
        DATA_AUDIT.append({'demo_id':demo,'split':role,'samples':n,'export_manifest_sha256':record['manifest_sha256'],
            'rgb_sha256':record['rgb_sha256'],'events_sha256':record['events_sha256'],'source_candidate_fingerprint':record['source_candidate_fingerprint'],
            'endpoint_repeat_slots':int((~arrays['action_is_recorded']).sum()),'coverage':manifest['coverage']})
        print(demo,':',n,'verified paired',MODALITY,'samples')

prop_mean=np.asarray(NORMALIZATION['proprio_mean'],np.float32);prop_std=np.asarray(NORMALIZATION['proprio_std'],np.float32)
act_mean=np.asarray(NORMALIZATION['action_mean'],np.float32);act_std=np.asarray(NORMALIZATION['action_std'],np.float32)
assert prop_mean.shape==prop_std.shape==(36,) and act_mean.shape==act_std.shape==(7,)
assert all(np.isfinite(a).all() for a in [prop_mean,prop_std,act_mean,act_std])
assert (prop_std>0).all() and (act_std>0).all()
for camera in CAMERAS:
    mean=np.asarray(NORMALIZATION['event_pixel_zscore'][camera]['mean']);std=np.asarray(NORMALIZATION['event_pixel_zscore'][camera]['std'])
    assert mean.shape==std.shape==(3,) and np.isfinite(mean).all() and np.isfinite(std).all() and (std>0).all()

def config_identity(config):
    return digest_json({'code':CODE_VERSION,'code_sha256':CODE_SHA256,'config':config,'data':DATA_FINGERPRINT,'normalization':NORMALIZATION_HASH})

def run_identity(config):
    return f"d200_{config['modality']}_paired_gpu_tail_fixed4500_v1_seed{config['seed']}_{config_identity(config)[:12]}"

CONFIG_HASH=config_identity(CFG);RUN_ID=run_identity(CFG)
RGB_CONFIG=copy.deepcopy(CFG);RGB_CONFIG.update(modality='rgb',visual_normalization='fixed_imagenet')
REFERENCE_RUN_ID=run_identity(RGB_CONFIG);REFERENCE_CONFIG_HASH=config_identity(RGB_CONFIG)
RGB_RUN_DIR=PROJECT_ROOT/'artifacts/checkpoints/rgb'/REFERENCE_RUN_ID
RGB_HISTORY=[]
if MODALITY=='events':
    assert (RGB_RUN_DIR/'run_config.json').is_file(), 'Run the NEW Notebook04 paired RGB experiment before Notebook05.'
    rgb_record=json.loads((RGB_RUN_DIR/'run_config.json').read_text())
    assert rgb_record['run_id']==REFERENCE_RUN_ID and rgb_record['config']==RGB_CONFIG and rgb_record['config_hash']==REFERENCE_CONFIG_HASH
    assert rgb_record['data_fingerprint']==DATA_FINGERPRINT and rgb_record['normalization_hash']==NORMALIZATION_HASH
    rgb_status=json.loads((RGB_RUN_DIR/'status.json').read_text());assert rgb_status['status']=='COMPLETED' and rgb_status['stop_reason']=='budget_exhausted' and rgb_status['durable_step']==CFG['max_steps'], 'Complete the matched fixed-budget RGB run first.'
    with open(RGB_RUN_DIR/'evidence/validation_history.csv',newline='') as f: rgb_rows=list(csv.DictReader(f))
    assert rgb_rows and all(r['run_id']==REFERENCE_RUN_ID for r in rgb_rows)
    RGB_HISTORY=[{'step':int(r['step']),'ema_demo_mean':float(r['ema_demo_mean']),'raw_demo_mean':float(r['raw_demo_mean']), 'ema_common_demo_mean':float(r['ema_common_demo_mean']), 'raw_common_demo_mean':float(r['raw_common_demo_mean'])} for r in rgb_rows]
RUN_DIR=CHECKPOINT_ROOT/RUN_ID;EVIDENCE_DIR=RUN_DIR/'evidence';MILESTONE_DIR=RUN_DIR/'milestones'
assert RUN_DIR.resolve().is_relative_to(CHECKPOINT_ROOT.resolve())
if MODE=='evaluate': assert (RUN_DIR/'run_config.json').is_file(), 'Evaluation cannot create a new training run.'
for path in [RUN_DIR,EVIDENCE_DIR,MILESTONE_DIR]: path.mkdir(parents=True,exist_ok=True)
RUN_RECORD={'run_id':RUN_ID,'config_hash':CONFIG_HASH,'code_version':CODE_VERSION,'code_sha256':CODE_SHA256,'config':CFG,
    'data_fingerprint':DATA_FINGERPRINT,'paired_sample_fingerprint':PAIRED_SAMPLE_FINGERPRINT,'normalization_hash':NORMALIZATION_HASH,
    'dataset_id':EXPECTED_DATASET_ID,'modality':MODALITY,'rgb_reference_run_id':REFERENCE_RUN_ID if MODALITY=='events' else None}
if (RUN_DIR/'run_config.json').exists():
    assert json.loads((RUN_DIR/'run_config.json').read_text())==RUN_RECORD
    assert digest_json(json.loads((RUN_DIR/'normalization.json').read_text()))==NORMALIZATION_HASH
else:
    atomic_json(RUN_DIR/'run_config.json',RUN_RECORD);atomic_json(RUN_DIR/'normalization.json',NORMALIZATION)
atomic_json(EVIDENCE_DIR/'data_audit.json',{'dataset_id':EXPECTED_DATASET_ID,'data_fingerprint':DATA_FINGERPRINT,
    'raw_hash':EXPECTED_RAW_SHA256,'split':split,'per_demo':DATA_AUDIT,'excluded':EXCLUSIONS,
    'source_protocol':SOURCE_PROTOCOL,'normalization_hash':NORMALIZATION_HASH,'state_warning':CFG['state_contract'],'tail_target_policy':CFG['tail_target_policy']})

class PairedDataset(Dataset):
    def __init__(self,demo_ids,training=False):
        self.training=training
        self.samples=[(d,i) for d in demo_ids for i in range(len(CACHE[d]['control_steps']))]
    def get(self,index,crop_mode=None,crop_rng=None):
        demo,i=self.samples[index];z=CACHE[demo];out={}
        random_crop=self.training if crop_mode is None else crop_mode=='random'
        rng=random if crop_rng is None else crop_rng;c=CFG['crop_size']
        for camera in CAMERAS:
            top=rng.randint(0,84-c) if random_crop else (84-c)//2
            left=rng.randint(0,84-c) if random_crop else (84-c)//2
            a=np.stack([z[camera+'_previous'][i],z[camera+'_current'][i]])
            if MODALITY=='rgb':
                a=a[:,top:top+c,left:left+c,:].transpose(0,3,1,2).astype(np.float32)/255.
                mean=NORMALIZATION['rgb_image_mean'];std=NORMALIZATION['rgb_image_std']
            else:
                a=a[:,:,top:top+c,left:left+c]
                mean=NORMALIZATION['event_pixel_zscore'][camera]['mean'];std=NORMALIZATION['event_pixel_zscore'][camera]['std']
            a=(a-np.asarray(mean,np.float32)[None,:,None,None])/np.asarray(std,np.float32)[None,:,None,None]
            out[camera]=torch.from_numpy(np.ascontiguousarray(a,np.float32))
        p=np.r_[z['proprio_previous'][i],z['proprio_current'][i]]
        out['proprio']=torch.from_numpy(((p-prop_mean)/prop_std).astype(np.float32))
        out['actions']=torch.from_numpy(((z['action_targets'][i]-act_mean)/act_std).astype(np.float32))
        out['demo_id'],out['local_index']=demo,int(z['source_indices'][i])
        return out
    def __getitem__(self,index): return self.get(index)
    def __len__(self): return len(self.samples)

class BatchStream:
    """Exact shuffled cursor; no DataLoader prefetch/workers or dropped tail."""
    def __init__(self, n, seed):
        self.n, self.rng = n, random.Random(seed)
        self.order, self.cursor, self.epochs = [], 0, 0
    def next_indices(self, batch_size):
        result = []
        while len(result) < batch_size:
            if self.cursor == len(self.order):
                self.order = list(range(self.n))
                self.rng.shuffle(self.order)
                self.cursor = 0
                self.epochs += 1
            count = min(batch_size-len(result), self.n-self.cursor)
            result.extend(self.order[self.cursor:self.cursor+count])
            self.cursor += count
        return result
    def state_dict(self):
        return {'n': self.n, 'order': self.order[:], 'cursor': self.cursor,
                'epochs': self.epochs, 'rng': self.rng.getstate()}
    def load_state_dict(self, state):
        assert state['n'] == self.n
        self.order, self.cursor, self.epochs = state['order'][:], state['cursor'], state['epochs']
        self.rng.setstate(state['rng'])

def to_device(batch):
    return {k: v.to(DEVICE) if torch.is_tensor(v) and k != 'local_index' else v for k, v in batch.items()}

def batch_from(dataset, indices, crop_mode=None, crop_seed=0):
    rng = random.Random(crop_seed) if crop_mode is not None else None
    return to_device(default_collate([dataset.get(i, crop_mode, rng) for i in indices]))


train_dataset,val_dataset=PairedDataset(train_ids,True),PairedDataset(val_ids,False)
train_eval_dataset=PairedDataset(train_ids,False)
assert (len(train_dataset),len(val_dataset))==(EXPECTED_TRAIN_SAMPLES,EXPECTED_VAL_SAMPLES)
print('RUN_ID:',RUN_ID,'|',MODALITY,'| reviewed NVIDIA source:',EXPECTED_DATASET_ID)
print('Samples:',len(train_dataset),'train /',len(val_dataset),'validation; shared fingerprint:',DATA_FINGERPRINT)

def audit_visual_inputs(cache, training_ids, validation_ids):
    rows=[]
    for label,ids in [('train',training_ids),('validation',validation_ids)]:
        for camera in CAMERAS:
            if MODALITY=='rgb': mean=NORMALIZATION['rgb_image_mean'];std=NORMALIZATION['rgb_image_std']
            else: mean=NORMALIZATION['event_pixel_zscore'][camera]['mean'];std=NORMALIZATION['event_pixel_zscore'][camera]['std']
            total=np.zeros(3,np.float64);square=total.copy();active=total.copy();max_abs=total.copy();count=0
            for demo in ids:
                for suffix in ['previous','current']:
                    value=cache[demo][camera+'_'+suffix]
                    value=value.transpose(0,3,1,2).astype(np.float64)/255. if MODALITY=='rgb' else value.astype(np.float64)
                    normalized=(value-np.asarray(mean)[:,None,None])/np.asarray(std)[:,None,None]
                    assert np.isfinite(normalized).all()
                    count+=value.shape[0]*84*84
                    total+=normalized.sum((0,2,3));square+=np.square(normalized).sum((0,2,3))
                    active+=np.count_nonzero(value,axis=(0,2,3));max_abs=np.maximum(max_abs,np.abs(normalized).max((0,2,3)))
            for channel in range(3):
                rows.append({'split':label,'camera':camera,'channel':channel,'modality':MODALITY,'pixels':count,
                    'mean_z':float(total[channel]/count),'std_z':float(np.sqrt(max(square[channel]/count-(total[channel]/count)**2,0))),
                    'active_fraction':float(active[channel]/count),'max_abs_z':float(max_abs[channel]),
                    'scope':'uncropped input audit; saved train-only statistics are not refitted'})
    return rows

atomic_json(EVIDENCE_DIR/'visual_input_audit.json',audit_visual_inputs(CACHE,train_ids,val_ids))
# Preview only a training sample, with unchanged raw modality values.
preview_demo=train_ids[0];preview=CACHE[preview_demo]
fig,axes=plt.subplots(2,4 if MODALITY=='events' else 2,figsize=(12,6))
for row,camera in enumerate(CAMERAS):
    for col,suffix in enumerate(['previous','current']):
        value=preview[camera+'_'+suffix][0]
        if MODALITY=='rgb': axes[row,col].imshow(value);axes[row,col].set_title(camera+' / '+suffix)
        else:
            for channel in range(3):
                if suffix=='current': axes[row,channel+1].imshow(value[channel],cmap='magma' if channel<2 else 'viridis');axes[row,channel+1].set_title(camera+' / '+CFG['event_channels'][channel])
            if suffix=='previous': axes[row,0].imshow(value[2],cmap='viridis');axes[row,0].set_title(camera+' / previous time surface')
for ax in axes.flat: ax.axis('off')
fig.suptitle('NEW paired source | '+MODALITY+' | '+preview_demo)
fig.tight_layout();fig.savefig(EVIDENCE_DIR/'visual_input_preview.png',dpi=140);plt.close(fig)
