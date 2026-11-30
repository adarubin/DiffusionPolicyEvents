"""No policy/action execution: two fixed TRAIN poses, persistent noiseless V2E."""
from pathlib import Path
import numpy as np


def assert_empty_windows(stream, cameras):
    for suffix in ['previous','current']:
        for camera in cameras:
            tensor = getattr(stream,suffix)[camera]
            assert tensor.shape == (3,84,84) and np.isfinite(tensor).all()
            assert not np.count_nonzero(tensor), 'Static scene generated nonzero synthetic Events; episodes blocked'


def run_static(ctx,folder,base):
    before=base.fingerprint(ctx);env=None;stream=None;reports=[]
    with np.load(Path(ctx['request']['source_folder'])/'control_state_action.npz',allow_pickle=False) as z:
        states=z['states'].copy()
    condition=base.condition_by_id(ctx['request']['condition_id'])
    base.install_stress(ctx,condition,folder)
    try:
        for index in [0,min(11,len(states)-1)]:
            env=ctx['repair_make_environment'](ctx['SCENE_XML'],'pilot')
            ctx['verify_environment'](env)
            env.sim.set_state_from_flattened(states[index]);env.sim.forward()
            base.warm_renderer(ctx,env)
            physical=env.sim.get_state().flatten().copy()
            stream=ctx['EventStream']();gray_min={};gray_max={};checks=0
            for sample in range(100):
                images=ctx['get_observation'](env)
                np.testing.assert_array_equal(physical,env.sim.get_state().flatten())
                for cam in base.CAMERAS:
                    gray=ctx['cv2'].cvtColor(images[cam],ctx['cv2'].COLOR_RGB2GRAY)
                    gray_min[cam]=np.minimum(gray_min.get(cam,gray),gray)
                    gray_max[cam]=np.maximum(gray_max.get(cam,gray),gray)
                timestamp=sample/200
                stream.feed(images,timestamp)
                if sample and sample%10==0:
                    stream.windows(timestamp);assert_empty_windows(stream,base.CAMERAS);checks+=4
            assert sum(stream.generated.values()) == 0, 'Static V2E emitted Events outside checked windows'
            reports.append({'train_state_index':index,'source_frames':100,'tensor_checks':checks,
                            'generated_events':dict(stream.generated),
                            'max_gray_range':{c:int((gray_max[c].astype(int)-gray_min[c]).astype(int).max()) for c in base.CAMERAS}})
            stream.close();stream=None;env.close();env=None
        assert base.fingerprint(ctx)==before
        return {'status':'PASS','static_poses':reports,'scored_episodes':0,'weights_unchanged':True,
                'scope':'Two fixed TRAIN poses only; no general guarantee for all moving scenes.'}
    finally:
        if stream is not None:stream.close()
        if env is not None:env.close()
        base.save_stress(ctx,folder)
