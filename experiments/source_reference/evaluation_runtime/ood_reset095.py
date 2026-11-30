"""Isolated spatial intervention. No policy, renderer or sensor math changes."""
import numpy as np

LEVELS={'id_0_3cm':(0.,.03),'ood_3_6cm':(.03,.06),'ood_6_9cm':(.06,.09),
        'ood_9_12cm':(.09,.12),'ood_12_18cm':(.12,.18)}

def relocate_state(state,xy,level):
    a=np.asarray(state);p=np.asarray(xy,dtype=np.float64)
    if a.shape!=(32,) or not np.isfinite(a).all() or p.shape!=(2,) or not np.isfinite(p).all():
        raise ValueError('Expected finite native32 state and XY pair')
    if level not in LEVELS:raise ValueError('Unknown frozen spatial band')
    lo,hi=LEVELS[level];radius=float(np.max(np.abs(p)))
    if not (radius<=hi and (radius>lo or (lo==0 and radius==0))):
        raise ValueError('Cube center outside declared L-infinity band')
    result=a.copy();result[10:12]=p
    return result

def compare_states(a,b,same_level):
    a=np.asarray(a);b=np.asarray(b)
    assert a.shape==b.shape==(32,) and np.isfinite(a).all() and np.isfinite(b).all()
    ids=list(range(32))if same_level else [i for i in range(32)if i not in(10,11)]
    np.testing.assert_allclose(a[ids],b[ids],rtol=0,atol=1e-9,
        err_msg='Matched reset changed robot/yaw/Z/velocities/time or same-level XY')

def validate_geometry(env):
    """Read-only actual reset checks; no IK, occlusion, rendering or policy claim."""
    import itertools
    m=env.sim.model;d=env.sim.data
    geoms=np.flatnonzero(np.asarray(m.geom_bodyid)==int(env.cube_body_id))
    boxes=[int(g)for g in geoms if int(m.geom_type[g])==6]
    assert boxes,'Expected box geometry for fixed Lift cube'
    g=boxes[0];half=np.asarray(m.geom_size[g])
    local=np.array(list(itertools.product(*[[-float(v),float(v)]for v in half])))
    vertices=local@np.asarray(d.geom_xmat[g]).reshape(3,3).T+np.asarray(d.geom_xpos[g])
    tid=int(m.geom_name2id('table_collision'));assert tid>=0
    thalf=np.asarray(m.geom_size[tid]);tpos=np.asarray(d.geom_xpos[tid])
    table_ok=bool((vertices[:,:2]>=tpos[:2]-thalf[:2]).all()and(vertices[:,:2]<=tpos[:2]+thalf[:2]).all())
    contacts=[]
    for c in d.contact[:d.ncon]:
        if int(c.geom1)in geoms or int(c.geom2)in geoms:
            contacts.append(dict(geom1=int(c.geom1),geom2=int(c.geom2),distance_m=float(c.dist)))
    penetration=any(c['distance_m'] < -1e-6 for c in contacts)
    cameras={}
    for name in['agentview','robot0_eye_in_hand']:
        cid=int(m.camera_name2id(name));assert cid>=0
        points=(vertices-np.asarray(d.cam_xpos[cid]))@np.asarray(d.cam_xmat[cid]).reshape(3,3)
        depth=-points[:,2];safe=np.where(np.abs(depth)<1e-12,1e-12,depth)
        focal=42/np.tan(np.deg2rad(float(m.cam_fovy[cid])/2))
        pixels=np.c_[42+focal*points[:,0]/safe,42-focal*points[:,1]/safe]
        cameras[name]=dict(bbox_pixels=[float(pixels[:,0].min()),float(pixels[:,1].min()),float(pixels[:,0].max()),float(pixels[:,1].max())],all_vertices_inside_center76=bool((depth>0).all()and(pixels>=4).all()and(pixels<80).all()))
    return dict(status='PASS'if table_ok and not penetration and cameras['agentview']['all_vertices_inside_center76']else'FAILED',
        table_footprint_inside=table_ok,cube_penetration_detected=penetration,cube_contacts=contacts,cameras=cameras,
        scope='Actual reset pinhole-frustum/table/contact geometry before first observation; no occlusion or reachability proof; wrist visibility reported without exclusion')

def install(ctx,folder):
    """Wrap original seeded reset before first observation/stream initialization."""
    from pathlib import Path
    import json
    folder=Path(folder)
    request=ctx['request'];job=request.get('job',{})
    if request['task']!='episode':return
    xy=job['cube_xy_world_m'];level=job['ood_level'];raw_make=ctx['make_env']
    def make(seed):
        assert seed==job['environment_seed']
        env=raw_make(seed)
        try:
            assert env.sim.model.nq==16 and env.sim.model.nv==15
            model=env.sim.model
            joints=np.flatnonzero(np.asarray(model.jnt_bodyid)==int(env.cube_body_id))
            assert len(joints)==1 and int(model.jnt_type[int(joints[0])])==0
            assert int(model.jnt_qposadr[int(joints[0])])==9
            before=env.sim.get_state().flatten().copy()
            desired=relocate_state(before,xy,level)
            parts=getattr(env.robots[0],'part_controllers',None)
            if parts is None:parts=env.robots[0].composite_controller.part_controllers
            ctrl=parts['right'];goals={}
            for k in['goal_pos','goal_ori','goal_qpos']:
                v=getattr(ctrl,k,None)
                if v is not None:goals[k]=np.asarray(v).copy()
            env.sim.data.qpos[9:11]=desired[10:12]
            env.sim.forward()
            after=env.sim.get_state().flatten().copy()
            np.testing.assert_array_equal(after,desired)
            for k,v in goals.items():np.testing.assert_array_equal(v,getattr(ctrl,k))
            assert not env._check_success()
            np.testing.assert_allclose(env.sim.data.body_xpos[int(env.cube_body_id)][:2],xy,atol=1e-12,rtol=0)
            geometry=validate_geometry(env)
            audit=dict(status=geometry['status'],geometry=geometry,level=level,cube_xy_world_m=list(xy),
                radius_linf_m=float(max(abs(float(v))for v in xy)),before_state=before.tolist(),after_state=after.tolist(),
                scope='Only cubeXY changes after original seeded reset, before first policy observation/EventStream; original robot/yaw/Z/time/velocities/controller goals retained',
                original_sampler_range_m=[-.03,.03],sampler_not_final_assignment=True,
                preserved_controller_goal_fields=sorted(goals),yaw_distribution='Original rotation=None uniform[0,2pi); shared within reset group')
            np.save(folder/'ood_original_initial_state.npy',before)
            (folder/'ood_reset_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf8')
            ctx['_ood_reset_audit']=audit
            assert geometry['status']=='PASS','Actual OOD reset geometry invalid; preserve and stop without policy/physics step'
            return env
        except BaseException:
            env.close();raise
    ctx['make_env']=make
