"""Read-only MuJoCo material lookup through robosuite's underlying model."""
import mujoco

def material_id(wrapper, name):
    raw=getattr(wrapper,'_model',None)
    if not isinstance(raw,mujoco.MjModel):
        raise TypeError('Require robosuite MjModel wrapping a native MuJoCo model')
    ident=int(mujoco.mj_name2id(raw,mujoco.mjtObj.mjOBJ_MATERIAL,name))
    assert ident>=0, 'Required material is missing: '+name
    assert mujoco.mj_id2name(raw,mujoco.mjtObj.mjOBJ_MATERIAL,ident)==name
    return ident

def floor_material_id(wrapper):
    return material_id(wrapper,'floorplane')
