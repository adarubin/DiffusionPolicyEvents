"""Unscored actual new-data/model source gates, explicitly split by scope."""
import json
from pathlib import Path
import time
import numpy as np
import hashlib
from camera_jitter import JitterSpec
from eval_camera_hook import install
from runtime_adapter100 import install as install100


def run(base,request,folder):
    import torch
    from OpenGL import GL
    import lighting_worker
    import resume_worker
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    native=None;cached=[];renderer=None;ctx=None
    old_install=base.install_guard
    def source_guard(context,directory):
        raw=context['get_observation']
        def profiled(env):
            render=env.sim._render_context_offscreen
            render.gl_ctx.make_current();assert int(render.con.offSamples)==4
            GL.glDisable(GL.GL_DITHER)
            return raw(env)
        context['get_observation']=profiled
        install100(context)
        resume_worker.guard['install_guard'](context,directory)
    try:
        # Direct original initializer bypasses evaluation-only mattefloor overlay.
        base.install_guard=source_guard
        ctx=lighting_worker._original_initialize(request,folder)
        hook=install(ctx,JitterSpec(amplitude_deg=.5,frequency_hz=5.,seed=20261116))
        source=Path(request['source_folder']);export=Path(request['export_folder'])
        expected=json.loads((source/'manifest.json').read_text())['provenance']['new_raw_source_sha256']
        assert hashlib.sha256((source/'raw_source.npz').read_bytes()).hexdigest()==expected
        with np.load(source/'raw_source.npz',allow_pickle=False) as z:
            states=z['states'][:3].copy();frames={c:z[c+'_frames'][:21].copy() for c in ctx['CAMERAS']};actions=z['actions'].copy()
        renderer=ctx['repair_make_environment'](ctx['SCENE_XML'],'pilot');ctx['verify_environment'](renderer)
        graphics=base.warm_renderer(ctx,renderer)
        renderer.sim.set_state_from_flattened(states[0]);renderer.sim.forward()
        native=ctx['EventStream']();native_images=[];original_feed=native.feed
        def recorded_feed(images,timestamp):
            native_images.append(dict(timestamp_s=float(timestamp),images={c:images[c].copy() for c in ctx['CAMERAS']}))
            return original_feed(images,timestamp)
        native.feed=recorded_feed
        native.feed(ctx['get_observation'](renderer),0.)
        for step in [1,2]:ctx['advance_event_stream'](renderer,native,states[step-1],states[step],step)
        assert len(native_images)==21 and [r['timestamp_s'] for r in native_images]==[i/200. for i in range(21)]
        pixels={};native_arrays={c:np.stack([r['images'][c] for r in native_images]) for c in ctx['CAMERAS']}
        np.savez_compressed(folder/'native_vs_stored_source_frames.npz',timestamps=np.arange(21)/200.,
                            **{c+'_native':native_arrays[c] for c in ctx['CAMERAS']},**{c+'_stored':frames[c] for c in ctx['CAMERAS']})
        for camera in ctx['CAMERAS']:
            delta=np.abs(native_arrays[camera].astype(np.int16)-frames[camera].astype(np.int16))
            pixels[camera]=dict(max_lsb=int(delta.max()),different_channels=int(np.count_nonzero(delta)))
        base.atomic_json(folder/'native_pixel_source_parity.json',pixels)
        assert all(r['max_lsb']<=1 for r in pixels.values()),'Actual new jitter TRAIN native RGB differs from stored source beyond1LSB'
        # Exact stored-input replay is separate from native read equivalence.
        # No distinct-render Event invariance is claimed or required.
        StoredStream=ctx['EventStream'].__bases__[0]
        cached=[StoredStream(),StoredStream()]
        for frame in range(21):
            images={c:frames[c][frame].copy() for c in ctx['CAMERAS']}
            for stream in cached:stream.feed(images,frame/200.)
            if frame in [10,20]:
                for stream in cached:stream.windows(frame/200.)
        error=0.;packed=[]
        with np.load(export/'events_policy_samples.npz',allow_pickle=False) as z:
            assert int(z['control_steps'][0])==2
            np.testing.assert_array_equal(z['action_targets'][0],actions[2:18])
            for suffix,step in [('previous',1),('current',2)]:
                observation={'proprio':z['proprio_'+suffix][0].copy()}
                np.testing.assert_allclose(observation['proprio'],np.r_[states[step,1:10],states[step,17:26]],atol=1e-6,rtol=1e-6)
                for camera in ctx['CAMERAS']:
                    actual=getattr(cached[0],suffix)[camera];other=getattr(cached[1],suffix)[camera]
                    np.testing.assert_array_equal(actual,other)
                    expected=z[camera+'_'+suffix][0]
                    maximum=float(np.max(np.abs(actual-expected)));assert maximum<=1e-5
                    error=max(error,maximum);observation[camera]=expected.copy()
                packed.append(observation)
        before=base.fingerprint(ctx)
        generator=torch.Generator(device=ctx['DEVICE']).manual_seed(90415)
        plan,projection=base.predict(ctx,*packed,generator)
        assert plan.shape==(16,7) and np.isfinite(plan).all() and np.isfinite(projection).all()
        assert base.fingerprint(ctx)==before
        guard=base.save_guard(ctx,folder);assert guard['status']=='PASS' and guard['control_endpoints_checked']==2
        stability=ctx['helper'].save_render_stability_audit(ctx,folder)
        assert not any(stability[k] for k in ['reads_outside_rgb_bound','reads_with_state_change','reads_with_proprio_change'])
        hook.save(folder/'source_camera_jitter_audit.json')
        result=dict(status='PASS',scored_episodes=0,dataset_id=request['new_eval_adapter']['binding']['dataset_id'],
            normalization_hash=request['new_eval_adapter']['binding']['normalization_hash'],training_seed=request['training_seed'],
            checkpoint_sha256=request['checkpoint_sha256'],event_input_max_abs=error,parameter_count=33894535,
            fp32_ema_strict_load=True,source_scene_policy='ORIGINAL_TRAIN_XML_MATERIALS_PRESERVED',
            canonical_dual_stream_status=guard['status'],native_guard=guard,native_graphics=graphics,
            native_pixel_source_parity=pixels,
            stored_frame_replay='Two independent persistent 100ms streams reconstructed actual packed TRAIN windows',
            distinct_render_event_invariance_claimed=False,normalization='ACTUAL_NEW_TRAIN_ONLY',weights_unchanged=True)
        np.savez_compressed(folder/'new_model_preflight_plan.npz',actions=plan,projection=projection)
        base.atomic_json(folder/'worker_result.json',result)
        return result
    finally:
        base.install_guard=old_install
        for resource in [native]+cached+[renderer]:
            if resource is not None:resource.close()
