# PZA's Kenshi Motion Lab - command line. Author: PZA. GPLv3.
#   python -m motionlab rig      <model.glb | model.mesh> -o <out folder> [--plan insect|quadruped|biped|crab|bird|auto] [--budget creature] [--gifs]
#   python -m motionlab export   <rigged.glb> -o <out folder> [--name stem] [--clips a,b] [--max-texture 2048]
#   python -m motionlab decimate <model.glb> -o <out.glb> [--budget creature|large|gear|weapon | --target-tris N]
#   python -m motionlab sequence <rigged.glb> --steps "walk:2,run:1.5:0.3" -o <out.glb> [--gif out.gif]
#   python -m motionlab view     <rigged.glb> [--clip walk] -o <file.gif>
#   python -m motionlab info     <model.glb | model.mesh>
#   python -m motionlab studio   <model.glb | model.mesh> [--against <Kenshi .skeleton>] [--spec m.move.json] [--audit ref] -o <out folder>
#   python -m motionlab analyze  <ref clip .glb | .skeleton> -o <out.move.json> [--clip name] [--fps 60]
#   python -m motionlab synthesize <model.glb | model.mesh> --spec <move.json> -o <out.glb> [--amor START:END] [--skinned-clearance] [--gif out.gif]
#   python -m motionlab refine   <rigged.glb> -o <out.glb> [--clip name] [--amor START:END] [--skinned-clearance]
#   python -m motionlab retarget <ref.glb> <target.glb | .mesh> -o <out.json> [--mode biped|quadruped] [--iters 40]
#   python -m motionlab interact <rigged.glb> --object-keys <keys.json> -o <out.glb> [--hands r,l]
#   python -m motionlab auto     <video.mp4 | anim.hkx | ref.glb | move.json> -o <out folder> [--race human_male|shek_male|hive_worker|skeleton]
import argparse, json, os, sys
import numpy as np


def _load(path, skeleton=None):
    from .pipeline import _load as L
    return L(path, skeleton)


def cmd_rig(a):
    from .pipeline import rig_file
    kw = {k: getattr(a, k) for k in ('skeleton', 'name', 'plan', 'landmarks', 'leg_bones', 'wing_bones', 'antenna_bones',
                                     'abdomen_bones', 'arm_bones', 'ground_wings', 'clips', 'fps', 'gifs', 'own_rig',
                                     'references', 'budget', 'target_tris')}
    rig_file(a.model, a.out, **kw)


def cmd_export(a):
    from . import asset_export
    clips = [c.strip() for c in a.clips.split(',') if c.strip()] if a.clips else None
    asset_export.export_asset(a.model, a.out, name=a.name, clips=clips, prefix=a.prefix,
                              fps=a.fps, travel=a.travel, max_texture=a.max_texture)


def cmd_decimate(a):
    from . import decimate, gltf
    m = _load(a.model, a.skeleton)
    target = decimate.resolve_target(a.budget, a.target_tris)
    m2 = decimate.decimate_model(m, target)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    sz = gltf.write_glb(a.out, m2)
    print('wrote %s (%.1f KB, %d tris)' % (a.out, sz / 1024.0, len(m2.tris)))


def cmd_sequence(a):
    from . import bake, existing, gltf, motion, sequence
    m = _load(a.model, a.skeleton)
    if m.skeleton is None:
        sys.exit('no skeleton in %s (rig it first or pass --skeleton)' % a.model)
    rm = existing.rigmap_from_skeleton(m)
    if rm is None:
        sys.exit('unrecognised skeleton in %s' % a.model)
    drv = motion.Driver(motion.Rig(m.skeleton, rm), ground_wings=a.ground_wings)
    clip, meta = sequence.build_sequence(drv, a.steps, fps=a.fps, name=a.name, travel=not a.in_place)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    sz = gltf.write_glb(a.out, m, [clip], tails=rm.get('tails'))
    print('wrote %s (%.1f KB, %d frames, %.2f s, %d joins)' % (
        a.out, sz / 1024.0, meta['frames'], meta['length_s'], len(meta['joins'])))
    if a.gif:
        rc = gltf.read_clips(a.out)
        back = gltf.load_glb(a.out)
        bake.gif_from_clip(back, back.skeleton, rc[clip.name], float(clip.times[-1]), a.gif, fps=a.fps, label=clip.name)
        print('wrote', a.gif)


def cmd_view(a):
    from . import gltf, bake
    m = gltf.load_glb(a.model)
    if m.skeleton is None: sys.exit('no skin in %s' % a.model)
    rc = gltf.read_clips(a.model)
    if not rc: sys.exit('no animations in %s' % a.model)
    name = a.clip or sorted(rc)[0]
    if name not in rc: sys.exit('no clip %r (has: %s)' % (name, ', '.join(sorted(rc))))
    length = max(ch['times'][-1] for ch in rc[name].values())
    bake.gif_from_clip(m, m.skeleton, rc[name], length, a.out, fps=a.fps, label=name, bones=a.bones, yaw=a.yaw, pitch=a.pitch)
    print('wrote', a.out)


def cmd_info(a):
    m = _load(a.model, a.skeleton)
    print('%s: %d vertices, %d triangles' % (a.model, len(m.verts), len(m.tris)))
    lo, hi = m.bounds(); print('bounds (m): %s .. %s' % (np.round(lo, 3), np.round(hi, 3)))
    if m.skeleton is not None:
        nz = (m.weights > 1e-6).sum(1)
        print('skeleton: %d bones; weights per vertex: max %d (Kenshi reads 3)' % (len(m.skeleton), nz.max()))
        print('bones:', ', '.join(m.skeleton.names))
    if a.model.lower().endswith('.glb'):
        from .gltf import read_clips
        rc = read_clips(a.model); print('clips:', ', '.join(rc) or 'none')


def cmd_studio(a):
    from . import studio
    m = _load(a.model, a.skeleton)
    if m.skeleton is None: sys.exit('no skeleton in %s (give --skeleton)' % a.model)
    studio.build(m, a.out, against=a.against, clips=tuple(c.strip() for c in a.clips.split(',') if c.strip()), gifs=not a.no_gifs,
                 specs=a.spec or (), audit=a.audit)


def cmd_analyze(a):
    from . import analyze
    try: analyze.main(a.ref, a.out, clip=a.clip, fps=a.fps, mirror=a.mirror)
    except (analyze.AnalyzeError, analyze.SpecError) as e: sys.exit('analyze: %s' % e)


def cmd_synthesize(a):
    from . import bake, existing, gltf, motion, passes
    m = _load(a.model, a.skeleton)
    if m.skeleton is None: sys.exit('no skeleton in %s (rig it first or pass --skeleton)' % a.model)
    rm = existing.rigmap_from_skeleton(m)
    if rm is None: sys.exit('unrecognised skeleton in %s' % a.model)
    drv = motion.Driver(motion.Rig(m.skeleton, rm))
    try:
        spec = passes.mirror_spec(a.spec) if a.mirror else a.spec
        clip, tel = passes.synthesize(drv, spec, fps=a.fps, smooth_iters=a.smooth_iters, name=a.name)
    except passes.SpecError as e: sys.exit('synthesize: %s' % e)
    if a.amor:
        from . import amor
        if str(a.amor).strip().lower() == 'auto':
            tel['amor'] = amor.refine_clip_airborne_auto(clip, m.skeleton)
        else:
            t0, t1 = _parse_amor_window(a.amor, float(clip.times[-1]))
            tel['amor'] = amor.refine_clip_airborne(clip, m.skeleton, t0, t1)
    if a.skinned_clearance:
        from . import skinned_retarget
        tel['skinned_clearance'] = skinned_retarget.refine_clip_skinned_clearance(
            clip, m, clearance_m=a.clearance_m
        )
    if a.footskate:
        from . import footskate
        tel['footskate'] = footskate.cleanup_footskate(clip, m.skeleton)
    if getattr(a, 'balance', False):
        from . import balance
        tel['balance'] = balance.refine_clip_balance(clip, m.skeleton)
    if not a.no_anatomy_repair:
        from . import anatomy_critic
        tel['anatomy'] = anatomy_critic.repair_clip_recursive(clip, m.skeleton)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    sz = gltf.write_glb(a.out, m, [clip], tails=rm.get('tails'))
    tp = a.telemetry or os.path.splitext(a.out)[0] + '.telemetry.json'
    with open(tp, 'w', encoding='utf-8') as f: json.dump(tel, f, indent=1)
    p1, p4 = tel['passes']['pass1'], tel['passes']['pass4']
    print('wrote %s (%.1f KB, %d frames, %.2f s, hits at %s s); pelvis jerk %.0f -> %.0f, hip speed step %.2f -> %.2f m/s'
          % (a.out, sz / 1024.0, tel['frames'], tel['length_s'], tel['hit_frames_s'], p1['pelvis_jerk'], p4['pelvis_jerk'],
             p1['max_hip_dv'], p4['max_hip_dv']))
    print('wrote', tp)
    for w in tel.get('warnings', []): print('warning:', w)
    if a.gif:
        rc = gltf.read_clips(a.out); back = gltf.load_glb(a.out)
        bake.gif_from_clip(back, back.skeleton, rc[clip.name], float(clip.times[-1]), a.gif, fps=a.fps, label=clip.name)
        print('wrote', a.gif)


def _parse_amor_window(spec_str, length_s):
    s = str(spec_str).strip().lower()
    if s in ('auto', 'all', 'full'):
        return 0.0, float(length_s)
    parts = s.split(':')
    if len(parts) != 2:
        sys.exit('invalid --amor window %r (expected START:END in seconds, or auto)' % spec_str)
    return float(parts[0]), float(parts[1])


def _clip_from_glb(path, clip_name=None, fps=30):
    from . import bake, gltf, mathx as mx
    m = gltf.load_glb(path)
    if m.skeleton is None:
        sys.exit('no skin in %s' % path)
    rc = gltf.read_clips(path)
    if not rc:
        sys.exit('no animations in %s' % path)
    name = clip_name or sorted(rc)[0]
    if name not in rc:
        sys.exit('no clip %r (has: %s)' % (name, ', '.join(sorted(rc))))
    cn = rc[name]
    length = max(float(ch['times'][-1]) for ch in cn.values())
    n = max(2, int(round(length * float(fps))) + 1)
    ts = np.linspace(0.0, length, n)
    sk = m.skeleton
    nb = len(sk.names)
    Q = np.zeros((n, nb, 4), dtype=np.float64)
    T = np.zeros((n, nb, 3), dtype=np.float64)
    S = np.zeros((n, nb, 3), dtype=np.float64)
    for fi, tt in enumerate(ts):
        mats = bake.sample_read_clip(sk, cn, float(tt))
        for b, M in enumerate(mats):
            T[fi, b], Q[fi, b], S[fi, b] = mx.decompose(M)
    tracks = {b: {'r': Q[:, b], 't': T[:, b], 's': S[:, b]} for b in range(nb)}
    return m, bake.Clip(name, ts, tracks, loop=False)


def cmd_refine(a):
    from . import amor, bake, gltf, skinned_retarget
    m, clip = _clip_from_glb(a.model, a.clip, fps=a.fps)
    report = {'clip': clip.name, 'frames': len(clip.times)}
    if a.amor:
        if str(a.amor).strip().lower() == 'auto':
            report['amor'] = amor.refine_clip_airborne_auto(clip, m.skeleton)
        else:
            t0, t1 = _parse_amor_window(a.amor, float(clip.times[-1]))
            report['amor'] = amor.refine_clip_airborne(clip, m.skeleton, t0, t1)
    if a.skinned_clearance:
        report['skinned_clearance'] = skinned_retarget.refine_clip_skinned_clearance(
            clip, m, clearance_m=a.clearance_m
        )
    if a.footskate:
        from . import footskate
        report['footskate'] = footskate.cleanup_footskate(clip, m.skeleton)
    if getattr(a, 'balance', False):
        from . import balance
        report['balance'] = balance.refine_clip_balance(clip, m.skeleton)
    if a.anatomy_repair:
        from . import anatomy_critic
        report['anatomy'] = anatomy_critic.repair_clip_recursive(clip, m.skeleton)
    if a.hinges:
        from . import hinge
        report['hinges'] = hinge.repair_clip(clip, m.skeleton)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    sz = gltf.write_glb(a.out, m, [clip])
    rp = a.report or os.path.splitext(a.out)[0] + '.refine.json'
    with open(rp, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    print('wrote %s (%.1f KB); report %s' % (a.out, sz / 1024.0, rp))
    if a.gif:
        rc = gltf.read_clips(a.out); back = gltf.load_glb(a.out)
        bake.gif_from_clip(back, back.skeleton, rc[clip.name], float(clip.times[-1]), a.gif, fps=a.fps, label=clip.name)
        print('wrote', a.gif)


def cmd_retarget(a):
    from . import mathx as mx, reactor, reference
    sk_src, clip_src, length = reference.load_reference(a.ref)
    ts, pos_src = reference.sample_positions(sk_src, clip_src, length, fps=a.fps)
    src_rest_pos = {r: pos_src[r][0] for r in pos_src}
    src_rest_rot = {r: np.eye(3) for r in pos_src}

    m_tgt = _load(a.target, a.skeleton)
    if m_tgt.skeleton is None:
        sys.exit('no skeleton in target %s (pass --skeleton)' % a.target)
    sk_t = m_tgt.skeleton
    n_b = len(sk_t.names)
    W = [None] * n_b
    for bi in range(n_b):
        M = mx.trs(sk_t.rest_t[bi], sk_t.rest_q[bi], sk_t.rest_s[bi])
        p = sk_t.parents[bi]
        W[bi] = M if p < 0 else (W[p] @ M)

    roles_t = reference.roles(sk_t)
    tgt_rest_pos = {r: W[bi][:3, 3] for r, bi in roles_t.items()}
    tgt_rest_rot = {r: W[bi][:3, :3] for r, bi in roles_t.items()}
    # Map quadruped paws if target is a quadruped skeleton (front hands -> fl/fr, rear feet -> bl/br)
    if a.mode == 'quadruped':
        for src_r, q_r in (('l_hand', 'fl_foot'), ('r_hand', 'fr_foot'),
                           ('l_foot', 'bl_foot'), ('r_foot', 'br_foot')):
            if src_r in tgt_rest_pos and q_r not in tgt_rest_pos:
                tgt_rest_pos[q_r] = tgt_rest_pos[src_r]
                tgt_rest_rot[q_r] = tgt_rest_rot[src_r]
        pairs = reactor.HUMAN_TO_QUADRUPED_CORRESPONDENCES
    else:
        pairs = reactor.BIPED_CORRESPONDENCES

    params, s_pos, _, rep = reactor.optimize_bilevel_retarget(
        src_rest_pos, src_rest_rot, tgt_rest_pos, tgt_rest_rot,
        pos_src, pairs=pairs, dt=1.0 / float(a.fps), n_iters=a.iters,
    )
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out_data = {
        'mode': a.mode,
        'fps': float(a.fps),
        'frames': len(ts),
        'report': rep,
        'params': params.to_dict(),
    }
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out_data, f, indent=2)
    print('wrote %s (mode=%s, scale=%.3f, loss %.5f -> %.5f)' % (
        a.out, a.mode, rep['scale'], rep['loss_start'], rep['loss_end']))


def cmd_refit(a):
    from . import refit
    under = [u.strip() for u in (a.under_layer or []) if u.strip()]
    _, rep = refit.refit_garment(
        garment_path=a.garment,
        out_path=a.out,
        src_race=a.src_race,
        tgt_race=a.tgt_race,
        src_mesh=a.src_mesh,
        src_skel=a.src_skel,
        tgt_mesh=a.tgt_mesh,
        tgt_skel=a.tgt_skel,
        under_layers=under,
        kenshi_dir=a.kenshi_dir,
        eps_m=a.eps_m,
        iters=a.iters,
        preview_png=a.preview,
    )
    m = rep['metrics']
    print('wrote %s (%s -> %s: pen_verts %d -> %d, worst %.4fm -> %.4fm, lap_drift=%.2fmm)' % (
        a.out, rep['src_race'], rep['tgt_race'],
        m['pen_verts_before'], m['pen_verts_after'],
        m['worst_clearance_before_m'], m['worst_clearance_after_m'], m['laplacian_drift_mm']))


def cmd_interact(a):
    from . import bake, gltf, mathx as mx, mochi
    m, clip = _clip_from_glb(a.model, a.clip, fps=a.fps)
    with open(a.object_keys, 'r', encoding='utf-8') as f:
        od = json.load(f)
    kt = [float(k['t']) for k in od['keyframes']]
    kp = [k['pos'] for k in od['keyframes']]
    kr = [mx.q_to_m3(mx.q_exp(np.deg2rad(k.get('rot_deg', [0, 0, 0])))) for k in od['keyframes']]
    _, obj_pos, obj_rot = mochi.author_from_sparse_keyframes(kt, kp, kr, fps=a.fps)
    # Match clip frame count
    T = len(clip.times)
    if len(obj_pos) != T:
        u_src = np.linspace(0.0, 1.0, len(obj_pos))
        u_dst = np.linspace(0.0, 1.0, T)
        obj_pos = np.column_stack([np.interp(u_dst, u_src, obj_pos[:, c]) for c in range(3)])
        idx = np.clip(np.round(u_dst * (len(obj_rot) - 1)).astype(int), 0, len(obj_rot) - 1)
        obj_rot = obj_rot[idx]
    surf = np.asarray(od.get('surface_points', [[0.0, 0.0, 0.0]]), dtype=np.float64)
    hands = tuple(h.strip().lower() for h in a.hands.split(',') if h.strip())
    rep = mochi.refine_clip_object_interaction(
        clip, m.skeleton, obj_pos, obj_rot, surf, hands=hands, thresh_m=a.thresh_m
    )
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    sz = gltf.write_glb(a.out, m, [clip])
    rp = a.report or os.path.splitext(a.out)[0] + '.interact.json'
    with open(rp, 'w', encoding='utf-8') as f:
        json.dump(rep, f, indent=2)
    print('wrote %s (%.1f KB); report %s' % (a.out, sz / 1024.0, rp))
    if a.gif:
        rc = gltf.read_clips(a.out); back = gltf.load_glb(a.out)
        bake.gif_from_clip(back, back.skeleton, rc[clip.name], float(clip.times[-1]), a.gif, fps=a.fps, label=clip.name)
        print('wrote', a.gif)


def _parse_lead_edge_arg(val):
    if not val:
        return None                      # not given: a two-handed bladed sheet may turn it on
    s = str(val).strip().lower()
    if s in ('true', 'yes', 'on'):
        return True
    if s in ('false', 'no', 'off'):
        return False                     # given as off: stays off whatever the sheet says
    if ':' in s:
        deg_s, since_s = s.split(':', 1)
        return (float(deg_s), float(since_s))
    return float(s)


def cmd_auto(a):
    from . import auto
    own_w = False
    if a.own_weapon:
        own_w = 'free' if a.own_weapon == 'free' else True
    pace_cfg = {'kind': a.pace} if a.pace else None
    le = _parse_lead_edge_arg(a.lead_edge)
    kw = dict(
        name=a.name, mesh=a.mesh, skeleton=a.skeleton,
        kenshi_dir=a.kenshi_dir, fps=a.fps, amor_window=a.amor, clearance_m=a.clearance_m,
        moving_cam=a.moving_cam, strict_conf=a.strict_conf, capture=a.capture, mirror=a.mirror,
        make_gif=not (a.no_gif or a.cloud), skip_footskate=a.no_footskate, skip_masked_spans=a.no_masked_spans,
        weapon=a.weapon, blend_idle=a.blend_idle, idle_pose=a.idle_pose, loop=a.loop, grip=a.grip,
        lock_stance_legs=a.lock_stance_legs, two_hands=a.two_hands, handle=a.handle,
        own_weapon=own_w, pace=pace_cfg, lead_edge=le, likeness=a.likeness, hinges=not a.no_hinges,
        apply_balance=a.balance, hip_footwork=False if a.no_hip_footwork else a.hip_footwork,
        director=a.director, director_window=a.director_window, blade_len=a.blade_len, skill=a.skill,
        turntable=a.turntable, check_armor=a.check_armor,
        trim=a.trim, cloud_mode=a.cloud,
    )
    if a.races:
        auto.run_auto_batch(a.input, a.out, races=a.races, **kw)
    else:
        auto.run_auto(a.input, a.out, race=a.race, **kw)


def cmd_choreograph(a):
    from . import auto, combat_eval, gltf
    rep = auto.run_auto(
        a.spec, a.out, race=a.race, kenshi_dir=a.kenshi_dir, fps=a.fps,
        weapon=a.weapon, apply_balance=a.balance, cloud_mode=not a.gif, make_gif=a.gif,
    )
    ch = rep.get('choreography') or {}
    status = 'ALL GREEN' if ch.get('all_green') else ('%d ISSUE(S)' % ch.get('issue_count', 0))
    print('[motionlab choreograph] %s (%s)' % (ch.get('move', a.spec), status))
    for line in ch.get('prescriptions', []):
        print('  -', line)
    tech = rep.get('combat_technique') or {}
    if tech.get('cat'):
        print('  technique: %s %s, hit=%.2fs (%.3f), reach=%.2fm, speed=%.1f m/s' % (
            tech['cat'], tech.get('direction_name', ''), tech.get('hit_time_s', 0),
            tech.get('hit', 0), tech.get('reach', 0), tech.get('peak_speed_m_s', 0)))


def cmd_package(a):
    from . import modpack
    races = [r.strip() for r in a.races.split(',') if r.strip()] if a.races else ('human_male', 'human_female')
    engines = [e.strip() for e in a.engines.split(',') if e.strip()] if a.engines else ()
    res = modpack.package_playable_mod(
        a.input, out_dir=a.out, mod_name=a.mod_name, kind=a.kind, weapon_kind=a.weapon_kind,
        is_heavy=a.heavy, is_dodge=a.dodge, races=races, kenshi_dir=a.kenshi_dir,
        engine_presets=engines, make_zip=a.zip,
    )
    print('packaged %s (%s, %d files, %.1f KB) -> %s' % (
        res['mod_name'], res['mode'], len(res['files']), res['total_bytes'] / 1024.0, res['mod_dir']))


def cmd_engine_export(a):
    from . import engine_export
    rep = engine_export.export_engine_glb(a.model, out_path=a.out, preset=a.preset)
    print('wrote %s (preset=%s, %.1f KB, renamed %d bones, clips=%s)' % (
        a.out, rep['preset'], rep['bytes'] / 1024.0, rep['renamed_count'], ', '.join(rep['clips']) or 'none'))


def cmd_serve(a):
    from . import web_studio
    scenes = []
    for s in (a.scene or ()):
        if '=' in s:
            lbl, rest = s.split('=', 1)
        else:
            lbl, rest = os.path.splitext(os.path.basename(s))[0], s
        if '|' in rest:
            pa, pb = rest.split('|', 1)
            scenes.append((lbl.strip(), pa.strip(), pb.strip()))
        else:
            scenes.append((lbl.strip(), rest.strip(), None))
    web_studio.serve_studio(port=a.port, glb_path=a.glb, compare_glb_path=a.compare, scenes=scenes or None, host=a.host)


def cmd_likeness(a):
    import json
    from . import likeness as lk
    try:
        table = lk.load_prior(a.table)
        res = lk.score_file(a.file, table, clip=a.clip, armed=not a.unarmed, top=a.top)
    except lk.LikenessError as e:
        sys.exit('likeness: %s' % e)
    reps = {n: lk.report(r, table) for n, r in res.items()}
    for n, r in reps.items(): print(lk.text(n, r))
    if a.json:
        with open(a.json, 'w', encoding='utf-8') as f: json.dump(reps, f, indent=1)
    if not a.report_only and any(r['verdict'] == 'fail' for r in reps.values()): sys.exit(1)


def cmd_hair(a):
    from . import hair
    rgb = tuple(int(c) for c in a.color.split(',')) if a.color else None
    _, meta = hair.generate_hair(
        a.out, preset=a.preset, race=a.race, recipe_path=a.recipe,
        color_rgb=rgb, kenshi_dir=a.kenshi_dir, seed=a.seed, preview_png=a.preview,
    )
    print(
        'wrote %s (%s on %s: %d strands, %d verts, %d tris, %d LEAF chains)'
        % (meta['out'], meta['preset'], meta['race'], meta['strands'],
           meta['verts'], meta['tris'], meta['leaf_physics_chains'])
    )


def main(argv=None):
    ap = argparse.ArgumentParser(prog='motionlab', description="PZA's Kenshi Motion Lab: rig and animate models from code")
    sub = ap.add_subparsers(dest='cmd', required=True)

    r = sub.add_parser('rig', help='auto-rig a model, bake clips, write a rigged .glb + report (+ GIFs)')
    r.add_argument('model'); r.add_argument('-o', '--out', required=True)
    r.add_argument('--skeleton', help='.skeleton for a .mesh (default: the one it links, if next to it)')
    r.add_argument('--name')
    r.add_argument('--plan', default='insect', choices=['insect', 'arachnid', 'quadruped', 'biped', 'crab', 'serpent', 'bird', 'auto'])
    r.add_argument('--landmarks', help='edited <name>.landmarks.json from an earlier run')
    r.add_argument('--leg-bones', type=int, default=4); r.add_argument('--wing-bones', type=int, default=2)
    r.add_argument('--antenna-bones', type=int, default=2); r.add_argument('--abdomen-bones', type=int, default=3)
    r.add_argument('--arm-bones', type=int, default=2)
    r.add_argument('--ground-wings', default='hidden', choices=['hidden', 'folded'])
    r.add_argument('--clips', help='comma list (default all fitting clips)')
    r.add_argument('--fps', type=int, default=30); r.add_argument('--gifs', action='store_true')
    r.add_argument('--own-rig', dest='own_rig', default='auto', choices=['auto', 'yes', 'no'],
                   help='keep the model own skeleton when it is one we know (Kenshi Bip01, Motion Lab names); default auto')
    r.add_argument('--budget', choices=['creature', 'large', 'gear', 'weapon'],
                   help='decimate before auto-rigging to a Kenshi polygon budget (docs/polygon-budgets.md)')
    r.add_argument('--target-tris', type=int, dest='target_tris', help='explicit triangle cap before auto-rigging')
    r.add_argument('--reference', dest='references', action='append', metavar='CLIP.glb',
                   help='a skeleton-only reference clip: retargeted onto a person rig as clip ref_<file name>')

    ex = sub.add_parser('export', help='export a rigged .glb directly to Kenshi .mesh + .skeleton + .dds')
    ex.add_argument('model'); ex.add_argument('-o', '--out', required=True)
    ex.add_argument('--name'); ex.add_argument('--clips'); ex.add_argument('--prefix', default='')
    ex.add_argument('--fps', type=float, default=30.0)
    ex.add_argument('--travel', choices=('keep', 'remove'), default='keep')
    ex.add_argument('--max-texture', type=int, default=2048, dest='max_texture')

    dc = sub.add_parser('decimate', help='reduce a .glb mesh to a Kenshi polygon budget')
    dc.add_argument('model'); dc.add_argument('-o', '--out', required=True)
    dc.add_argument('--skeleton')
    dc.add_argument('--budget', choices=['creature', 'large', 'gear', 'weapon'])
    dc.add_argument('--target-tris', type=int, dest='target_tris')

    sq = sub.add_parser('sequence', help='chain clips into one continuous clip with inertialized joins')
    sq.add_argument('model'); sq.add_argument('-o', '--out', required=True)
    sq.add_argument('--skeleton')
    sq.add_argument('--steps', required=True, help='comma list of clip[:duration_s[:blend_s]], e.g. walk:2,run:1.5:0.3,jump_run::0.1')
    sq.add_argument('--name', default='sequence'); sq.add_argument('--fps', type=int, default=30)
    sq.add_argument('--ground-wings', default='hidden', choices=['hidden', 'folded'])
    sq.add_argument('--in-place', action='store_true', dest='in_place')
    sq.add_argument('--gif', help='optional preview GIF path')

    v = sub.add_parser('view', help='render a clip of a rigged .glb to a GIF')
    v.add_argument('model'); v.add_argument('-o', '--out', required=True); v.add_argument('--clip')
    v.add_argument('--fps', type=int, default=30); v.add_argument('--bones', action='store_true')
    v.add_argument('--yaw', type=float, default=38.0, help='camera angle around the model (90 = side)'); v.add_argument('--pitch', type=float, default=14.0)

    i = sub.add_parser('info', help='what a model holds (bones, weights, clips)')
    i.add_argument('model'); i.add_argument('--skeleton')

    st = sub.add_parser('studio', help='a local page: our walk / run next to a reference, curves and a scorecard')
    st.add_argument('model'); st.add_argument('-o', '--out', required=True); st.add_argument('--skeleton')
    st.add_argument('--against', help="a Kenshi .skeleton with this body's walk / run clips")
    st.add_argument('--clips', default='walk,run'); st.add_argument('--no-gifs', action='store_true')
    st.add_argument('--spec', action='append', metavar='MOVE.json', help='a combat sheet: synthesized and graded as a one-shot')
    st.add_argument('--audit', metavar='REF', help='a reference clip: read it into a sheet, synthesize, and check the result is independent')

    an = sub.add_parser('analyze', help='turn a reference clip into a sparse animation sheet (.move.json)')
    an.add_argument('ref'); an.add_argument('-o', '--out', required=True)
    an.add_argument('--clip', help='clip name (a .skeleton holds many; default the first)')
    an.add_argument('--fps', type=float, default=60.0)
    an.add_argument('--mirror', action='store_true', help='write the sheet mirrored left <-> right (a left-handed fighter -> right-handed)')

    sy = sub.add_parser('synthesize', help='make a combat move on a body from a .move.json (4-pass clean-room synthesis)')
    sy.add_argument('model'); sy.add_argument('--spec', required=True); sy.add_argument('-o', '--out', required=True)
    sy.add_argument('--skeleton'); sy.add_argument('--name'); sy.add_argument('--fps', type=int, default=30)
    sy.add_argument('--smooth-iters', type=int, default=4, dest='smooth_iters')
    sy.add_argument('--telemetry', help='telemetry JSON path (default <out>.telemetry.json)')
    sy.add_argument('--gif', help='optional preview GIF path')
    sy.add_argument('--mirror', action='store_true', help='mirror the sheet left <-> right first (Kenshi draws weapons in the right hand)')
    sy.add_argument('--amor', metavar='START:END', help='apply AMOR airborne trajectory optimization over START:END seconds (or "auto")')
    sy.add_argument('--skinned-clearance', action='store_true', dest='skinned_clearance',
                    help='apply geometry-aware skinned torso/head clearance IK (fixes bulky Shek / slider arm clipping)')
    sy.add_argument('--clearance-m', type=float, default=0.035, dest='clearance_m',
                    help='surface clearance margin in metres for --skinned-clearance (default 0.035)')
    sy.add_argument('--footskate', action='store_true',
                    help='apply Kovar et al. (2002) 5-phase analytical footskate cleanup')
    sy.add_argument('--balance', action='store_true',
                    help='apply Cascadeur-style grounded ZMP balance & weight-shift solver')
    sy.add_argument('--no-anatomy-repair', action='store_true', dest='no_anatomy_repair',
                    help='disable automatic Layer 2 recursive anatomy critic & wrist/elbow repair')

    rf = sub.add_parser('refine', help='apply AMOR airborne, Skinned Retargeting clearance, Kovar footskate, and/or Anatomy Repair to a rigged .glb clip')
    rf.add_argument('model'); rf.add_argument('-o', '--out', required=True)
    rf.add_argument('--clip'); rf.add_argument('--fps', type=int, default=30)
    rf.add_argument('--amor', metavar='START:END', help='airborne window START:END seconds (or "auto")')
    rf.add_argument('--skinned-clearance', action='store_true', dest='skinned_clearance')
    rf.add_argument('--clearance-m', type=float, default=0.035, dest='clearance_m')
    rf.add_argument('--footskate', action='store_true',
                    help='apply Kovar et al. (2002) 5-phase analytical footskate cleanup')
    rf.add_argument('--balance', action='store_true',
                    help='apply Cascadeur-style grounded ZMP balance & weight-shift solver')
    rf.add_argument('--anatomy-repair', action='store_true', dest='anatomy_repair',
                    help='run Layer 2 recursive anatomy critic & wrist/elbow repair')
    rf.add_argument('--hinges', action='store_true',
                    help='put knees and elbows back on their one axis (runs last; hands, feet and weapon stay where they are)')
    rf.add_argument('--report', help='report JSON path'); rf.add_argument('--gif')

    rt = sub.add_parser('retarget', help='ReActor physics-aware bilevel retargeting from a reference .glb to a target race/creature')
    rt.add_argument('ref'); rt.add_argument('target'); rt.add_argument('-o', '--out', required=True)
    rt.add_argument('--skeleton'); rt.add_argument('--mode', choices=('biped', 'quadruped'), default='biped')
    rt.add_argument('--fps', type=int, default=30); rt.add_argument('--iters', type=int, default=40)

    ia = sub.add_parser('interact', help='MOCHI object/weapon/prop wrist contact lock from sparse keyframes')
    ia.add_argument('model'); ia.add_argument('--object-keys', required=True, dest='object_keys')
    ia.add_argument('-o', '--out', required=True); ia.add_argument('--clip')
    ia.add_argument('--fps', type=int, default=30); ia.add_argument('--hands', default='r,l')
    ia.add_argument('--thresh-m', type=float, default=0.08, dest='thresh_m')
    ia.add_argument('--report'); ia.add_argument('--gif')

    au = sub.add_parser('auto', help='one-command automated pipeline (.mp4/.hkx/.glb/.move.json -> cleaned Kenshi .skeleton + GIF + sheet)')
    au.add_argument('input', help='input .mp4/.mov, .hkx, .glb, or .move.json')
    au.add_argument('-o', '--out', required=True, help='output folder')
    au.add_argument('--name', help='clip name (default: input stem)')
    au.add_argument('--race', default='human_male',
                    choices=('human_male', 'human_female', 'shek_male', 'shek_female', 'hive_worker', 'skeleton'))
    au.add_argument('--mesh', help='explicit target .mesh or .glb (overrides --race)')
    au.add_argument('--skeleton', help='explicit target .skeleton (overrides --race)')
    au.add_argument('--kenshi-dir', dest='kenshi_dir', help='Kenshi install root (default: $KENSHI_DIR or Steam path)')
    au.add_argument('--fps', type=int, default=30)
    au.add_argument('--amor', metavar='START:END', help='optional AMOR airborne window START:END seconds (or "auto")')
    au.add_argument('--clearance-m', type=float, default=0.035, dest='clearance_m')
    au.add_argument('--moving-cam', action='store_true', dest='moving_cam')
    au.add_argument('--capture', choices=['gvhmr', 'gemx'], default=None,
                    help='video capture tool for .mp4/.mov input (default: $MOTIONLAB_CAPTURE or gvhmr)')
    au.add_argument('--strict-conf', action='store_true', dest='strict_conf')
    au.add_argument('--mirror', action='store_true')
    au.add_argument('--no-gif', action='store_true', dest='no_gif')
    au.add_argument('--no-footskate', action='store_true', dest='no_footskate')
    au.add_argument('--no-masked-spans', action='store_true', dest='no_masked_spans')
    au.add_argument('--weapon', help='attach weapon mesh to Bip01 Prop2 for GIF/sheet preview only (preset: katana, nodachi, falling_sun, plank, sabre, polearm, hacker, club, or explicit .mesh/.glb path)')
    au.add_argument('--blend-idle', type=float, default=0.0, dest='blend_idle',
                    help='smoothly blend first/last N seconds from/to vanilla idle pose (e.g. 0.30)')
    au.add_argument('--idle-pose', default='idle_stand_relax', dest='idle_pose',
                    help='vanilla .skeleton animation name for --blend-idle (default: idle_stand_relax)')
    au.add_argument('--loop', action='store_true',
                    help='close start-to-end rotational/vertical seam for seamless cyclic looping')
    au.add_argument('--grip', choices=('relaxed', 'fist', 'cig', '1h', '2h'),
                    help='apply wrist alignment preset (+ 2-bone off-hand hilt IK lock for 2h)')
    au.add_argument('--two-hands', choices=('source', 'always'), default='source', dest='two_hands',
                    help='with --grip 2h: "source" (default) keeps the left hand on the handle only where the move has it near; "always" makes a one-handed move two-handed by turning chest, shoulder and weapon a little')
    au.add_argument('--handle', choices=('sword', 'pole', 'source'),
                    help='for --two-hands always: left hand behind the right one (sword, default), half a metre ahead (pole), or measured from source')
    au.add_argument('--own-weapon', choices=('yes', 'free'), dest='own_weapon',
                    help='follow the source clip own weapon bone orientation ("free" for blunt weapons with no cutting edge)')
    au.add_argument('--pace', choices=('katana', 'sabre', 'hacker', 'blunt', 'heavy', 'polearm'),
                    help='retime attack onto Kenshi game clock with weapon weight & hit-stop feel')
    au.add_argument('--lead-edge', dest='lead_edge',
                    help='roll handle so cutting edge leads ("yes", max degrees e.g. "75", or "DEG:SINCE_S" e.g. "90:0.35"); "no" keeps it off on a two-handed sheet too')
    au.add_argument('--balance', action='store_true',
                    help='apply Cascadeur-style grounded ZMP balance & weight-shift refinement')
    au.add_argument('--hip-footwork', action='store_true', dest='hip_footwork', default=None,
                    help='add Active Ragdoll / PZAMeitouMotion hip-pivot lag, centripetal lean, pelvic roll, landing dip & ZMP footwork (default: on for a .move.json sheet, off for any other input)')
    au.add_argument('--no-hip-footwork', action='store_true', dest='no_hip_footwork',
                    help='leave the hip-pivot & footwork pass out, also for a .move.json sheet')
    au.add_argument('--director', choices=('off', 'clearance', 'thrust', 'slash'), default='off',
                    help='post-capture Strike Director & blade self-stab clearance guard: clearance (blade-vs-body/cloth guard only), thrust (outboard chamber + snap + stab wrist alignment + clearance), slash (outboard chamber + snap + clearance)')
    au.add_argument('--director-window', metavar='CHAMBER_S:THRUST_S', dest='director_window',
                    help='optional chamber and peak-strike times in seconds (e.g. "2.2:2.9"); auto-detected if omitted')
    au.add_argument('--blade-len', type=float, dest='blade_len',
                    help='override weapon blade length in metres for self-clearance sampling (auto-inferred from --weapon)')
    au.add_argument('--skill', type=int,
                    help='Kenshi skill-tier form & timing scaler 0..100 (e.g. 10=novice slower+wobble, 50=veteran baseline, 90=master crisp+fast)')
    au.add_argument('--turntable', action='store_true',
                    help='render a 6-angle peak-frame turntable sheet (<name>_turntable_6view.png) for 360-degree clipping/form QC')
    au.add_argument('--check-armor', dest='check_armor',
                    help='optional worn Kenshi armor .mesh/.glb to measure exact winding-number blade penetration depth (cm)')
    au.add_argument('--trim', metavar='START:END',
                    help='slice clip to START:END seconds before refinement')
    au.add_argument('--races',
                    help='batch-bake across multiple Kenshi races ("all" or comma list e.g. "human_male,shek_male,skeleton")')
    au.add_argument('--cloud', action='store_true',
                    help='fast serverless cloud mode: skips full-frame CPU GIF and emits fast 6-frame contact_sheet.png + WebGL .glb')
    au.add_argument('--lock-stance-legs', action='store_true', dest='lock_stance_legs',
                    help='stabilize lower-body leg joints to a planted standing stance (for upper-body idles)')

    au.add_argument('--no-hinges', action='store_true', dest='no_hinges',
                    help='leave knees and elbows as the solve left them (default: put them back on their one axis)')
    au.add_argument('--likeness', choices=('report', 'strict', 'off'), default='report',
                    help='score the written .skeleton against Kenshi\'s own clips: report (default), strict (stop when a knee or elbow leaves its hinge), off')

    lk = sub.add_parser('likeness', help='does a clip move like Kenshi: marks every frame and joint outside the ranges of Kenshi\'s own clips')
    lk.add_argument('file', help='a .skeleton file that holds its bones (what `auto` writes)')
    lk.add_argument('--clip', help='one clip by name (default: every clip in the file)')
    lk.add_argument('--unarmed', action='store_true', help='leave the weapon channels out (an empty hand still carries Prop2)')
    lk.add_argument('--top', type=int, default=8, help='how many channels to list')
    lk.add_argument('--json', help='also write the result here')
    lk.add_argument('--table', help='another likeness table (default: motionlab/data/kenshi_likeness_prior.json)')
    lk.add_argument('--report-only', action='store_true', dest='report_only', help='exit 0 even when a clip fails')

    rf2 = sub.add_parser('refit', help='LoBoFit garment refitting via Local Bone Mapping Blending across Kenshi races')
    rf2.add_argument('garment', help='source garment .mesh or .glb')
    rf2.add_argument('-o', '--out', required=True, help='output refitted .glb')
    rf2.add_argument('--src-race', default='human_male', dest='src_race',
                     choices=('human_male', 'human_female', 'shek_male', 'shek_female', 'hive_worker', 'skeleton'))
    rf2.add_argument('--tgt-race', default='shek_male', dest='tgt_race',
                     choices=('human_male', 'human_female', 'shek_male', 'shek_female', 'hive_worker', 'skeleton'))
    rf2.add_argument('--src-mesh', dest='src_mesh'); rf2.add_argument('--src-skel', dest='src_skel')
    rf2.add_argument('--tgt-mesh', dest='tgt_mesh'); rf2.add_argument('--tgt-skel', dest='tgt_skel')
    rf2.add_argument('--under-layer', action='append', dest='under_layer',
                     help='optional inner garment .mesh/.glb for multi-layer collision resolution (repeatable)')
    rf2.add_argument('--kenshi-dir', dest='kenshi_dir')
    rf2.add_argument('--eps-m', type=float, default=0.008, dest='eps_m')
    rf2.add_argument('--iters', type=int, default=10)
    rf2.add_argument('--preview', help='optional side-by-side comparison PNG path')

    hr = sub.add_parser('hair', help='8-region HairGPT-style Kenshi hair card generator (.glb + RGBA/normal atlas)')
    hr.add_argument('-o', '--out', required=True, help='output rigged hair .glb')
    hr.add_argument('--preset', default='ronin_ponytail',
                    choices=('ronin_ponytail', 'wavy_bob', 'wasteland_mohawk', 'long_waves', 'curly_crown', 'madara_mane'))
    hr.add_argument('--race', default='human_male',
                    choices=('human_male', 'human_female', 'shek_male', 'shek_female'))
    hr.add_argument('--recipe', help='optional JSON recipe overriding global or per-region parameters')
    hr.add_argument('--color', help='optional RGB hair tint, e.g. "42,34,30"')
    hr.add_argument('--seed', type=int, default=42)
    hr.add_argument('--kenshi-dir', dest='kenshi_dir')
    hr.add_argument('--preview', help='optional 3-angle close-up preview PNG path')

    ch = sub.add_parser('choreograph', help='closed-loop agentic fight choreographer: synthesize .move.json + beat-by-beat physical diagnostics')
    ch.add_argument('spec', help='input .move.json combat/flight sheet')
    ch.add_argument('-o', '--out', required=True, help='output folder')
    ch.add_argument('--race', default='human_male', choices=tuple(sorted(('human_male', 'human_female', 'shek_male', 'shek_female', 'hive_worker', 'skeleton'))))
    ch.add_argument('--weapon', default='katana')
    ch.add_argument('--fps', type=int, default=30)
    ch.add_argument('--balance', action='store_true', default=True)
    ch.add_argument('--gif', action='store_true')
    ch.add_argument('--kenshi-dir', dest='kenshi_dir')

    pk = sub.add_parser('package', help='package a rigged .glb into a ready-to-enable Kenshi + Meitou mod folder (.mod + meitou.json + assets)')
    pk.add_argument('input', help='rigged .glb with combat clips, creature rig, or LEAF hair')
    pk.add_argument('-o', '--out', required=True, help='parent output folder')
    pk.add_argument('--mod-name', default='PZACustomMoves', dest='mod_name')
    pk.add_argument('--kind', default='auto', choices=('auto', 'combat', 'asset'))
    pk.add_argument('--weapon-kind', default='katana', dest='weapon_kind')
    pk.add_argument('--heavy', action='store_true')
    pk.add_argument('--dodge', action='store_true')
    pk.add_argument('--races', default='human_male,human_female')
    pk.add_argument('--engines', help='optional comma list of extra engine .glb presets: godot,unity_humanoid,ue5_mannequin')
    pk.add_argument('--zip', action='store_true', help='also write <ModName>.zip')
    pk.add_argument('--kenshi-dir', dest='kenshi_dir')

    ee = sub.add_parser('engine-export', help='export a rigged MotionLab .glb to Godot 4, Unity Humanoid, or UE5 Mannequin conventions')
    ee.add_argument('model', help='input rigged .glb')
    ee.add_argument('-o', '--out', required=True, help='output .glb path')
    ee.add_argument('--preset', default='godot', choices=('godot', 'unity_humanoid', 'ue5_mannequin', 'kenshi'))

    sv = sub.add_parser('serve', help='launch live interactive WebGL2 3D MotionLab Studio in your browser')
    sv.add_argument('--port', type=int, default=8765)
    sv.add_argument('--host', default='127.0.0.1')
    sv.add_argument('--glb', help='optional initial .glb to display')
    sv.add_argument('--compare', help='optional A/B Ghost reference .glb')
    sv.add_argument('--scene', action='append', metavar='LABEL=PATH[|COMPARE]',
                    help='repeatable scene preset for the in-browser switcher (e.g. "8-Leg Spider=spider.glb")')

    swp = sub.add_parser('sweep', help='run a multi-variant Strike Director / Skill Tier sweep and render a side-by-side comparison sheet')
    swp.add_argument('input', help='input .mp4/.mov, .hkx, .glb, or .move.json')
    swp.add_argument('-o', '--out', required=True, help='output folder')
    swp.add_argument('--variants', default='base,clearance,thrust,thrust:s10,thrust:s90',
                     help='comma-separated variants (e.g. "base,clearance,thrust,thrust:s10,thrust:s90")')
    swp.add_argument('--race', default='human_male', choices=('human_male', 'human_female', 'shek_male', 'shek_female', 'hive_worker', 'skeleton'))
    swp.add_argument('--weapon', default='sabre')
    swp.add_argument('--grip', choices=('relaxed', 'fist', 'cig', '1h', '2h'), default='1h')
    swp.add_argument('--trim', metavar='START:END')
    swp.add_argument('--director-window', metavar='CHAMBER_S:THRUST_S', dest='director_window')
    swp.add_argument('--capture', choices=('gvhmr', 'gemx'))
    swp.add_argument('--kenshi-dir', dest='kenshi_dir')

    def cmd_sweep(args):
        from . import sweep as sw_mod
        sw_mod.run_sweep(
            args.input, args.out, variants=args.variants, race=args.race,
            weapon=args.weapon, grip=args.grip, trim=args.trim,
            director_window=args.director_window, capture=args.capture, kenshi_dir=args.kenshi_dir,
        )

    a = ap.parse_args(argv)
    {'rig': cmd_rig, 'export': cmd_export, 'decimate': cmd_decimate, 'sequence': cmd_sequence,
     'view': cmd_view, 'info': cmd_info, 'studio': cmd_studio, 'analyze': cmd_analyze,
     'synthesize': cmd_synthesize, 'refine': cmd_refine, 'retarget': cmd_retarget,
     'interact': cmd_interact, 'auto': cmd_auto, 'likeness': cmd_likeness, 'refit': cmd_refit,
     'hair': cmd_hair, 'choreograph': cmd_choreograph, 'package': cmd_package,
     'engine-export': cmd_engine_export, 'serve': cmd_serve, 'sweep': cmd_sweep}[a.cmd](a)


if __name__ == '__main__':
    main()
