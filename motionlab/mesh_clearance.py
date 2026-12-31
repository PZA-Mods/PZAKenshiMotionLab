# PZA's Kenshi Motion Lab - Exact Winding-Number Mesh Depth & Upper-Arm Shoulder Twist Guard.
# Author: PZA. Licence: GPLv3 or later.
# Techniques inspired by k1ngofpentacles' Figure Bench for Meitou (https://github.com/k1ngofpentacles/meitou-figure-bench, GPLv3).
"""Two geometry-grounded quality gates for Kenshi combat & armor animations:

1. Upper-Arm Axial Twist Guard (`check_and_clamp_shoulder_twist`):
   Kenshi's 3-weight linear-blend skinning collapses ("candy-wrapper" shoulder cave-in)
   when `Bip01 L/R UpperArm` twists past ~75 deg around its own longitudinal bone axis
   relative to rest pose. Swing-twist decomposition separates pure axial roll from aim
   direction and smoothly clamps excessive twist without moving the elbow position.

2. Exact Signed Mesh-Depth Check (`signed_mesh_depth_cm`, `check_clip_mesh_clearance`):
   Uses Van Oosterom & Strackee (1983) solid-angle winding numbers (tolerant of small
   holes in game meshes) + Ericson closest-point-on-triangle distance to measure exact
   centimetre clearance or penetration of blade sample points against any skinned body
   or worn Kenshi armor `.mesh`/`.glb`.
"""
import numpy as np

from . import amor, mathx as mx, reference


def _swing_twist_along_axis(q_rel, axis):
    """Decompose unit quaternion `q_rel` (xyzw) into `(q_swing, q_twist, twist_rad)`
    about unit `axis` such that `q_rel == q_swing * q_twist`."""
    ax = mx.norm(np.asarray(axis, dtype=float))
    v = np.asarray(q_rel[:3], dtype=float)
    w = float(q_rel[3])
    proj = float(np.dot(v, ax)) * ax
    q_tw = np.array([proj[0], proj[1], proj[2], w], dtype=float)
    n = float(np.linalg.norm(q_tw))
    if n < 1e-8:
        q_tw = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
        twist_rad = 0.0
    else:
        q_tw /= n
        if q_tw[3] < 0.0:
            q_tw = -q_tw
        sin_half = float(np.dot(q_tw[:3], ax))
        twist_rad = 2.0 * float(np.arctan2(sin_half, float(q_tw[3])))
    q_sw = mx.norm(mx.q_mul(q_rel, mx.q_conj(q_tw)))
    return q_sw, q_tw, twist_rad


def check_and_clamp_shoulder_twist(clip, sk, max_twist_deg=75.0, clamp=True):
    """Measure (and optionally smoothly clamp) axial twist on `l_shoulder` and `r_shoulder`
    relative to rest pose to prevent Kenshi 3-weight LBS shoulder cave-in.

    Clamping only modifies axial twist around the shoulder->elbow bone vector, so the
    elbow world position stays unchanged.
    """
    ro = reference.roles(sk)
    max_rad = float(np.radians(max_twist_deg))
    T = len(clip.times)
    stats = {"max_twist_limit_deg": float(max_twist_deg), "clamped": bool(clamp), "sides": {}}

    for side, sh_role, el_role in (("l", "l_shoulder", "l_elbow"), ("r", "r_shoulder", "r_elbow")):
        bi_sh = ro.get(sh_role)
        bi_el = ro.get(el_role)
        if bi_sh is None or bi_el is None or bi_sh not in clip.tracks or "r" not in clip.tracks[bi_sh]:
            continue
        # Local longitudinal bone axis of UpperArm (direction to child Forearm in UpperArm local space)
        bone_vec = np.asarray(sk.rest_t[bi_el], dtype=float)
        if float(np.linalg.norm(bone_vec)) < 1e-5:
            bone_vec = np.array([1.0, 0.0, 0.0], dtype=float)
        bone_axis = mx.norm(bone_vec)

        q_rest = mx.norm(np.asarray(sk.rest_q[bi_sh], dtype=float))
        q_rest_inv = mx.q_conj(q_rest)
        qs = np.asarray(clip.tracks[bi_sh]["r"], dtype=float).copy()

        peak_before = 0.0
        peak_after = 0.0
        frames_clamped = 0

        for fi in range(T):
            q_cur = mx.norm(qs[fi])
            # Delta rotation in UpperArm's rest local frame: q_cur = q_rest * q_delta
            q_delta = mx.norm(mx.q_mul(q_rest_inv, q_cur))
            if q_delta[3] < 0.0:
                q_delta = -q_delta
            q_sw, q_tw, tw = _swing_twist_along_axis(q_delta, bone_axis)
            deg_b = abs(float(np.degrees(tw)))
            if deg_b > peak_before:
                peak_before = deg_b
            if clamp and abs(tw) > max_rad:
                tw_c = float(np.clip(tw, -max_rad, max_rad))
                q_tw_c = mx.q_axis_angle(bone_axis, tw_c)
                q_delta_new = mx.norm(mx.q_mul(q_sw, q_tw_c))
                qs[fi] = mx.norm(mx.q_mul(q_rest, q_delta_new))
                frames_clamped += 1
                deg_a = abs(float(np.degrees(tw_c)))
            else:
                deg_a = deg_b
            if deg_a > peak_after:
                peak_after = deg_a

        if clamp and frames_clamped > 0:
            clip.tracks[bi_sh]["r"] = amor.unroll_quaternions(qs)

        stats["sides"][side] = {
            "peak_before_deg": round(peak_before, 1),
            "peak_after_deg": round(peak_after, 1),
            "frames_clamped": frames_clamped,
            "cave_in_risk": bool(peak_after > max_twist_deg + 0.5),
        }

    stats["passed"] = all(not s["cave_in_risk"] for s in stats["sides"].values())
    return stats


def points_inside_mesh(points, tri_verts):
    """Boolean mask of points inside a triangle mesh via Van Oosterom & Strackee (1983)
    solid-angle winding number. Tolerates small open seams/holes in game meshes."""
    pts = np.asarray(points, dtype=float)
    tri = np.asarray(tri_verts, dtype=float)
    out = np.zeros(len(pts), dtype=bool)
    if len(pts) == 0 or len(tri) == 0:
        return out
    for start in range(0, len(pts), 128):
        p = pts[start:start + 128, None, :]
        a = tri[None, :, 0, :] - p
        b = tri[None, :, 1, :] - p
        c = tri[None, :, 2, :] - p
        la = np.linalg.norm(a, axis=2)
        lb = np.linalg.norm(b, axis=2)
        lc = np.linalg.norm(c, axis=2)
        num = (a * np.cross(b, c)).sum(axis=2)
        den = la * lb * lc + (a * b).sum(axis=2) * lc + (b * c).sum(axis=2) * la + (c * a).sum(axis=2) * lb
        winding = np.abs(2.0 * np.arctan2(num, den).sum(axis=1))
        out[start:start + 128] = winding > 2.0 * np.pi
    return out


def _closest_on_triangles(p, a, b, c):
    """Closest point on each triangle `(a, b, c)` to point `p` (Ericson, RTCD 5.1.5)."""
    ab, ac = b - a, c - a
    ap, bp, cp = p - a, p - b, p - c
    d1 = (ab * ap).sum(1)
    d2 = (ac * ap).sum(1)
    d3 = (ab * bp).sum(1)
    d4 = (ac * bp).sum(1)
    d5 = (ab * cp).sum(1)
    d6 = (ac * cp).sum(1)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    denom = va + vb + vc
    safe_d = np.where(np.abs(denom) < 1e-12, 1.0, denom)
    out = a + ab * (vb / safe_d)[:, None] + ac * (vc / safe_d)[:, None]

    # Edge and vertex Voronoi regions
    m_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    if m_ab.any():
        t = d1[m_ab] / np.where(np.abs(d1[m_ab] - d3[m_ab]) < 1e-12, 1.0, d1[m_ab] - d3[m_ab])
        out[m_ab] = a[m_ab] + ab[m_ab] * t[:, None]
    m_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    if m_ac.any():
        t = d2[m_ac] / np.where(np.abs(d2[m_ac] - d6[m_ac]) < 1e-12, 1.0, d2[m_ac] - d6[m_ac])
        out[m_ac] = a[m_ac] + ac[m_ac] * t[:, None]
    m_bc = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    if m_bc.any():
        num = d4[m_bc] - d3[m_bc]
        den = num + (d5[m_bc] - d6[m_bc])
        t = num / np.where(np.abs(den) < 1e-12, 1.0, den)
        out[m_bc] = b[m_bc] + (c[m_bc] - b[m_bc]) * t[:, None]
    out[(d1 <= 0) & (d2 <= 0)] = a[(d1 <= 0) & (d2 <= 0)]
    out[(d3 >= 0) & (d4 <= d3)] = b[(d3 >= 0) & (d4 <= d3)]
    out[(d6 >= 0) & (d5 <= d6)] = c[(d6 >= 0) & (d5 <= d6)]
    return out


def signed_mesh_depth_cm(points, verts, tris):
    """Signed depth (in cm) of each point relative to a triangle mesh:
    positive = inside mesh by X cm (penetration), negative = outside mesh by X cm (clear).
    """
    pts = np.asarray(points, dtype=float)
    tri = np.asarray(verts, dtype=float)[np.asarray(tris, dtype=int)]
    if len(pts) == 0 or len(tri) == 0:
        return np.zeros(len(pts), dtype=float)

    mids = tri.mean(axis=1)
    reach = np.linalg.norm(tri - mids[:, None, :], axis=2).max(axis=1)
    dists = np.zeros(len(pts), dtype=float)
    for i, p in enumerate(pts):
        d = np.linalg.norm(mids - p, axis=1)
        upper = float((d + reach).min())
        cand = np.nonzero(d - reach <= upper + 1e-6)[0]
        q = _closest_on_triangles(np.broadcast_to(p, (len(cand), 3)), tri[cand, 0], tri[cand, 1], tri[cand, 2])
        dists[i] = float(np.linalg.norm(q - p, axis=1).min())

    ins = points_inside_mesh(pts, tri)
    return dists * np.where(ins, 100.0, -100.0)


def check_clip_mesh_clearance(clip, sk, armor_model, blade_len=1.05, sample_step=3, max_tris=2500):
    """Check blade sample points (`Bip01 Prop2` +Y) against a skinned body or armor model
    across sampled frames of `clip`.

    Returns exact max penetration depth in cm (`> 0` means blade entered the mesh;
    `<= 0` means clear on every checked frame).
    """
    prop = None
    for cand in ("Bip01 Prop2", "Prop2", "weapon_r"):
        if cand in sk.names:
            prop = sk.names.index(cand)
            break
    if prop is None:
        return {"checked": False, "reason": "skeleton has no Bip01 Prop2"}

    T = len(clip.times)
    n = len(sk)
    Q = [np.asarray(clip.tracks[b]["r"], dtype=float) if (b in clip.tracks and "r" in clip.tracks[b]) else np.tile(sk.rest_q[b], (T, 1)) for b in range(n)]
    Tr = [np.asarray(clip.tracks[b]["t"], dtype=float) if (b in clip.tracks and "t" in clip.tracks[b]) else np.tile(sk.rest_t[b], (T, 1)) for b in range(n)]
    Sc = [np.asarray(clip.tracks[b]["s"], dtype=float) if (b in clip.tracks and "s" in clip.tracks[b]) else np.tile(sk.rest_s[b], (T, 1)) for b in range(n)]

    tris = np.asarray(armor_model.tris, dtype=int)
    if len(tris) > max_tris:
        # Uniform stride subsample if armor mesh is very dense to keep check fast (<1s)
        stride = max(1, len(tris) // max_tris)
        tris_sub = tris[::stride]
    else:
        tris_sub = tris

    s_vals = np.linspace(0.12, max(float(blade_len), 0.30), 8)
    worst_depth_cm = -999.0
    worst_frame = -1
    penetrating_frames = 0

    for fi in range(0, T, max(1, int(sample_step))):
        W = sk.world([mx.trs(Tr[b][fi], Q[b][fi], Sc[b][fi]) for b in range(n)])
        # Skin armor/body model if it carries matching weights, else use rest verts
        if armor_model.joints is not None and armor_model.weights is not None and len(W) >= int(armor_model.joints.max()) + 1:
            P, _ = armor_model.skin(W)
        else:
            P = np.asarray(armor_model.verts, dtype=float)

        hilt = W[prop][:3, 3]
        bdir = mx.norm(W[prop][:3, 1])
        pts = np.array([hilt + s * bdir for s in s_vals], dtype=float)
        depths = signed_mesh_depth_cm(pts, P, tris_sub)
        f_max = float(depths.max())
        if f_max > worst_depth_cm:
            worst_depth_cm = f_max
            worst_frame = fi
        if f_max > 0.5:
            penetrating_frames += 1

    return {
        "checked": True,
        "mesh_name": getattr(armor_model, "name", "mesh"),
        "frames_checked": len(range(0, T, max(1, int(sample_step)))),
        "penetrating_frames": penetrating_frames,
        "max_penetration_cm": round(float(worst_depth_cm), 2),
        "worst_frame": worst_frame,
        "passed": bool(worst_depth_cm <= 0.5),
    }
