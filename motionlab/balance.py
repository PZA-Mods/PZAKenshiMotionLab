# PZA's Kenshi Motion Lab - Cascadeur-style Grounded AutoPhysics: ZMP, Capture Point & Weight-Shift Balance.
# Pure numpy; commercial-clean (zero external weights or datasets).
# Author: PZA. Licence: GPLv3 or later.
"""Dynamic grounded balance analysis and root weight-shift refinement.

Models whole-body Center of Mass (CoM) c(t) using Winter (2009) anthropometric mass
fractions (plus optional held weapon mass on Bip01 Prop2), computes the Zero-Moment Point
(ZMP) and Capture Point against the time-varying foot/hand support polygon, and shifts
pelvis horizontal weight over active stance contacts when quasi-static leans drift
off-balance—while keeping planted feet locked via analytical 2-bone leg IK.
"""
import numpy as np
from . import amor, footskate, grip, mathx as mx, reference

GRAVITY = 9.81
BODY_MASS_KG = 75.0
SOLE_MARGIN_M = 0.095  # anatomical foot sole half-width / heel-ball support margin

WEAPON_MASS_KG = {
    "katana": 1.4,
    "sabre": 1.8,
    "hacker": 3.2,
    "blunt": 3.8,
    "polearm": 3.5,
    "nodachi": 2.6,
    "plank": 14.0,
    "falling_sun": 12.0,
    "heavy": 12.0,
    "club": 3.5,
    # the presets auto.WEAPON_PRESETS names beyond the classes above, by the class of their mesh
    "naginata": 3.5,
    "cleaver": 3.2,
    "chopper": 3.2,
    "greataxe": 3.2,
}
NO_WEAPON = ("unarmed", "none", "fists", "fist", "bare")      # names that mean empty hands: no mass at all


def resolve_weapon_mass(weapon=None, weapon_kg=None):
    """Return held weapon mass (kg) from an explicit float or weapon preset name."""
    if weapon_kg is not None:
        return max(0.0, float(weapon_kg))
    if not weapon:
        return 0.0
    key = str(weapon).strip().lower()
    if key in NO_WEAPON:
        return 0.0
    for preset, m in WEAPON_MASS_KG.items():
        if preset in key:
            return m
    return 2.0


def _smooth_1d(arr, sigma_frames, wrap=False):
    """Gaussian blur. wrap: the samples are one cycle of a loop (last sample = first), blurred round the seam."""
    if len(arr) < 3 or sigma_frames <= 0.0:
        return arr.copy()
    r = max(1, int(np.ceil(2.5 * sigma_frames)))
    offs = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (offs / float(sigma_frames)) ** 2)
    k /= k.sum()
    if wrap:
        out = np.convolve(np.pad(np.asarray(arr, dtype=np.float64)[:-1], (r, r), mode="wrap"), k, mode="valid")
        return np.append(out, out[0])
    return np.convolve(np.pad(arr, (r, r), mode="edge"), k, mode="valid")


def _smooth_nd(arr, sigma_frames, wrap=False):
    out = np.asarray(arr, dtype=np.float64).copy()
    for c in range(out.shape[1]):
        out[:, c] = _smooth_1d(out[:, c], sigma_frames, wrap)
    return out


IK_JUMP_MAX_DEG = 65.0      # a leg solve that turns a thigh or shin further than this from where it was is a flip: refused


def _torso_upright(W, roles_map, W_rest=None):
    """1 while the torso stands as this body stands, 0 once it lies or is upside down (a roll, a fall, a get-up).

    An upright body (a biped): the chest is above the hips. A body whose torso lies level at rest (a four-legged
    animal, W_rest given): how far its hips have tipped from their rest attitude; turning on the spot does not count."""
    top = next((roles_map[r] for r in ("chest", "neck", "head", "spine") if r in roles_map), None)
    hip = roles_map.get("hips")
    if top is None or hip is None:
        return 1.0

    def rise(M):
        v = M[top][:3, 3] - M[hip][:3, 3]
        n = float(np.linalg.norm(v))
        return float(v[1]) / n if n > 1e-6 else 1.0

    if W_rest is not None and rise(W_rest) < 0.70:
        c = float((W[hip][:3, :3] @ W_rest[hip][:3, :3].T)[1, 1])
    else:
        c = rise(W)
    x = float(np.clip((c - 0.50) / 0.30, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


def _convex_hull_2d(poly_pts):
    """Return the ordered 2D CCW convex hull (H, 2) of `poly_pts` (K, 2) so 3D Studio support
    gizmos draw a clean perimeter without self-intersecting bowtie lines.
    """
    if len(poly_pts) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    pts = sorted({(round(float(p[0]), 6), round(float(p[1]), 6)) for p in poly_pts})
    if len(pts) <= 2:
        return np.array(pts, dtype=np.float64)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1], dtype=np.float64)


def _closest_point_on_polygon_2d(pt, poly_pts):
    """Closest point to `pt` (2,) inside the convex hull / segment / point set `poly_pts` (K, 2)."""
    hull = _convex_hull_2d(poly_pts)
    H = len(hull)
    if H == 0:
        return pt.copy(), 0.0
    if H == 1:
        d = float(np.linalg.norm(pt - hull[0]))
        return hull[0].copy(), d
    if H == 2:
        a, b = hull[0], hull[1]
        ab = b - a
        L2 = float(np.dot(ab, ab))
        u = float(np.clip(np.dot(pt - a, ab) / max(L2, 1e-12), 0.0, 1.0))
        q = a + u * ab
        return q, float(np.linalg.norm(pt - q))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    # Check if inside CCW convex hull
    inside = True
    best_q = hull[0]
    best_d = float("inf")
    px, py = float(pt[0]), float(pt[1])
    for i in range(H):
        a = hull[i]
        b = hull[(i + 1) % H]
        if cross(a, b, (px, py)) < -1e-9:
            inside = False
        ab = b - a
        L2 = float(np.dot(ab, ab))
        u = float(np.clip(((px - a[0]) * ab[0] + (py - a[1]) * ab[1]) / max(L2, 1e-12), 0.0, 1.0))
        q = a + u * ab
        d = float(np.linalg.norm(pt - q))
        if d < best_d:
            best_d = d
            best_q = q
    if inside:
        return pt.copy(), 0.0
    return best_q, best_d


def compute_com_and_zmp(clip, sk, weapon_kg=0.0):
    """Compute world-space CoM c(t) (T, 3), ZMP (T, 2), Capture Point (T, 2), and support telemetry.
    Supports both Bip01/humanoid rigs and arbitrary procedural creatures (8-leg arachnids, crabs, serpents, birds).
    """
    ts = np.asarray(clip.times, dtype=np.float64)
    T = len(ts)
    if T < 3 or len(sk.names) == 0:
        return None
    roles_map = reference.roles(sk)
    dt = max(float(np.median(np.diff(ts))), 1e-4)

    W_all = [footskate._fk_all(clip, sk, fi) for fi in range(T)]
    world_roles = {r: np.array([W_all[fi][bi][:3, 3] for fi in range(T)]) for r, bi in roles_map.items()}

    segs = [(p, d, m) for (p, d, m, _) in amor.ANTHRO_SEGMENTS if p in world_roles and d in world_roles]
    if segs:
        m_sum = sum(m for _, _, m in segs)
        com = np.zeros((T, 3), dtype=np.float64)
        for p, d, m in segs:
            com += (m / max(m_sum, 1e-9)) * 0.5 * (world_roles[p] + world_roles[d])
    else:
        # Procedural creature CoM: torso/head/abdomen carry 75% mass, limb chains carry 25%
        weights_b = []
        pts_b = []
        for bi, bnm in enumerate(sk.names):
            if bnm == "root":
                continue
            w_b = 3.0 if bnm in ("body", "head") or bnm.startswith("abdomen_") else 0.5
            weights_b.append(w_b)
            pts_b.append(np.array([W_all[fi][bi][:3, 3] for fi in range(T)]))
        if pts_b:
            w_tot = sum(weights_b)
            com = sum((w_b / w_tot) * p_arr for w_b, p_arr in zip(weights_b, pts_b))
        else:
            com = np.array([W_all[fi][0][:3, 3] for fi in range(T)])

    # Include held weapon CoM (~0.45 m up Bip01 Prop2 local +Y blade axis) when armed
    w_mass = max(0.0, float(weapon_kg))
    if w_mass > 0.0 and grip.PROP in sk.names:
        pi = sk.names.index(grip.PROP)
        w_com = np.array([W_all[fi][pi][:3, 3] + W_all[fi][pi][:3, 1] * 0.45 for fi in range(T)])
        tot = BODY_MASS_KG + w_mass
        com = (BODY_MASS_KG * com + w_mass * w_com) / tot

    # Smooth CoM slightly before 2nd derivative to filter 30fps quantization noise
    sigma_d = max(0.8, 0.04 / dt)
    com_s = _smooth_nd(com, sigma_d)
    vel = np.gradient(com_s, ts, axis=0)
    acc = np.gradient(vel, ts, axis=0)

    # Identify ground contacts per frame (humanoid feet/toes OR procedural creature leg tips / serpent belly)
    contact_roles = [r for r in ("l_foot", "l_toe", "r_foot", "r_toe") if r in world_roles]
    extra_roles = [r for r in ("l_knee", "r_knee", "l_hand", "r_hand") if r in world_roles]
    if not contact_roles:
        # Procedural creature: leaf leg bones (leg_L1_04, etc.), or spine/abdomen belly segments for limbless serpents
        has_child = set(p for p in sk.parents if p >= 0)
        leg_leaves = [i for i, nm in enumerate(sk.names) if nm.startswith("leg_") and i not in has_child]
        if not leg_leaves:
            leg_leaves = [i for i, nm in enumerate(sk.names) if nm in ("body", "head") or nm.startswith("abdomen_")]
        for i in leg_leaves:
            key = f"tip_{sk.names[i]}"
            # Use bone tail position when available, else bone joint head + local +Y * 0.12
            child_vec = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            tip_len = 0.0
            if getattr(sk, "tails", None) and sk.names[i] in sk.tails:
                W_rest = sk.world_rest()
                tip_len = float(np.linalg.norm(np.asarray(sk.tails[sk.names[i]], float) - W_rest[i][:3, 3]))
            world_roles[key] = np.array([W_all[fi][i][:3, 3] + W_all[fi][i][:3, :3] @ (child_vec * tip_len) for fi in range(T)])
            contact_roles.append(key)
    if not contact_roles:
        return None

    all_foot_y = np.concatenate([world_roles[r][:, 1] for r in contact_roles])
    floor_y = float(np.percentile(all_foot_y, 5))

    g_eff = np.maximum(GRAVITY + acc[:, 1], 1.5)
    h_com = np.maximum(com_s[:, 1] - floor_y, 0.05)
    zmp = com_s[:, [0, 2]] - (h_com / g_eff)[:, None] * acc[:, [0, 2]]
    cap = com_s[:, [0, 2]] + np.sqrt(h_com / GRAVITY)[:, None] * vel[:, [0, 2]]

    zmp_target = np.zeros((T, 2), dtype=np.float64)
    zmp_outside = np.zeros(T, dtype=np.float64)
    com_outside = np.zeros(T, dtype=np.float64)
    grounded = np.zeros(T, dtype=bool)
    support_polys = []

    role_floors = {r: float(np.percentile(world_roles[r][:, 1], 5)) for r in contact_roles}
    for fi in range(T):
        pts = []
        for r in contact_roles:
            if world_roles[r][fi, 1] <= role_floors[r] + 0.075:
                pts.append(world_roles[r][fi, [0, 2]])
        for r in extra_roles:
            if world_roles[r][fi, 1] <= floor_y + 0.085:
                pts.append(world_roles[r][fi, [0, 2]])
        poly = _convex_hull_2d(pts) if pts else np.zeros((0, 2), dtype=np.float64)
        support_polys.append(poly)
        if len(poly) > 0:
            grounded[fi] = True
            q_zmp, d_zmp = _closest_point_on_polygon_2d(zmp[fi], poly)
            _, d_com = _closest_point_on_polygon_2d(com_s[fi, [0, 2]], poly)
            eff_zmp = max(0.0, d_zmp - SOLE_MARGIN_M)
            eff_com = max(0.0, d_com - SOLE_MARGIN_M)
            zmp_outside[fi] = eff_zmp
            com_outside[fi] = eff_com
            if eff_zmp > 0.0 and d_zmp > 1e-9:
                # Target sits just inside the expanded sole boundary
                zmp_target[fi] = zmp[fi] + (q_zmp - zmp[fi]) * (eff_zmp / d_zmp)
            else:
                zmp_target[fi] = zmp[fi]
        else:
            zmp_target[fi] = zmp[fi]

    return {
        "times": ts,
        "floor_y": floor_y,
        "com": com,
        "vel": vel,
        "acc": acc,
        "zmp": zmp,
        "capture_point": cap,
        "zmp_target": zmp_target,
        "zmp_outside_m": zmp_outside,
        "com_outside_m": com_outside,
        "grounded": grounded,
        "support_polys": support_polys,
        "peak_grf_g": float(np.max(g_eff) / GRAVITY),
    }


def grade_balance(clip, sk, weapon=None, weapon_kg=None):
    """Return physical balance scorecard dict for a MotionLab Clip."""
    w_kg = resolve_weapon_mass(weapon=weapon, weapon_kg=weapon_kg)
    data = compute_com_and_zmp(clip, sk, weapon_kg=w_kg)
    if data is None:
        return {"skipped": "insufficient_frames_or_roles"}
    gr = data["grounded"]
    n_gr = int(gr.sum())
    n_air = int((~gr).sum())
    if n_gr == 0:
        return {
            "grounded_frames": 0,
            "airborne_frames": n_air,
            "balanced_ratio": 1.0,
            "mean_zmp_outside_m": 0.0,
            "max_zmp_outside_m": 0.0,
            "peak_grf_g": round(data["peak_grf_g"], 2),
            "weapon_mass_kg": round(w_kg, 2),
        }
    zo = data["zmp_outside_m"][gr]
    return {
        "grounded_frames": n_gr,
        "airborne_frames": n_air,
        "balanced_ratio": round(float(np.mean(zo <= 0.015)), 4),
        "mean_zmp_outside_m": round(float(np.mean(zo)), 4),
        "max_zmp_outside_m": round(float(np.max(zo)), 4),
        "peak_grf_g": round(data["peak_grf_g"], 2),
        "weapon_mass_kg": round(w_kg, 2),
    }


def refine_clip_balance(clip, sk, strength=0.65, weapon=None, weapon_kg=None, max_shift_m=0.14, ends=None):
    """Cascadeur-style grounded weight-shift solver: shifts pelvis horizontal weight toward the
    active foot support polygon when quasi-static leans leave the ZMP unsupported, then re-locks
    planted feet via analytical 2-bone leg IK + world foot facing preservation.

    The shift is left out while the torso is not upright (a roll, a fall, a get-up), and a leg solve that would turn
    a thigh or shin more than IK_JUMP_MAX_DEG from where it was is refused, as the footskate cleanup refuses it.
    ends: None = as the clip comes; "fade" = a one-shot, the shift fades to nothing at the first and last frame;
    "wrap" = a loop (last frame = first), the shift is smoothed round the seam and closes.
    """
    w_kg = resolve_weapon_mass(weapon=weapon, weapon_kg=weapon_kg)
    before = compute_com_and_zmp(clip, sk, weapon_kg=w_kg)
    if before is None:
        return {"skipped": "insufficient_frames_or_roles"}

    ts = before["times"]
    T = len(ts)
    dt = max(float(np.median(np.diff(ts))), 1e-4)
    roles_map = reference.roles(sk)
    t_bones = [bi for bi, tr in clip.tracks.items() if "t" in tr]
    root_i = roles_map.get("hips", None)
    if root_i not in t_bones:
        roots = [i for i, p in enumerate(sk.parents) if p < 0 and i in t_bones]
        root_i = roots[0] if roots else (t_bones[0] if t_bones else 0)

    # Attenuate shift during high horizontal acceleration (fast lunges/spins keep their momentum)
    # and on airborne or lying-down frames
    horiz_acc = np.linalg.norm(before["acc"][:, [0, 2]], axis=1)
    quasi_static = np.exp(-((horiz_acc / 7.5) ** 2))
    hips_h = before["com"][:, 1] - before["floor_y"]
    standing_gate = np.clip((hips_h - 0.40) / 0.25, 0.0, 1.0)
    W_rest = sk.world_rest()
    # Snapshot world poses BEFORE moving the pelvis: planted feet stay anchored to them, and they say where the torso is
    W_pre = [footskate._fk_all(clip, sk, fi) for fi in range(T)]
    upright = np.array([_torso_upright(W_pre[fi], roles_map, W_rest) for fi in range(T)], dtype=np.float64)
    gate = before["grounded"].astype(np.float64) * quasi_static * standing_gate * upright * float(np.clip(strength, 0.0, 1.0))

    raw_delta_xz = (before["zmp_target"] - before["zmp"]) * gate[:, None]
    mags = np.linalg.norm(raw_delta_xz, axis=1, keepdims=True)
    cap = float(max(0.01, max_shift_m))
    raw_delta_xz = np.where(mags > cap, raw_delta_xz * (cap / np.maximum(mags, 1e-9)), raw_delta_xz)

    # Wide temporal smoothing (~0.18 s sigma) so weight transfer feels organic and never adds hip jerk
    wrap = ends == "wrap"
    smooth_delta_xz = _smooth_nd(raw_delta_xz, max(2.0, 0.18 / dt), wrap)
    # Fade to zero on airborne frames so flight takeoffs stay crisp, and wherever the torso is not upright
    air_gate = _smooth_1d(before["grounded"].astype(np.float64), max(1.5, 0.08 / dt), wrap)
    smooth_delta_xz *= (air_gate * upright)[:, None]
    if ends == "fade":
        span = float(ts[-1] - ts[0])
        f = max(1e-6, min(0.20, 0.25 * span))
        u = np.clip(np.minimum(ts - ts[0], ts[-1] - ts) / f, 0.0, 1.0)
        smooth_delta_xz *= (u * u * (3.0 - 2.0 * u))[:, None]

    max_applied = float(np.max(np.linalg.norm(smooth_delta_xz, axis=1)))
    if max_applied < 1e-4:
        rep = grade_balance(clip, sk, weapon_kg=w_kg)
        rep["max_pelvis_shift_m"] = 0.0
        rep["zmp_outside_before_m"] = round(float(np.max(before["zmp_outside_m"][before["grounded"]])) if before["grounded"].any() else 0.0, 4)
        rep["zmp_outside_after_m"] = rep["zmp_outside_before_m"]
        return rep

    # Planted foot world positions & orientations BEFORE moving pelvis, so stance feet stay anchored
    from . import anatomy_critic as ac
    leg_chains = [
        (sd, roles_map.get(sd + "_thigh"), roles_map.get(sd + "_knee"), roles_map.get(sd + "_foot"))
        for sd in ("l", "r")
    ]
    leg_chains = [(sd, th_i, kn_i, ft_i) for (sd, th_i, kn_i, ft_i) in leg_chains if None not in (th_i, kn_i, ft_i)]
    leg_reach = {}
    foot_pre = {}
    foot_rot_pre = {}
    foot_grounded = {}
    for sd, th_i, kn_i, ft_i in leg_chains:
        lu = float(np.linalg.norm(W_rest[kn_i][:3, 3] - W_rest[th_i][:3, 3]))
        lv = float(np.linalg.norm(W_rest[ft_i][:3, 3] - W_rest[kn_i][:3, 3]))
        leg_reach[sd] = (lu + lv) * 0.992
        fp = np.array([W_pre[fi][ft_i][:3, 3] for fi in range(T)])
        foot_pre[sd] = fp
        foot_rot_pre[sd] = [W_pre[fi][ft_i][:3, :3].copy() for fi in range(T)]
        fy_floor = float(np.percentile(fp[:, 1], 5))
        foot_grounded[sd] = np.clip((fy_floor + 0.085 - fp[:, 1]) / 0.045, 0.0, 1.0)

    tr_root = clip.tracks.setdefault(root_i, {})
    if "t" not in tr_root:
        tr_root["t"] = np.broadcast_to(np.asarray(sk.rest_t[root_i], float), (T, 3)).copy()
    else:
        tr_root["t"] = np.asarray(tr_root["t"], dtype=np.float64).copy()

    applied_shifts = np.zeros(T, dtype=np.float64)
    for fi in range(T):
        shift_w = np.array([smooth_delta_xz[fi, 0], 0.0, smooth_delta_xz[fi, 1]], dtype=np.float64)
        # Keep shifted hip inside reach sphere of every grounded foot anchor
        for sd, th_i, _, _ in leg_chains:
            w_f = float(foot_grounded[sd][fi])
            if w_f < 0.1:
                continue
            hip_new = W_pre[fi][th_i][:3, 3] + shift_w
            diff = hip_new - foot_pre[sd][fi]
            dist = float(np.linalg.norm(diff))
            # a leg the clip already holds straighter than the limit keeps that: only what the shift adds is taken back
            lim = max(leg_reach[sd], float(np.linalg.norm(W_pre[fi][th_i][:3, 3] - foot_pre[sd][fi])))
            if dist > lim and dist > 1e-6:
                shift_w -= (diff / dist) * (dist - lim)
        applied_shifts[fi] = float(np.linalg.norm(shift_w))
        p_root = sk.parents[root_i]
        R_par = np.eye(3) if p_root < 0 else W_pre[fi][p_root][:3, :3]
        tr_root["t"][fi] = tr_root["t"][fi] + R_par.T @ shift_w

    # Re-solve 2-bone leg IK back to the pre-shift floor anchors + preserve world foot orientation
    for sd, th_i, kn_i, ft_i in leg_chains:
        for bi in (th_i, kn_i, ft_i):
            tr_b = clip.tracks.setdefault(bi, {})
            if "r" not in tr_b:
                tr_b["r"] = np.broadcast_to(np.asarray(sk.rest_q[bi], float), (T, 4)).copy()
            else:
                tr_b["r"] = np.asarray(tr_b["r"], dtype=np.float64).copy()

    l_th = roles_map.get("l_thigh")
    r_th = roles_map.get("r_thigh")
    ik_refused = 0
    for fi in range(T):
        if applied_shifts[fi] < 1e-6:        # the pelvis did not move on this frame: its legs stay as they are
            continue
        W = footskate._fk_all(clip, sk, fi)
        if l_th is not None and r_th is not None:
            left_v = W[l_th][:3, 3] - W[r_th][:3, 3]
            fwd = np.cross(left_v, [0.0, 1.0, 0.0])
            fwd = mx.norm(fwd) if float(np.linalg.norm(fwd)) > 1e-4 else np.array([0.0, 0.0, 1.0])
        else:
            fwd = np.array([0.0, 0.0, 1.0])
        for sd, th_i, kn_i, ft_i in leg_chains:
            w_f = float(foot_grounded[sd][fi])
            if w_f < 1e-3:
                continue
            p_hip = W[th_i][:3, 3]
            p_kn = W[kn_i][:3, 3]
            p_ft = W[ft_i][:3, 3]
            tgt = (1.0 - w_f) * p_ft + w_f * foot_pre[sd][fi]
            R_th_d, R_kn_d = footskate._solve_2bone_leg_ik_world(p_hip, p_kn, p_ft, tgt, fwd)
            p_th_par = sk.parents[th_i]
            R_par_th = np.eye(3) if p_th_par < 0 else W[p_th_par][:3, :3]
            R_th_new_w = R_th_d @ W[th_i][:3, :3]
            q_th_new = mx.m3_to_q(R_par_th.T @ R_th_new_w)
            R_kn_new_w = R_kn_d @ (R_th_d @ W[kn_i][:3, :3])
            q_kn_loc = mx.m3_to_q(R_th_new_w.T @ R_kn_new_w)
            shin_ax = mx.norm(sk.rest_t[ft_i]) if np.linalg.norm(sk.rest_t[ft_i]) > 1e-4 else np.array([1.0, 0.0, 0.0])
            dq_kn = mx.q_mul(mx.q_conj(sk.rest_q[kn_i]), q_kn_loc)
            qs_kn, _, _, _ = ac.swing_twist_decompose(dq_kn, shin_ax)
            q_kn_new = mx.q_mul(sk.rest_q[kn_i], qs_kn)
            R_kn_final_w = R_th_new_w @ mx.q_to_m3(q_kn_new)
            q_ft_keep = mx.m3_to_q(R_kn_final_w.T @ foot_rot_pre[sd][fi])
            # Jump guard (as footskate.cleanup_footskate): a solve that flips the leg is refused, the leg stays
            q_th_old = clip.tracks[th_i]["r"][fi]
            q_kn_old = clip.tracks[kn_i]["r"][fi]
            th_jump = float(np.degrees(2.0 * np.arccos(np.clip(abs(np.dot(mx.norm(q_th_old), mx.norm(q_th_new))), 0.0, 1.0))))
            kn_jump = float(np.degrees(2.0 * np.arccos(np.clip(abs(np.dot(mx.norm(q_kn_old), mx.norm(q_kn_new))), 0.0, 1.0))))
            if th_jump > IK_JUMP_MAX_DEG or kn_jump > IK_JUMP_MAX_DEG:
                ik_refused += 1
                continue
            clip.tracks[th_i]["r"][fi] = q_th_new
            clip.tracks[kn_i]["r"][fi] = q_kn_new
            clip.tracks[ft_i]["r"][fi] = mx.q_slerp(clip.tracks[ft_i]["r"][fi], q_ft_keep, w_f)

    for _, th_i, kn_i, ft_i in leg_chains:
        for bi in (th_i, kn_i, ft_i):
            clip.tracks[bi]["r"] = amor.unroll_quaternions(clip.tracks[bi]["r"])
            if wrap:
                clip.tracks[bi]["r"][-1] = clip.tracks[bi]["r"][0]
    if wrap:
        tr_root["t"][-1, 1] = tr_root["t"][0, 1]
    max_applied = float(applied_shifts.max()) if len(applied_shifts) else 0.0

    after = grade_balance(clip, sk, weapon_kg=w_kg)
    after["max_pelvis_shift_m"] = round(max_applied, 4)
    after["leg_solves_refused"] = ik_refused
    after["zmp_outside_before_m"] = round(
        float(np.max(before["zmp_outside_m"][before["grounded"]])) if before["grounded"].any() else 0.0, 4
    )
    after["zmp_outside_after_m"] = after["max_zmp_outside_m"]
    return after
