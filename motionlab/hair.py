# PZA's Kenshi Motion Lab - 8-Region HairGPT-Style Kenshi Hair Card Generator.
# Pure Python/NumPy + Pillow (zero external ML weights required).
# Implements HairGPT's 8-region scalp partition & 3-stage dual-decoupled strand synthesis
# (Layout -> Coarse Backbone -> Bishop-frame Style Residuals) + Planar-DAT skull clearance
# + UV-mapped Kenshi hair card extrusion & procedural strand atlas.
# Author: PZA. GPLv3.
import copy
import json
import os
import numpy as np

from . import gltf
from .refit import (
    _load_model,
    _nearest_indices,
    compute_vertex_normals,
    resolve_race_paths,
)

SCALP_REGIONS = (
    "front",
    "top",
    "crown",
    "nape",
    "left_side",
    "right_side",
    "left_temple",
    "right_temple",
)


def _unit(v, eps=1e-8):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)


def extract_scalp_regions(body):
    """Extract head collider and partition Kenshi scalp vertices into HairGPT's 8 semantic regions.

    Returns dict with:
      head_V, head_N: skull + upper torso collider vertices/normals
      skull_center: (3,) approximate cranium center
      skull_radius: float approximate cranium radius
      regions: {region_name: (V_reg, N_reg)} scalp surface points & outward normals
    """
    sk = body.skeleton
    if sk is None or "Bip01 Head" not in sk.names:
        raise ValueError("Body mesh must have a Kenshi skeleton with 'Bip01 Head'.")

    hi = sk.names.index("Bip01 Head")
    V = np.asarray(body.verts, dtype=np.float64)
    N = compute_vertex_normals(V, body.tris)

    head_mask = np.any((body.joints == hi) & (body.weights > 0.25), axis=1)
    hv = V[head_mask]
    hn = N[head_mask]
    if len(hv) < 32:
        raise ValueError("Head mesh has too few vertices weighted to Bip01 Head.")

    # Upper-body collider (head + neck + chest/shoulders) so long hair drapes over shoulders cleanly
    y_min_col = float(hv[:, 1].min()) - 0.32
    col_mask = V[:, 1] >= y_min_col
    col_V = V[col_mask]
    col_N = N[col_mask]

    # Cranium center sits slightly back/up from full head bbox center (which includes chin/nose)
    y_top = float(hv[:, 1].max())
    y_bot = float(hv[:, 1].min())
    head_h = y_top - y_bot
    z_min, z_max = float(hv[:, 2].min()), float(hv[:, 2].max())
    x_mid = 0.5 * (float(hv[:, 0].min()) + float(hv[:, 0].max()))
    skull_center = np.array([
        x_mid,
        y_bot + 0.60 * head_h,
        z_min + 0.44 * (z_max - z_min),
    ], dtype=np.float64)
    skull_radius = float(np.median(np.linalg.norm(hv - skull_center, axis=1)))

    # Relative vector from cranium center
    rel = hv - skull_center
    r = np.linalg.norm(rel, axis=1)
    rx, ry, rz = rel[:, 0], rel[:, 1], rel[:, 2]
    # Elevation angle (-pi/2..+pi/2) and azimuth (0 = front +Z, pi = back -Z, +X = left)
    elev = np.arcsin(np.clip(ry / np.maximum(r, 1e-6), -1.0, 1.0))
    az = np.arctan2(rx, rz)  # [-pi, pi], 0 is front +Z

    # Keep only scalp vertices (exclude face, chin, ears, neck)
    # Front hairline is higher (~22 deg elev); sides/temples dip to ~0 deg; nape dips to ~-22 deg.
    abs_az = np.abs(az)
    min_elev = np.where(
        abs_az < 0.65,
        0.34,  # forehead hairline
        np.where(
            abs_az < 1.35,
            0.06,  # temples / above ears
            np.where(abs_az < 2.20, -0.06, -0.36),  # sides / nape
        ),
    )
    # Exclude nose/face protrusion and outward-pointing anomalies (e.g. Shek horns far from skull)
    outward_ok = np.einsum("ij,ij->i", hn, _unit(rel)) > 0.15
    scalp_mask = (elev >= min_elev) & (r <= skull_radius * 1.48) & outward_ok

    sv = hv[scalp_mask]
    sn = hn[scalp_mask]
    s_elev = elev[scalp_mask]
    s_az = az[scalp_mask]
    s_abs_az = np.abs(s_az)

    regions = {}
    masks = {
        "front": (s_abs_az < 0.78) & (s_elev >= 0.30) & (s_elev < 1.02),
        "top": (s_elev >= 0.92) & (s_az > -2.1) & (s_az < 2.1),
        "crown": (s_abs_az >= 1.55) & (s_elev >= 0.36),
        "nape": (s_abs_az >= 1.95) & (s_elev < 0.42),
        "left_side": (s_az >= 0.85) & (s_az < 2.05) & (s_elev >= -0.08) & (s_elev < 0.95),
        "right_side": (s_az <= -0.85) & (s_az > -2.05) & (s_elev >= -0.08) & (s_elev < 0.95),
        "left_temple": (s_az >= 0.55) & (s_az < 1.15) & (s_elev >= 0.04) & (s_elev < 0.52),
        "right_temple": (s_az <= -0.55) & (s_az > -1.15) & (s_elev >= 0.04) & (s_elev < 0.52),
    }
    for name in SCALP_REGIONS:
        m = masks[name]
        if int(np.sum(m)) == 0:
            regions[name] = (np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64))
        else:
            regions[name] = (sv[m], sn[m])

    return {
        "col_V": col_V,
        "col_N": col_N,
        "head_mask": head_mask,
        "scalp_vert_mask": _full_scalp_mask(len(V), head_mask, scalp_mask),
        "skull_center": skull_center,
        "skull_radius": skull_radius,
        "y_top": y_top,
        "y_bot": y_bot,
        "regions": regions,
    }


def _full_scalp_mask(n_verts, head_mask, scalp_mask):
    out = np.zeros(n_verts, dtype=bool)
    out[np.nonzero(head_mask)[0][scalp_mask]] = True
    return out


def _build_scalp_cap(body, scalp, offset_m=0.0065, max_abs_x=None):
    """Build a tight hair-colored scalp under-cap (standard in game hair assets) so parting seams
    and moving LEAF hair cards never expose bare skull skin underneath."""
    sk = body.skeleton
    hi = sk.names.index("Bip01 Head")
    sm = scalp["scalp_vert_mask"].copy()
    if max_abs_x is not None:
        sc_x = float(scalp["skull_center"][0])
        sm &= np.abs(body.verts[:, 0] - sc_x) <= float(max_abs_x)
    tri_ok = np.all(sm[body.tris], axis=1)
    if not np.any(tri_ok):
        return None
    sub_tris = body.tris[tri_ok]
    used = np.unique(sub_tris)
    remap = np.full(len(body.verts), -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)

    V_all = np.asarray(body.verts, dtype=np.float64)
    N_all = compute_vertex_normals(V_all, body.tris)
    cap_V = (V_all[used] + N_all[used] * float(offset_m)).astype(np.float32)
    cap_T = remap[sub_tris].astype(np.int32)
    # Map UVs into the solid dark root band of column 0 of the hair card atlas
    cap_UV = np.full((len(used), 2), [0.125, 0.14], dtype=np.float32)
    cap_J = np.zeros((len(used), 4), dtype=np.uint16)
    cap_J[:, 0] = hi
    cap_W = np.zeros((len(used), 4), dtype=np.float32)
    cap_W[:, 0] = 1.0
    return cap_V, cap_T, cap_UV, cap_J, cap_W


def _fps_sample(V, N, count, rng):
    """Farthest-point sampling for even, organic strand root distribution (Stage 1: Layout)."""
    n_pts = len(V)
    if n_pts == 0 or count <= 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)
    k = min(int(count), n_pts)
    chosen = np.empty(k, dtype=np.int32)
    chosen[0] = int(rng.integers(0, n_pts))
    d2 = np.sum((V - V[chosen[0]]) ** 2, axis=1)
    for i in range(1, k):
        chosen[i] = int(np.argmax(d2))
        nd2 = np.sum((V - V[chosen[i]]) ** 2, axis=1)
        d2 = np.minimum(d2, nd2)
    return V[chosen], N[chosen]


def _bishop_frames(pts):
    """Compute parallel-transport (Bishop 1975) frames (T, N_b, B_b) along a polyline."""
    M = len(pts)
    T = np.zeros((M, 3), dtype=np.float64)
    T[:-1] = pts[1:] - pts[:-1]
    T[-1] = T[-2]
    T = _unit(T)

    Nb = np.zeros((M, 3), dtype=np.float64)
    ref = np.array([0.0, 0.0, 1.0]) if abs(T[0, 2]) < 0.85 else np.array([1.0, 0.0, 0.0])
    n0 = np.cross(T[0], ref)
    Nb[0] = n0 / max(float(np.linalg.norm(n0)), 1e-8)

    for i in range(1, M):
        v = np.cross(T[i - 1], T[i])
        s = float(np.linalg.norm(v))
        if s < 1e-7:
            Nb[i] = Nb[i - 1]
        else:
            axis = v / s
            c = float(np.clip(np.dot(T[i - 1], T[i]), -1.0, 1.0))
            ang = np.arccos(c)
            # Rodrigues rotation of Nb[i-1] around axis by ang
            n_prev = Nb[i - 1]
            Nb[i] = (
                n_prev * np.cos(ang)
                + np.cross(axis, n_prev) * np.sin(ang)
                + axis * np.dot(axis, n_prev) * (1.0 - np.cos(ang))
            )
            Nb[i] -= np.dot(Nb[i], T[i]) * T[i]
            Nb[i] /= max(float(np.linalg.norm(Nb[i])), 1e-8)

    Bb = _unit(np.cross(T, Nb))
    return T, Nb, Bb


def _push_outside_collider(pts, col_V, col_N, eps=0.006):
    """Planar-DAT normal-only clearance pass keeping strands cleanly outside skull & shoulders."""
    out = pts.copy()
    for _ in range(3):
        nn = _nearest_indices(out, col_V)
        a = col_V[nn]
        na = col_N[nn]
        d = np.einsum("ij,ij->i", out - a, na)
        viol = d < eps
        if not np.any(viol):
            break
        out[viol] = out[viol] + (eps - d[viol])[:, None] * na[viol]
    return out


def grow_guide_strands(scalp, recipe, seed=42):
    """Run HairGPT's 3-stage dual-decoupled strand synthesis across all 8 scalp regions.

    Returns list of dicts: {pts: (S, 3), width: float, region: str, card_col: int, pin_frac: float}
    """
    rng = np.random.default_rng(seed)
    col_V, col_N = scalp["col_V"], scalp["col_N"]
    sc = scalp["skull_center"]
    sr = scalp["skull_radius"]

    global_cfg = recipe.get("global", {})
    part_x = float(global_cfg.get("part_x", 0.0))
    part_strength = float(global_cfg.get("part_strength", 0.35))
    gather_rel = global_cfg.get("gather_rel")  # optional [dx, dy, dz] in skull radii
    gather_pt = sc + np.asarray(gather_rel, dtype=np.float64) * sr if gather_rel is not None else None
    tail_len = float(global_cfg.get("tail_length", 0.0))
    n_segs = int(global_cfg.get("segments", 9))

    strands = []
    reg_cfgs = recipe.get("regions", {})

    # Build ordered list of (reg_name, rc) tasks: base 8 regions + optional extra_layers (e.g. crown spikes / tiered mane)
    tasks = [(rn, reg_cfgs.get(rn, {})) for rn in SCALP_REGIONS]
    for el in recipe.get("extra_layers", []):
        tasks.append((el["region"], el))

    for reg_name, rc in tasks:
        count = int(rc.get("count", 0))
        if count <= 0:
            continue
        rV, rN = scalp["regions"][reg_name]
        if len(rV) == 0:
            continue
        max_abs_x = rc.get("max_abs_x")
        if max_abs_x is not None:
            xm = np.abs(rV[:, 0] - sc[0]) <= float(max_abs_x)
            rV, rN = rV[xm], rN[xm]
            if len(rV) == 0:
                continue

        # Stage 1: Layout (farthest-point root sampling on region manifold)
        roots, rnorms = _fps_sample(rV, rN, count, rng)

        length_base = float(rc.get("length", 0.16))
        len_jit = float(rc.get("length_jitter", 0.15))
        lift = float(rc.get("lift", 0.45))
        gravity = float(rc.get("gravity", 0.85))
        sweep_z = float(rc.get("sweep_z", -0.25))  # negative = sweep back toward nape
        sweep_x = float(rc.get("sweep_x", 0.0))
        abs_sweep_x = float(rc.get("abs_sweep_x", 0.0))  # signed world-X sweep (for asymmetric bangs)
        flare_out = float(rc.get("flare_out", 0.0))  # outward radial mane flare
        gather_w = float(rc.get("gather", 0.0))
        wave_amp = float(rc.get("wave_amp", 0.008))
        wave_freq = float(rc.get("wave_freq", 1.5))
        curl_amp = float(rc.get("curl_amp", 0.0))
        curl_freq = float(rc.get("curl_freq", 3.5))
        width = float(rc.get("width", 0.032))
        tip_taper = float(rc.get("tip_taper", global_cfg.get("tip_taper", 0.62)))
        arch_scale = float(rc.get("arch_scale", global_cfg.get("arch_scale", 0.18)))
        card_col = int(rc.get("card_col", 0))

        for i in range(len(roots)):
            # Tuck root slightly into scalp (-1.5mm) so card bases never show as flat shingle edges
            p = roots[i] - rnorms[i] * 0.0015
            n0 = rnorms[i]
            L = length_base * (1.0 + float(rng.uniform(-len_jit, len_jit)))
            ds = L / n_segs

            # Stage 2: Coarse Backbone integration
            pts = np.zeros((n_segs + 1, 3), dtype=np.float64)
            pts[0] = p
            dir_v = n0.copy()
            side_sign = 1.0 if (p[0] - (sc[0] + part_x)) >= 0.0 else -1.0
            if reg_name == "front" and abs(p[0] - (sc[0] + part_x)) < 0.012:
                side_sign = 1.0 if rng.random() > 0.5 else -1.0

            for s in range(1, n_segs + 1):
                t = s / n_segs
                # Smooth blend from initial scalp lift into gravity + parting (front/top only) + directional sweep
                f_lift = max(0.0, 1.0 - 2.6 * t) * lift * n0
                f_grav = (0.35 + 0.65 * t) * gravity * np.array([0.0, -1.0, 0.0])
                reg_part = part_strength if reg_name in ("front", "top") else 0.0
                f_part = max(0.0, 1.0 - 2.4 * t) * reg_part * np.array([side_sign, 0.0, 0.0])
                f_sweep = max(0.25, 1.0 - 0.65 * t) * np.array([sweep_x * side_sign + abs_sweep_x, 0.0, sweep_z])
                if flare_out > 1e-5:
                    horiz = np.array([pts[s - 1, 0] - sc[0], 0.0, pts[s - 1, 2] - sc[2]])
                    hl = float(np.linalg.norm(horiz))
                    f_flare = (flare_out * (0.35 + 0.65 * t)) * (horiz / max(hl, 1e-4))
                else:
                    f_flare = np.zeros(3)
                flow = f_lift + f_grav + f_part + f_sweep + f_flare

                if gather_pt is not None and gather_w > 0.0:
                    to_g = gather_pt - pts[s - 1]
                    dg = float(np.linalg.norm(to_g))
                    if dg > 0.018:
                        flow = (1.0 - gather_w) * flow + gather_w * (to_g / dg) * 1.8
                    else:
                        # Past gather knot -> cascade downward/backward as ponytail
                        flow = np.array([0.0, -1.0, -0.22])

                dir_v = 0.45 * dir_v + 0.55 * _unit(flow)
                dir_v = _unit(dir_v)
                pts[s] = pts[s - 1] + dir_v * ds

            # Optional ponytail cascade extension from gather point
            if gather_pt is not None and gather_w > 0.65 and tail_len > 0.01:
                pts[-1] = 0.3 * pts[-1] + 0.7 * (gather_pt + rng.normal(0.0, 0.008, 3))

            pts[1:] = _push_outside_collider(pts[1:], col_V, col_N, eps=0.0065)

            # Stage 3: Bishop-frame Style Residuals (waves, curls, organic noise)
            _, Nb, Bb = _bishop_frames(pts)
            phase = float(rng.uniform(0.0, 2.0 * np.pi))
            ts = np.linspace(0.0, 1.0, len(pts))
            env = np.sin(np.clip(ts * np.pi * 0.85, 0.0, np.pi)) * ts  # zero at root, swells along body
            disp = np.zeros_like(pts)
            if wave_amp > 1e-5:
                w = wave_amp * env * np.sin(2.0 * np.pi * wave_freq * ts + phase)
                disp += w[:, None] * Nb
            if curl_amp > 1e-5:
                ang = 2.0 * np.pi * curl_freq * ts + phase
                disp += (curl_amp * env * np.cos(ang))[:, None] * Nb
                disp += (curl_amp * env * np.sin(ang))[:, None] * Bb
            pts[1:] = _push_outside_collider(pts[1:] + disp[1:], col_V, col_N, eps=0.0055)

            strands.append({
                "pts": pts,
                "width": width * float(rng.uniform(0.85, 1.18)),
                "tip_taper": tip_taper,
                "arch_scale": arch_scale,
                "card_style": rc.get("card_style", global_cfg.get("card_style", "ribbon")),
                "region": reg_name,
                "card_col": card_col,
            })

    # If recipe defines an explicit ponytail cascade bundle anchored at gather_pt
    if gather_pt is not None and tail_len > 0.01:
        tail_count = int(global_cfg.get("tail_count", 18))
        tail_width = float(global_cfg.get("tail_width", 0.036))
        tail_wave = float(global_cfg.get("tail_wave", 0.012))
        for i in range(tail_count):
            ang = 2.0 * np.pi * i / max(tail_count, 1) + float(rng.uniform(-0.15, 0.15))
            ring_r = 0.012 * float(rng.uniform(0.4, 1.1))
            radial = np.array([np.cos(ang), np.sin(ang) * 0.65, -0.35])
            radial = _unit(radial)
            p0 = gather_pt + radial * ring_r
            L = tail_len * float(rng.uniform(0.82, 1.12))
            ds = L / n_segs
            pts = np.zeros((n_segs + 1, 3), dtype=np.float64)
            pts[0] = p0
            dir_v = _unit(np.array([radial[0] * 0.55, 0.35 + radial[1] * 0.3, -0.85]))
            for s in range(1, n_segs + 1):
                t = s / n_segs
                flow = np.array([radial[0] * 0.32 * (1.0 - 0.6 * t), -0.95 - 0.4 * t, -0.45 * (1.0 - 0.7 * t)])
                dir_v = _unit(0.4 * dir_v + 0.6 * _unit(flow))
                pts[s] = pts[s - 1] + dir_v * ds
            pts[1:] = _push_outside_collider(pts[1:], col_V, col_N, eps=0.008)
            _, Nb, Bb = _bishop_frames(pts)
            ts = np.linspace(0.0, 1.0, len(pts))
            ph = float(rng.uniform(0.0, 2.0 * np.pi))
            pts[1:] += (tail_wave * ts[1:] * np.sin(2.0 * np.pi * 1.4 * ts[1:] + ph))[:, None] * Nb[1:]
            pts[1:] = _push_outside_collider(pts[1:], col_V, col_N, eps=0.007)
            strands.append({
                "pts": pts,
                "width": tail_width * float(rng.uniform(0.85, 1.2)),
                "region": "ponytail",
                "card_col": 1 if (i % 3 != 0) else 2,
            })

    return strands


def generate_hair_card_atlas(out_rgba_png, out_normal_png=None, size=512, base_rgb=(42, 34, 30), seed=7):
    """Generate a 4-column procedural hair-card RGBA texture atlas (albedo + feathered alpha)
    and optional tangent-space normal map. Pure NumPy + Pillow.
    Columns: [0: dense base | 1: mid-clump | 2: wispy locks | 3: fine flyaways]."""
    from PIL import Image

    rng = np.random.default_rng(seed)
    H = W = int(size)
    col_w = W // 4
    albedo = np.zeros((H, W, 3), dtype=np.float32)
    alpha = np.zeros((H, W), dtype=np.float32)
    height = np.zeros((H, W), dtype=np.float32)

    ys = np.linspace(0.0, 1.0, H, dtype=np.float32)  # 0 = root, 1 = tip
    base = np.asarray(base_rgb, dtype=np.float32) / 255.0

    col_specs = [
        {"n_fibers": 110, "spread": 0.44, "w_px": 2.4, "alpha_gain": 1.05, "tip_start": 0.72},
        {"n_fibers": 80, "spread": 0.40, "w_px": 2.0, "alpha_gain": 0.98, "tip_start": 0.62},
        {"n_fibers": 52, "spread": 0.36, "w_px": 1.6, "alpha_gain": 0.90, "tip_start": 0.48},
        {"n_fibers": 28, "spread": 0.38, "w_px": 1.2, "alpha_gain": 0.82, "tip_start": 0.40},
    ]

    xs_local = np.arange(col_w, dtype=np.float32)[None, :]  # (1, col_w)
    for c_idx, spec in enumerate(col_specs):
        x0 = c_idx * col_w
        c_alb = np.zeros((H, col_w, 3), dtype=np.float32)
        c_alp = np.zeros((H, col_w), dtype=np.float32)
        c_h = np.zeros((H, col_w), dtype=np.float32)

        for _ in range(spec["n_fibers"]):
            u0 = 0.5 + float(rng.normal(0.0, spec["spread"] * 0.42))
            u0 = float(np.clip(u0, 0.08, 0.92))
            # Taper fiber slightly toward center at the tip
            taper_u = u0 + (0.5 - u0) * (0.45 * ys ** 1.6)
            wiggle = float(rng.uniform(0.008, 0.032)) * np.sin(
                2.0 * np.pi * float(rng.uniform(0.8, 2.4)) * ys + float(rng.uniform(0, 6.28))
            )
            cx = np.clip(taper_u + wiggle, 0.03, 0.97) * col_w  # (H,)
            tip_end = float(rng.uniform(spec["tip_start"], 1.0))
            fw = spec["w_px"] * float(rng.uniform(0.7, 1.35)) * np.clip((tip_end - ys) / 0.25, 0.15, 1.0)
            dist = np.abs(xs_local - cx[:, None])
            prof = np.exp(-0.5 * (dist / np.maximum(fw[:, None], 0.4)) ** 2)
            # Root & tip alpha fade
            root_fade = np.clip(ys / 0.06, 0.2, 1.0)
            tip_fade = np.clip((tip_end - ys) / 0.18, 0.0, 1.0)
            f_alpha = prof * (root_fade * tip_fade)[:, None] * spec["alpha_gain"]

            # Per-strand shade & Marschner-like sheen band around y ~ 0.35
            shade = float(rng.uniform(0.72, 1.28)) * (0.68 + 0.38 * ys + 0.22 * np.exp(-((ys - 0.36) / 0.18) ** 2))
            tint = np.clip(base[None, :] * shade[:, None] + rng.uniform(-0.02, 0.02, 3), 0.02, 0.98)

            mask = f_alpha > c_alp
            c_h = np.maximum(c_h, f_alpha)
            # Soft over-blend
            w_new = np.clip(f_alpha, 0.0, 1.0)[:, :, None]
            c_alb = np.where(mask[:, :, None], tint[:, None, :] * w_new + c_alb * (1.0 - w_new), c_alb)
            c_alp = np.clip(np.maximum(c_alp, f_alpha), 0.0, 1.0)

        # Fill 100% of background with dark root-to-tip fiber shade (no grey/white fringe for opaque Kenshi Character shader)
        low = c_alp < 0.25
        bg_shade = (0.72 + 0.18 * ys)[:, None, None] * base[None, None, :]
        c_alb = np.where(low[:, :, None], bg_shade, c_alb)
        # Ensure root band (top 8% of card) is solid dark hair, never faded pale/white
        root_rows = int(0.08 * H)
        c_alb[:root_rows] = np.minimum(c_alb[:root_rows], base[None, None, :] * 0.92)
        c_alp[:root_rows] = np.maximum(c_alp[:root_rows], 0.95)
        albedo[:, x0 : x0 + col_w] = c_alb
        alpha[:, x0 : x0 + col_w] = c_alp
        height[:, x0 : x0 + col_w] = c_h

    rgba = np.concatenate([
        np.clip(albedo * 255.0, 0, 255).astype(np.uint8),
        np.clip(alpha * 255.0, 0, 255).astype(np.uint8)[:, :, None],
    ], axis=2)
    os.makedirs(os.path.dirname(os.path.abspath(out_rgba_png)), exist_ok=True)
    Image.fromarray(rgba).save(out_rgba_png)

    if out_normal_png:
        gx = np.gradient(height, axis=1) * 3.5
        gy = np.gradient(height, axis=0) * 1.5
        nz = np.ones_like(gx)
        nrm = _unit(np.stack([-gx, -gy, nz], axis=-1))
        n_rgb = np.clip((nrm * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        Image.fromarray(n_rgb).save(out_normal_png)

    return albedo, alpha


def strands_to_hair_cards(strands, body, scalp, atlas_rgb=None, scalp_cap=True, cap_max_abs_x=None):
    """Extrude guide strands into layered arched V-profile Kenshi hair cards rigged to Bip01 Head
    (with smooth Neck/Spine2 falloff on long lower tips), plus an optional tight scalp under-cap
    so parting seams never expose bare skull skin. Returns a MotionLab Model."""
    sk = body.skeleton
    hi = sk.names.index("Bip01 Head")
    ni = sk.names.index("Bip01 Neck") if "Bip01 Neck" in sk.names else hi
    si = sk.names.index("Bip01 Spine2") if "Bip01 Spine2" in sk.names else ni
    sc = scalp["skull_center"]
    y_neck = scalp["y_bot"] + 0.14 * (scalp["y_top"] - scalp["y_bot"])

    all_V, all_UV, all_T = [], [], []
    all_J, all_W = [], []
    leaf_chains = []
    voff = 0

    if scalp_cap:
        cap = _build_scalp_cap(body, scalp, offset_m=0.0065, max_abs_x=cap_max_abs_x)
        if cap is not None:
            cV, cT, cUV, cJ, cW = cap
            all_V.append(cV)
            all_T.append(cT)
            all_UV.append(cUV)
            all_J.append(cJ)
            all_W.append(cW)
            voff += len(cV)

    for st in strands:
        pts = st["pts"]
        w_base = float(st["width"])
        col = int(st["card_col"]) % 4
        u0, u1 = col * 0.25 + 0.008, (col + 1) * 0.25 - 0.008
        u_mid = 0.5 * (u0 + u1)

        T, _, _ = _bishop_frames(pts)
        M = len(pts)
        # Orient ribbon face tangent to skull surface (so cards wrap smoothly instead of edge-on)
        rad = _unit(pts - sc[None, :])
        side = np.cross(T, rad)
        snorm = np.linalg.norm(side, axis=1, keepdims=True)
        fallback = np.cross(T, np.array([[0.0, 0.0, 1.0]]))
        side = np.where(snorm > 1e-4, side / np.maximum(snorm, 1e-6), _unit(fallback))
        out_n = _unit(np.cross(side, T))

        ts = np.linspace(0.0, 1.0, M)
        tip_taper = float(st.get("tip_taper", 0.62))
        arch_scale = float(st.get("arch_scale", 0.18))
        card_style = st.get("card_style", "ribbon")

        if card_style == "spike3d":
            # Sculpted closed 4-sided diamond-profile anime spike tube converging to a single razor tip vertex!
            # Ring per segment k=0..M-2: [left, top_ridge, right, bottom_ridge] -> crisp 3D facets from every angle.
            w_prof = w_base * (0.85 + 0.25 * np.sin(ts * np.pi * 0.65)) * np.maximum(0.0, (1.0 - ts) ** 1.12)
            thick = w_prof * max(arch_scale, 0.30)
            n_rings = M - 1
            n_v_card = n_rings * 4 + 1  # +1 single needle tip vertex
            V_card = np.zeros((n_v_card, 3), dtype=np.float32)
            UV_card = np.zeros((n_v_card, 2), dtype=np.float32)
            J_card = np.zeros((n_v_card, 4), dtype=np.uint16)
            W_card = np.zeros((n_v_card, 4), dtype=np.float32)

            for k in range(n_rings):
                hw = 0.5 * w_prof[k]
                th = thick[k]
                p = pts[k]
                V_card[4 * k + 0] = p - side[k] * hw
                V_card[4 * k + 1] = p + out_n[k] * th
                V_card[4 * k + 2] = p + side[k] * hw
                V_card[4 * k + 3] = p - out_n[k] * (0.45 * th)

                v_uv = float(ts[k])
                UV_card[4 * k + 0] = [u0, v_uv]
                UV_card[4 * k + 1] = [u_mid, v_uv]
                UV_card[4 * k + 2] = [u1, v_uv]
                UV_card[4 * k + 3] = [u_mid, v_uv]

                y = float(p[1])
                if y >= y_neck:
                    jb, wb = (hi, 0, 0, 0), (1.0, 0.0, 0.0, 0.0)
                else:
                    alpha_n = float(np.clip((y_neck - y) / 0.16, 0.0, 0.65))
                    jb, wb = (hi, ni, si, 0), (1.0 - alpha_n, alpha_n * 0.65, alpha_n * 0.35, 0.0)
                for c in range(4):
                    J_card[4 * k + c] = jb
                    W_card[4 * k + c] = wb

            # Final razor tip vertex
            tip_idx = n_rings * 4
            V_card[tip_idx] = pts[-1]
            UV_card[tip_idx] = [u_mid, 1.0]
            y_tip = float(pts[-1, 1])
            if y_tip >= y_neck:
                J_card[tip_idx], W_card[tip_idx] = (hi, 0, 0, 0), (1.0, 0.0, 0.0, 0.0)
            else:
                alpha_n = float(np.clip((y_neck - y_tip) / 0.16, 0.0, 0.65))
                J_card[tip_idx] = (hi, ni, si, 0)
                W_card[tip_idx] = (1.0 - alpha_n, alpha_n * 0.65, alpha_n * 0.35, 0.0)

            tris = []
            for k in range(n_rings - 1):
                r0 = voff + 4 * k
                r1 = voff + 4 * (k + 1)
                for c in range(4):
                    cn = (c + 1) % 4
                    tris.append((r0 + c, r1 + c, r0 + cn))
                    tris.append((r0 + cn, r1 + c, r1 + cn))
            # 4-triangle pyramid cap closing cleanly to the single razor tip
            r_last = voff + 4 * (n_rings - 1)
            t_glob = voff + tip_idx
            for c in range(4):
                cn = (c + 1) % 4
                tris.append((r_last + c, t_glob, r_last + cn))

            if st["region"] == "ponytail" or (float(np.linalg.norm(pts[-1] - pts[0])) > 0.22):
                leaf_chains.append({
                    "region": st["region"],
                    "root_vert": int(voff + 1),
                    "center_verts": [int(voff + 4 * k + 1) for k in range(n_rings)] + [int(t_glob)],
                })

            all_V.append(V_card)
            all_UV.append(UV_card)
            all_T.append(np.asarray(tris, dtype=np.int32))
            all_J.append(J_card)
            all_W.append(W_card)
            voff += n_v_card
            continue

        # 3-vertex arched cross-section (left, raised center ridge, right) -> volumetric from all angles
        w_prof = w_base * (0.82 + 0.28 * np.sin(ts * np.pi * 0.72)) * np.maximum(0.03, 1.0 - tip_taper * ts ** 1.85)
        arch = w_prof * arch_scale

        V_card = np.zeros((M * 3, 3), dtype=np.float32)
        UV_card = np.zeros((M * 3, 2), dtype=np.float32)
        J_card = np.zeros((M * 3, 4), dtype=np.uint16)
        W_card = np.zeros((M * 3, 4), dtype=np.float32)

        for k in range(M):
            hw = 0.5 * w_prof[k]
            p = pts[k]
            V_card[3 * k + 0] = p - side[k] * hw
            V_card[3 * k + 1] = p + out_n[k] * arch[k]
            V_card[3 * k + 2] = p + side[k] * hw

            v_uv = float(ts[k])
            UV_card[3 * k + 0] = [u0, v_uv]
            UV_card[3 * k + 1] = [u_mid, v_uv]
            UV_card[3 * k + 2] = [u1, v_uv]

            # Skin weights: 100% Bip01 Head above neck; smooth blend into Neck/Spine2 below neck
            y = float(p[1])
            if y >= y_neck:
                jb, wb = (hi, 0, 0, 0), (1.0, 0.0, 0.0, 0.0)
            else:
                alpha_n = float(np.clip((y_neck - y) / 0.16, 0.0, 0.65))
                jb, wb = (hi, ni, si, 0), (1.0 - alpha_n, alpha_n * 0.65, alpha_n * 0.35, 0.0)
            for c in range(3):
                J_card[3 * k + c] = jb
                W_card[3 * k + c] = wb

        tris = []
        for k in range(M - 1):
            r0 = voff + 3 * k
            r1 = voff + 3 * (k + 1)
            # Left quad + right quad (front-facing)
            tris.append((r0, r1, r0 + 1))
            tris.append((r0 + 1, r1, r1 + 1))
            tris.append((r0 + 1, r1 + 1, r0 + 2))
            tris.append((r0 + 2, r1 + 1, r1 + 2))

        if st["region"] == "ponytail" or (float(np.linalg.norm(pts[-1] - pts[0])) > 0.22):
            leaf_chains.append({
                "region": st["region"],
                "root_vert": int(voff + 1),
                "center_verts": [int(voff + 3 * k + 1) for k in range(M)],
            })

        all_V.append(V_card)
        all_UV.append(UV_card)
        all_T.append(np.asarray(tris, dtype=np.int32))
        all_J.append(J_card)
        all_W.append(W_card)
        voff += M * 3

    m = copy.copy(body)
    m.verts = np.vstack(all_V).astype(np.float32)
    m.tris = np.vstack(all_T).astype(np.int32)
    m.normals = compute_vertex_normals(m.verts, m.tris).astype(np.float32)
    m.uvs = np.vstack(all_UV).astype(np.float32)
    m.joints = np.vstack(all_J).astype(np.uint16)
    m.weights = np.vstack(all_W).astype(np.float32)
    m.skeleton = sk
    if atlas_rgb is not None:
        m.texture = {"image": atlas_rgb.astype(np.float32), "factor": (1.0, 1.0, 1.0, 1.0)}
    return m, leaf_chains


HAIR_PRESETS = {
    "ronin_ponytail": {
        "description": "Swept-back samurai/ronin crown ponytail with face-framing temple wisps",
        "color_rgb": [36, 30, 28],
        "global": {
            "part_x": 0.0,
            "part_strength": 0.15,
            "gather_rel": [0.0, 0.55, -1.05],
            "tail_length": 0.34,
            "tail_count": 22,
            "tail_width": 0.036,
            "tail_wave": 0.014,
            "segments": 9,
        },
        "regions": {
            "front": {"count": 18, "length": 0.20, "lift": 0.35, "gravity": 0.15, "sweep_z": -0.95, "gather": 0.85, "width": 0.036, "card_col": 0},
            "top": {"count": 22, "length": 0.19, "lift": 0.30, "gravity": 0.10, "sweep_z": -1.0, "gather": 0.90, "width": 0.038, "card_col": 0},
            "crown": {"count": 16, "length": 0.14, "lift": 0.25, "gravity": 0.10, "sweep_z": -0.8, "gather": 0.95, "width": 0.036, "card_col": 1},
            "nape": {"count": 14, "length": 0.13, "lift": 0.25, "gravity": -0.25, "sweep_z": -0.4, "gather": 0.90, "width": 0.032, "card_col": 1},
            "left_side": {"count": 14, "length": 0.17, "lift": 0.22, "gravity": 0.10, "sweep_z": -0.95, "gather": 0.88, "width": 0.032, "card_col": 1},
            "right_side": {"count": 14, "length": 0.17, "lift": 0.22, "gravity": 0.10, "sweep_z": -0.95, "gather": 0.88, "width": 0.032, "card_col": 1},
            "left_temple": {"count": 5, "length": 0.14, "lift": 0.15, "gravity": 1.15, "sweep_z": -0.06, "wave_amp": 0.006, "width": 0.020, "card_col": 3},
            "right_temple": {"count": 5, "length": 0.14, "lift": 0.15, "gravity": 1.15, "sweep_z": -0.06, "wave_amp": 0.006, "width": 0.020, "card_col": 3},
        },
    },
    "wavy_bob": {
        "description": "Center-parted chin-length wavy bob with layered volume and soft bangs",
        "color_rgb": [62, 42, 30],
        "global": {"part_x": 0.006, "part_strength": 0.50, "segments": 9},
        "regions": {
            "front": {"count": 20, "length": 0.16, "lift": 0.28, "gravity": 1.25, "sweep_z": 0.04, "wave_amp": 0.007, "wave_freq": 1.3, "width": 0.032, "card_col": 2},
            "top": {"count": 28, "length": 0.25, "lift": 0.30, "gravity": 1.30, "sweep_z": -0.10, "wave_amp": 0.009, "wave_freq": 1.6, "width": 0.038, "card_col": 0},
            "crown": {"count": 28, "length": 0.23, "lift": 0.22, "gravity": 1.35, "sweep_z": -0.18, "wave_amp": 0.008, "wave_freq": 1.5, "width": 0.040, "card_col": 0},
            "nape": {"count": 22, "length": 0.15, "lift": 0.18, "gravity": 1.35, "sweep_z": -0.12, "wave_amp": 0.006, "wave_freq": 1.4, "width": 0.036, "card_col": 1},
            "left_side": {"count": 20, "length": 0.21, "lift": 0.20, "gravity": 1.35, "sweep_z": -0.05, "wave_amp": 0.008, "wave_freq": 1.6, "width": 0.036, "card_col": 1},
            "right_side": {"count": 20, "length": 0.21, "lift": 0.20, "gravity": 1.35, "sweep_z": -0.05, "wave_amp": 0.008, "wave_freq": 1.6, "width": 0.036, "card_col": 1},
            "left_temple": {"count": 6, "length": 0.16, "lift": 0.16, "gravity": 1.30, "sweep_z": 0.04, "wave_amp": 0.007, "width": 0.026, "card_col": 2},
            "right_temple": {"count": 6, "length": 0.16, "lift": 0.16, "gravity": 1.30, "sweep_z": 0.04, "wave_amp": 0.007, "width": 0.026, "card_col": 2},
        },
    },
    "wasteland_mohawk": {
        "description": "Shaved sides/temples with a tall swept punk crest from forehead to nape",
        "color_rgb": [28, 26, 26],
        "global": {"part_x": 0.0, "part_strength": 0.0, "segments": 8, "scalp_cap": True, "cap_max_abs_x": 0.032},
        "regions": {
            "front": {"count": 18, "max_abs_x": 0.030, "length": 0.13, "lift": 1.40, "gravity": -0.35, "sweep_z": -0.30, "wave_amp": 0.004, "width": 0.028, "card_col": 2},
            "top": {"count": 30, "max_abs_x": 0.030, "length": 0.15, "lift": 1.45, "gravity": -0.45, "sweep_z": -0.25, "wave_amp": 0.005, "width": 0.030, "card_col": 1},
            "crown": {"count": 22, "max_abs_x": 0.028, "length": 0.13, "lift": 1.35, "gravity": -0.20, "sweep_z": -0.55, "wave_amp": 0.004, "width": 0.028, "card_col": 1},
            "nape": {"count": 14, "max_abs_x": 0.026, "length": 0.10, "lift": 1.10, "gravity": 0.10, "sweep_z": -0.65, "wave_amp": 0.003, "width": 0.026, "card_col": 2},
            "left_side": {"count": 0},
            "right_side": {"count": 0},
            "left_temple": {"count": 0},
            "right_temple": {"count": 0},
        },
    },
    "long_waves": {
        "description": "Flowing shoulder-to-midback wavy hair with soft side part and layered wisps",
        "color_rgb": [48, 36, 28],
        "global": {"part_x": -0.022, "part_strength": 0.50, "segments": 10},
        "regions": {
            "front": {"count": 16, "length": 0.24, "lift": 0.48, "gravity": 0.92, "sweep_z": -0.08, "wave_amp": 0.012, "wave_freq": 1.8, "width": 0.032, "card_col": 2},
            "top": {"count": 26, "length": 0.36, "lift": 0.45, "gravity": 0.95, "sweep_z": -0.22, "wave_amp": 0.014, "wave_freq": 2.0, "width": 0.038, "card_col": 0},
            "crown": {"count": 24, "length": 0.38, "lift": 0.38, "gravity": 0.98, "sweep_z": -0.35, "wave_amp": 0.015, "wave_freq": 2.1, "width": 0.040, "card_col": 0},
            "nape": {"count": 20, "length": 0.30, "lift": 0.30, "gravity": 1.0, "sweep_z": -0.25, "wave_amp": 0.012, "wave_freq": 1.8, "width": 0.036, "card_col": 1},
            "left_side": {"count": 18, "length": 0.32, "lift": 0.35, "gravity": 0.96, "sweep_z": -0.15, "wave_amp": 0.013, "wave_freq": 1.9, "width": 0.035, "card_col": 1},
            "right_side": {"count": 18, "length": 0.32, "lift": 0.35, "gravity": 0.96, "sweep_z": -0.15, "wave_amp": 0.013, "wave_freq": 1.9, "width": 0.035, "card_col": 1},
            "left_temple": {"count": 6, "length": 0.22, "lift": 0.25, "gravity": 0.96, "sweep_z": 0.08, "wave_amp": 0.010, "wave_freq": 1.6, "width": 0.022, "card_col": 3},
            "right_temple": {"count": 6, "length": 0.22, "lift": 0.25, "gravity": 0.96, "sweep_z": 0.08, "wave_amp": 0.010, "wave_freq": 1.6, "width": 0.022, "card_col": 3},
        },
    },
    "curly_crown": {
        "description": "Voluminous coiled curls across all 8 scalp regions using Bishop-frame helices",
        "color_rgb": [32, 24, 22],
        "global": {"part_x": 0.0, "part_strength": 0.20, "segments": 10},
        "regions": {
            "front": {"count": 20, "length": 0.14, "lift": 0.75, "gravity": 0.65, "sweep_z": 0.10, "curl_amp": 0.016, "curl_freq": 3.4, "width": 0.034, "card_col": 1},
            "top": {"count": 26, "length": 0.16, "lift": 0.85, "gravity": 0.55, "sweep_z": -0.05, "curl_amp": 0.018, "curl_freq": 3.6, "width": 0.038, "card_col": 0},
            "crown": {"count": 24, "length": 0.16, "lift": 0.80, "gravity": 0.65, "sweep_z": -0.20, "curl_amp": 0.018, "curl_freq": 3.5, "width": 0.038, "card_col": 0},
            "nape": {"count": 16, "length": 0.13, "lift": 0.65, "gravity": 0.75, "sweep_z": -0.25, "curl_amp": 0.015, "curl_freq": 3.2, "width": 0.034, "card_col": 1},
            "left_side": {"count": 18, "length": 0.15, "lift": 0.70, "gravity": 0.70, "sweep_z": -0.05, "curl_amp": 0.016, "curl_freq": 3.4, "width": 0.034, "card_col": 1},
            "right_side": {"count": 18, "length": 0.15, "lift": 0.70, "gravity": 0.70, "sweep_z": -0.05, "curl_amp": 0.016, "curl_freq": 3.4, "width": 0.034, "card_col": 1},
            "left_temple": {"count": 6, "length": 0.11, "lift": 0.55, "gravity": 0.75, "sweep_z": 0.08, "curl_amp": 0.012, "curl_freq": 3.0, "width": 0.026, "card_col": 2},
            "right_temple": {"count": 6, "length": 0.11, "lift": 0.55, "gravity": 0.75, "sweep_z": 0.08, "curl_amp": 0.012, "curl_freq": 3.0, "width": 0.026, "card_col": 2},
        },
    },
    "madara_mane": {
        "description": "Sculpted 3D diamond-profile Uchiha spiky mane: open left eye, right-eye diagonal bangs, radial crown sunburst, and 5 stepped feathered back tiers",
        "color_rgb": [26, 28, 32],
        "global": {
            "part_x": 0.014,
            "part_strength": 0.68,
            "card_style": "spike3d",
            "arch_scale": 0.36,
            "segments": 9,
            "scalp_cap": True,
        },
        "regions": {
            # Clean asymmetric face reveal: left eye (+X) open, sharp framing spikes sweeping past both cheeks
            "front": {"count": 10, "length": 0.21, "length_jitter": 0.12, "lift": 0.20, "gravity": 1.38, "sweep_z": 0.05, "sweep_x": 0.62, "flare_out": 0.14, "wave_amp": 0.002, "width": 0.044, "card_col": 0},
            "top": {"count": 24, "length": 0.26, "length_jitter": 0.15, "lift": 0.34, "gravity": 1.18, "sweep_z": -0.52, "flare_out": 0.36, "wave_amp": 0.002, "width": 0.052, "card_col": 0},
            # Tier 4: Long cascading lower-back mane spikes
            "crown": {"count": 26, "length": 0.52, "length_jitter": 0.14, "lift": 0.28, "gravity": 1.42, "sweep_z": -0.42, "flare_out": 0.26, "wave_amp": 0.003, "wave_freq": 1.0, "width": 0.058, "card_col": 0},
            # Tier 5: Deep nape inner layer filling the back silhouette solid
            "nape": {"count": 20, "length": 0.46, "length_jitter": 0.12, "lift": 0.16, "gravity": 1.50, "sweep_z": -0.26, "flare_out": 0.18, "wave_amp": 0.003, "wave_freq": 1.0, "width": 0.054, "card_col": 0},
            # Bold spiky side halo framing cheeks & shoulders
            "left_side": {"count": 16, "length": 0.30, "length_jitter": 0.16, "lift": 0.30, "gravity": 1.28, "sweep_z": -0.20, "flare_out": 0.42, "wave_amp": 0.002, "width": 0.050, "card_col": 0},
            "right_side": {"count": 16, "length": 0.30, "length_jitter": 0.16, "lift": 0.30, "gravity": 1.28, "sweep_z": -0.20, "flare_out": 0.42, "wave_amp": 0.002, "width": 0.050, "card_col": 0},
            "left_temple": {"count": 5, "length": 0.23, "length_jitter": 0.10, "lift": 0.14, "gravity": 1.45, "sweep_z": 0.06, "sweep_x": 0.28, "flare_out": 0.08, "wave_amp": 0.002, "width": 0.034, "card_col": 0},
            "right_temple": {"count": 7, "length": 0.24, "length_jitter": 0.10, "lift": 0.14, "gravity": 1.45, "sweep_z": 0.08, "sweep_x": 0.06, "flare_out": 0.08, "wave_amp": 0.002, "width": 0.038, "card_col": 0},
        },
        "extra_layers": [
            # Seamless crown overlap (seals top hairline behind the open V-part)
            {"region": "front", "count": 12, "length": 0.22, "length_jitter": 0.12, "lift": 0.26, "gravity": 1.15, "sweep_z": -0.80, "flare_out": 0.18, "wave_amp": 0.002, "width": 0.050, "card_col": 0},
            # 4 signature diagonal right-eye bangs (draping over right eye -X while keeping left eye +X 100% clear)
            {"region": "front", "count": 5, "max_abs_x": 0.028, "length": 0.19, "length_jitter": 0.14, "lift": 0.16, "gravity": 1.42, "sweep_z": 0.10, "abs_sweep_x": -0.34, "flare_out": 0.04, "wave_amp": 0.002, "width": 0.036, "card_col": 0},
            # Tier 1: Iconic radial crown sunburst spikes (bold upturned anime silhouette)
            {"region": "top", "count": 14, "length": 0.15, "length_jitter": 0.18, "lift": 1.42, "gravity": -0.08, "sweep_z": -0.35, "flare_out": 0.55, "wave_amp": 0.001, "width": 0.042, "card_col": 0},
            # Tier 2: Upper-back stepped feather spikes
            {"region": "crown", "count": 14, "length": 0.21, "length_jitter": 0.16, "lift": 0.92, "gravity": 0.35, "sweep_z": -0.70, "flare_out": 0.58, "wave_amp": 0.002, "width": 0.048, "card_col": 0},
            # Tier 3: Mid-back stepped feather spikes
            {"region": "crown", "count": 16, "length": 0.36, "length_jitter": 0.16, "lift": 0.42, "gravity": 1.12, "sweep_z": -0.62, "flare_out": 0.48, "wave_amp": 0.002, "width": 0.054, "card_col": 0},
            # Upper-side flaring anime cheek spikes
            {"region": "left_side", "count": 8, "length": 0.21, "length_jitter": 0.16, "lift": 0.48, "gravity": 0.98, "sweep_z": -0.22, "flare_out": 0.62, "wave_amp": 0.002, "width": 0.044, "card_col": 0},
            {"region": "right_side", "count": 8, "length": 0.21, "length_jitter": 0.16, "lift": 0.48, "gravity": 0.98, "sweep_z": -0.22, "flare_out": 0.62, "wave_amp": 0.002, "width": 0.044, "card_col": 0},
        ],
    },
}


def render_hair_preview(body, hair_model, scalp, out_png, title=""):
    """Render a crisp 3-angle close-up (Front 3/4, Side Profile, Back 3/4) of the head + hair."""
    from PIL import Image, ImageDraw
    from . import render

    # Auto-fit upper-body crop & camera distance so long hairstyles (e.g. Madara mane) fit completely
    hair_y_min = float(hair_model.verts[:, 1].min())
    y_cut = min(scalp["y_bot"] - 0.24, hair_y_min - 0.10)
    b_keep = np.all(body.verts[body.tris, 1] >= y_cut, axis=1)
    b_tris = body.tris[b_keep].astype(np.int32)

    hair_tex = hair_model.texture["image"]
    H, W = hair_tex.shape[:2]
    comb_tex = np.empty((H, W * 2, 3), dtype=np.float32)
    comb_tex[:, :W] = np.array([0.78, 0.63, 0.52], dtype=np.float32)
    comb_tex[:, W:] = hair_tex

    vis = copy.copy(body)
    voff = len(body.verts)
    vis.verts = np.vstack([body.verts, hair_model.verts]).astype(np.float32)
    vis.tris = np.vstack([b_tris, hair_model.tris + voff]).astype(np.int32)
    vis.normals = compute_vertex_normals(vis.verts, vis.tris).astype(np.float32)

    uv_b = np.full((len(body.verts), 2), [0.25, 0.5], dtype=np.float32)
    uv_h = hair_model.uvs.copy().astype(np.float32)
    uv_h[:, 0] = 0.5 + 0.5 * np.clip(uv_h[:, 0], 0.0, 1.0)
    vis.uvs = np.vstack([uv_b, uv_h])
    vis.texture = {"image": comb_tex, "factor": (1.0, 1.0, 1.0, 1.0)}

    hair_h = max(0.32, float(hair_model.verts[:, 1].max()) - hair_y_min)
    centre = scalp["skull_center"].copy()
    centre[1] = 0.5 * (float(hair_model.verts[:, 1].max()) + min(scalp["y_bot"] - 0.05, hair_y_min))
    dist = max(0.82, 1.95 * hair_h)
    views = [("Front 3/4", 32.0, 8.0), ("Side Profile", 92.0, 6.0), ("Back 3/4", 152.0, 10.0)]
    panels = []
    for label, yaw, pitch in views:
        cam = render.Camera(centre, yaw_deg=yaw, pitch_deg=pitch, dist=dist, fov_deg=34.0, size=(360, 420))
        im = render.Renderer(vis, cam).frame(vis.verts, ground_y=y_cut - 0.15, shadow=False, grid=False)
        dr = ImageDraw.Draw(im)
        dr.rectangle([8, 8, 250, 32], fill=(20, 20, 24))
        dr.text((14, 14), f"{title} | {label}" if title else label, fill=(245, 240, 220))
        panels.append(im)

    out = Image.new("RGB", (sum(p.width for p in panels), panels[0].height))
    x = 0
    for p in panels:
        out.paste(p, (x, 0))
        x += p.width
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    out.save(out_png)


def generate_hair(
    out_path,
    preset="ronin_ponytail",
    race="human_male",
    recipe_path=None,
    color_rgb=None,
    kenshi_dir=None,
    seed=42,
    preview_png=None,
):
    """End-to-end 8-region HairGPT-style Kenshi hair card generator.
    Outputs: .glb hair card mesh, _atlas.png (RGBA), _normal.png, .hair.json (recipe + LEAF hints),
    and optional 3-angle close-up preview PNG."""
    if preset not in HAIR_PRESETS and recipe_path is None:
        raise ValueError(f"Unknown preset {preset!r}. Choose from: {', '.join(sorted(HAIR_PRESETS))}")

    recipe = copy.deepcopy(HAIR_PRESETS.get(preset, HAIR_PRESETS["ronin_ponytail"]))
    if recipe_path:
        with open(recipe_path, "r", encoding="utf-8") as f:
            ov = json.load(f)
        if "global" in ov:
            recipe.setdefault("global", {}).update(ov["global"])
        if "regions" in ov:
            for rk, rv in ov["regions"].items():
                recipe.setdefault("regions", {}).setdefault(rk, {}).update(rv)
        if "color_rgb" in ov:
            recipe["color_rgb"] = ov["color_rgb"]

    rgb = color_rgb if color_rgb is not None else tuple(recipe.get("color_rgb", [42, 34, 30]))

    bm_path, bs_path = resolve_race_paths(race=race, kenshi_dir=kenshi_dir)
    body = _load_model(bm_path, bs_path)
    scalp = extract_scalp_regions(body)

    strands = grow_guide_strands(scalp, recipe, seed=seed)
    stem = os.path.splitext(out_path)[0]
    atlas_png = stem + "_atlas.png"
    normal_png = stem + "_normal.png"
    albedo, _ = generate_hair_card_atlas(atlas_png, normal_png, size=512, base_rgb=rgb, seed=seed)

    gcfg = recipe.get("global", {})
    hair_m, leaf_chains = strands_to_hair_cards(
        strands, body, scalp, atlas_rgb=albedo,
        scalp_cap=bool(gcfg.get("scalp_cap", True)),
        cap_max_abs_x=gcfg.get("cap_max_abs_x"),
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    gltf.write_glb(out_path, hair_m, [])

    reg_counts = {}
    for st in strands:
        reg_counts[st["region"]] = reg_counts.get(st["region"], 0) + 1

    meta = {
        "preset": preset,
        "race": race,
        "seed": int(seed),
        "strands": len(strands),
        "verts": int(len(hair_m.verts)),
        "tris": int(len(hair_m.tris)),
        "region_strand_counts": reg_counts,
        "atlas_png": atlas_png,
        "normal_png": normal_png,
        "leaf_physics_chains": len(leaf_chains),
        "out": out_path,
    }
    meta_path = stem + ".hair.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    if preview_png:
        render_hair_preview(body, hair_m, scalp, preview_png, title=f"{preset} ({race})")
        meta["preview_png"] = preview_png

    return hair_m, meta
