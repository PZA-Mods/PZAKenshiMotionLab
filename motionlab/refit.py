"""LoBoFit: Pure-NumPy/SciPy Garment Refitting via Local Bone Mapping Blending.

Implements the geometric pipeline of Zhang et al., "LoBoFit: Flexible Garment Refitting via
Local Bone Mapping Blending" (SIGGRAPH 2026, arXiv:2605.07450) for Kenshi Bip01 skeletons
and Ogre .mesh / glTF .glb garments:
  1. Hierarchical orthonormal local bone frames [b_x, b_y, b_z] via Gram-Schmidt propagation.
  2. LoBoMap Blending initialization: encode vertices in source bone-local frames P_b(g),
     decode through corresponding target bones P_bt^{-1} matched by Bip01 bone name, and blend.
  3. Alternating sparse Laplacian + signed-distance collision & tightness optimization
     (supports single-layer and multi-layer coat-over-armour refitting).
  4. Target skeleton Bip01 skin weight transfer and smooth normal recomputation.

Author: PZA. Licence: GPLv3 or later.
"""
import copy
import json
import os
import numpy as np

from . import gltf, mathx as mx
from .auto import resolve_race_paths
from .ogre import load as ogre_load


def _nearest_indices(Q, P, chunk=512):
    """Pure-NumPy chunked exact nearest-neighbor index lookup (zero scipy dependency)."""
    Q64 = np.asarray(Q, dtype=np.float64)
    P64 = np.asarray(P, dtype=np.float64)
    P_sq = np.einsum("ij,ij->i", P64, P64)[None, :]
    out = np.empty(len(Q64), dtype=np.int32)
    for s in range(0, len(Q64), chunk):
        q = Q64[s:s + chunk]
        q_sq = np.einsum("ij,ij->i", q, q)[:, None]
        d2 = q_sq + P_sq - 2.0 * (q @ P64.T)
        out[s:s + chunk] = np.argmin(d2, axis=1)
    return out


def _unit(v, fallback=None):
    n = float(np.linalg.norm(v))
    if n > 1e-8:
        return v / n
    return np.array([1.0, 0.0, 0.0] if fallback is None else fallback, dtype=np.float64)


def build_local_bone_frames(sk):
    """Construct hierarchical orthonormal local bone frames (origin, R=[bx,by,bz], length)
    for every bone in Skeleton sk (LoBoFit Section 4).

    Returns dict[bone_name -> (origin (3,), R (3,3) cols=[bx,by,bz], length float)].
    """
    n = len(sk.names)
    W = sk.world_rest()
    origins = np.array([W[i][:3, 3] for i in range(n)], dtype=np.float64)
    children = [[] for _ in range(n)]
    for i in range(n):
        p = sk.parents[i]
        if p >= 0:
            children[p].append(i)

    frames = {}
    frames_by_idx = {}
    for i in range(n):
        bo = origins[i]
        p = sk.parents[i]
        # Determine bone direction vector b_vec
        if children[i]:
            tail = np.mean([origins[c] for c in children[i]], axis=0)
            b_vec = tail - bo
            if float(np.linalg.norm(b_vec)) < 1e-5:
                # Fallback to first non-coincident child
                for c in children[i]:
                    cand = origins[c] - bo
                    if float(np.linalg.norm(cand)) > 1e-5:
                        b_vec = cand
                        break
        elif p >= 0:
            b_vec = bo - origins[p]
        else:
            b_vec = np.array([0.0, 0.1, 0.0], dtype=np.float64)

        lb = float(np.linalg.norm(b_vec))
        if lb < 1e-5:
            # Degenerate zero-length bone: use world rest +Y and small reference length
            bz = _unit(W[i][:3, 1], [0.0, 1.0, 0.0])
            lb = 0.08
        else:
            bz = b_vec / lb
            lb = max(lb, 0.04)

        if p >= 0 and p in frames_by_idx:
            _, Rp, _ = frames_by_idx[p]
            bx_p, bz_p = Rp[:, 0], Rp[:, 2]
            tilde = bx_p - float(np.dot(bx_p, bz)) * bz
            if float(np.linalg.norm(tilde)) < 1e-6:
                sgn = 1.0 if float(np.dot(-bx_p, bz)) >= 0.0 else -1.0
                bx = _unit(sgn * bz_p - float(np.dot(sgn * bz_p, bz)) * bz, [1.0, 0.0, 0.0])
            else:
                bx = tilde / float(np.linalg.norm(tilde))
        else:
            # Root bone: orthogonalize +X against bz
            ref_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            if abs(float(np.dot(ref_x, bz))) > 0.95:
                ref_x = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            bx = _unit(ref_x - float(np.dot(ref_x, bz)) * bz)

        by = _unit(np.cross(bz, bx))
        bx = _unit(np.cross(by, bz))
        R = np.column_stack([bx, by, bz])
        frames[sk.names[i]] = (bo, R, lb)
        frames_by_idx[i] = (bo, R, lb)
    return frames


def resolve_garment_weights(garment, src_body, sk_src):
    """Return normalized (joints (V,K), weights (V,K)) in sk_src index space.
    Uses garment's own skin weights when present, else inherits from nearest src_body vertex."""
    V = len(garment.verts)
    if (garment.joints is not None and garment.weights is not None
            and len(garment.joints) == V and float(np.sum(garment.weights)) > 1e-3):
        j = np.asarray(garment.joints, dtype=np.int32).copy()
        w = np.asarray(garment.weights, dtype=np.float64).copy()
    else:
        nn = _nearest_indices(garment.verts, src_body.verts)
        j = np.asarray(src_body.joints[nn], dtype=np.int32).copy()
        w = np.asarray(src_body.weights[nn], dtype=np.float64).copy()

    n_bones = len(sk_src.names)
    j = np.clip(j, 0, n_bones - 1)
    w = np.maximum(w, 0.0)
    s = np.sum(w, axis=1, keepdims=True)
    zero = (s[:, 0] < 1e-8)
    if np.any(zero):
        w[zero, 0] = 1.0
        s = np.sum(w, axis=1, keepdims=True)
    w /= s
    return j, w


def _match_bone_name(bname, sk_src, tgt_frames):
    """Match source bone name to target frame; walk up parent chain if absent (e.g. Bip01 Jaw)."""
    if bname in tgt_frames:
        return bname
    if bname in sk_src.names:
        idx = sk_src.names.index(bname)
        while idx >= 0:
            cand = sk_src.names[idx]
            if cand in tgt_frames:
                return cand
            idx = sk_src.parents[idx]
    return next(iter(tgt_frames.keys()))


def lobomap_transfer(V_src, src_frames, tgt_frames, sk_src, joints, weights):
    """LoBoFit Section 5.1: Encode V_src into source bone-local frames P_bs(g),
    decode via target inverse maps P_bt^{-1}, and linearly blend by skinning weights."""
    V = np.asarray(V_src, dtype=np.float64)
    N, K = joints.shape
    out = np.zeros_like(V)
    matched = [_match_bone_name(name, sk_src, tgt_frames) for name in sk_src.names]

    for k in range(K):
        wk = weights[:, k]
        active = wk > 1e-6
        if not np.any(active):
            continue
        jk = joints[:, k]
        for bi in np.unique(jk[active]):
            mask = active & (jk == bi)
            s_name = sk_src.names[bi]
            t_name = matched[bi]
            os_, Rs, ls = src_frames[s_name]
            ot, Rt, lt = tgt_frames[t_name]
            # Local coordinates: (1 / l_s) * R_s^T (g - o_s)
            local = ((V[mask] - os_) @ Rs) / ls
            # Inverse decode on target bone: o_t + l_t * (local @ R_t^T)
            decoded = ot + (local * lt) @ Rt.T
            out[mask] += wk[mask, None] * decoded
    return out


def compute_vertex_normals(V, tris):
    """Area-weighted smooth vertex normals."""
    V64 = np.asarray(V, dtype=np.float64)
    T = np.asarray(tris, dtype=np.int32)
    v0, v1, v2 = V64[T[:, 0]], V64[T[:, 1]], V64[T[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    N = np.zeros_like(V64)
    np.add.at(N, T[:, 0], fn)
    np.add.at(N, T[:, 1], fn)
    np.add.at(N, T[:, 2], fn)
    lens = np.linalg.norm(N, axis=1, keepdims=True)
    return N / np.maximum(lens, 1e-12)


def build_laplacian(V, tris):
    """Build pure-NumPy edge-list cotangent-weighted row-normalized Laplacian operator (rows, cols, weights, N)."""
    V64 = np.asarray(V, dtype=np.float64)
    T = np.asarray(tris, dtype=np.int32)
    N = len(V64)
    i0, i1, i2 = T[:, 0], T[:, 1], T[:, 2]

    def _cot(u, v):
        c = np.einsum("ij,ij->i", u, v)
        s = np.linalg.norm(np.cross(u, v), axis=1)
        return np.clip(c / np.maximum(s, 1e-8), 0.05, 10.0)

    c0 = 0.5 * _cot(V64[i1] - V64[i0], V64[i2] - V64[i0])
    c1 = 0.5 * _cot(V64[i2] - V64[i1], V64[i0] - V64[i1])
    c2 = 0.5 * _cot(V64[i0] - V64[i2], V64[i1] - V64[i2])

    rows = np.concatenate([i1, i2, i2, i0, i0, i1])
    cols = np.concatenate([i2, i1, i0, i2, i1, i0])
    vals = np.concatenate([c0, c0, c1, c1, c2, c2])
    deg = np.zeros(N, dtype=np.float64)
    np.add.at(deg, rows, vals)
    norm_vals = vals / np.maximum(deg[rows], 1e-8)
    return rows, cols, norm_vals, N


def _lap_apply(L_op, X):
    """Compute (L X)_i = sum_j w_ij (X_j - X_i) in pure NumPy."""
    rows, cols, vals, N = L_op
    out = -X.copy()
    np.add.at(out, rows, vals[:, None] * X[cols])
    return out


def _lap_transpose_apply(L_op, X):
    """Compute (L^T X) in pure NumPy."""
    rows, cols, vals, N = L_op
    out = -X.copy()
    np.add.at(out, cols, vals[:, None] * X[rows])
    return out


def _cg_solve(matvec, rhs, x0, max_iters=45, tol=1e-5):
    """Pure-NumPy Conjugate Gradient solver for SPD systems A X = B (X, B shape (N, 3))."""
    x = x0.copy()
    r = rhs - matvec(x)
    p = r.copy()
    rs_old = float(np.sum(r * r))
    if rs_old < tol * tol:
        return x
    for _ in range(max_iters):
        Ap = matvec(p)
        denom = float(np.sum(p * Ap))
        if denom < 1e-18:
            break
        alpha = rs_old / denom
        x += alpha * p
        r -= alpha * Ap
        rs_new = float(np.sum(r * r))
        if rs_new < tol * tol:
            break
        p = r + (rs_new / max(rs_old, 1e-18)) * p
        rs_old = rs_new
    return x


def signed_clearance(V_g, V_col, N_col, tree=None):
    """Signed distance d = n_a . (g - a) from garment vertices to nearest collider surface point."""
    nn = _nearest_indices(V_g, V_col)
    a = V_col[nn]
    na = N_col[nn]
    d = np.einsum("ij,ij->i", V_g - a, na)
    return d, a, na


def _outer_collider_hull(uV, uN, body_V, body_N):
    """Filter double-walled under-layer garments to their outward-facing shell relative to the body."""
    nn = _nearest_indices(uV, body_V)
    b_out = body_N[nn]
    rad = uV - body_V[nn]
    rad_len = np.linalg.norm(rad, axis=1, keepdims=True)
    out_dir = np.where(rad_len > 1e-3, rad / np.maximum(rad_len, 1e-8), b_out)
    ref_dir = 0.5 * b_out + 0.5 * out_dir
    dots = np.einsum("ij,ij->i", uN, ref_dir)
    keep = dots > 0.05
    if int(np.sum(keep)) < max(16, len(uV) // 10):
        return uV, np.where((dots < 0)[:, None], -uN, uN)
    return uV[keep], uN[keep]


def signed_clearance_layers(V_g, layers, layer_radius=0.12):
    """Per-layer signed clearance across [body, under_layer_1, ...], selecting the most-violating
    (minimum signed clearance) layer per vertex. Partial-body under-layers only activate within
    `layer_radius` so a chestplate never pulls a knee-level skirt."""
    d, a, na = signed_clearance(V_g, layers[0][0], layers[0][1])
    for uV, uN in layers[1:]:
        du, au, nau = signed_clearance(V_g, uV, uN)
        dist_u = np.linalg.norm(V_g - au, axis=1)
        active = (dist_u < layer_radius) & (du < d)
        if np.any(active):
            d = np.where(active, du, d)
            a = np.where(active[:, None], au, a)
            na = np.where(active[:, None], nau, na)
    return d, a, na


def planar_dat_project(V_prev, V_cand, V_col, N_col, tree, eps, layers=None):
    """Planar-DAT (Divide and Project, Chen et al. / NVIDIA SIGGRAPH 2026):
    Solver-agnostic penetration-free step truncation. Truncates ONLY the normal
    displacement toward the collider half-space (a, n_a) while leaving tangential
    sliding dV_t completely unconstrained so folds and wrinkles never deadlock or flatten."""
    if layers is not None and len(layers) > 1:
        d_cand, a, na = signed_clearance_layers(V_cand, layers)
    else:
        d_cand, a, na = signed_clearance(V_cand, V_col, N_col)
    viol = d_cand < eps
    if not np.any(viol):
        return V_cand, 0
    V_out = V_cand.copy()
    dV = V_cand[viol] - V_prev[viol]
    na_v = na[viol]
    dV_n_scalar = np.einsum("ij,ij->i", dV, na_v)
    dV_t = dV - dV_n_scalar[:, None] * na_v
    V_slide = V_prev[viol] + dV_t
    d_slide = np.einsum("ij,ij->i", V_slide - a[viol], na_v)
    V_out[viol] = V_slide + (eps - d_slide)[:, None] * na_v
    return V_out, int(np.sum(viol))


def optimize_lobofit(
    V_init,
    V_src,
    tris,
    src_body_V,
    src_body_N,
    tgt_col_V,
    tgt_col_N,
    eps=0.008,
    n_iters=10,
    w_sep=30.0,
    w_tight=2.0,
    w_lap=6.0,
    w_reg=0.25,
    tight_band=0.045,
    collider_layers=None,
):
    """Alternating pure-NumPy CG Laplacian + collision & fit-style tightness optimization (LoBoFit Section 5.3)
    coupled with Planar-DAT penetration-free normal-only step truncation (SIGGRAPH 2026)."""
    N = len(V_init)
    L_op = build_laplacian(V_src, tris)
    layers = collider_layers if collider_layers is not None else [(tgt_col_V, tgt_col_N)]

    def _clear(V_q):
        return signed_clearance_layers(V_q, layers) if len(layers) > 1 else signed_clearance(V_q, tgt_col_V, tgt_col_N)

    # Source garment-to-body signed distances (for fit-style tightness preservation on tight regions)
    d_src, _, _ = signed_clearance(V_src, src_body_V, src_body_N)
    tight_mask = (d_src >= -0.01) & (d_src <= tight_band)

    # Target Laplacian differential coordinates (scale-normalized from V_init so folds/wrinkles are preserved)
    delta_src = _lap_apply(L_op, V_src)
    delta_init = _lap_apply(L_op, V_init)
    scale = float(np.linalg.norm(delta_init) / max(np.linalg.norm(delta_src), 1e-8))
    delta_target = 0.65 * delta_init + 0.35 * (delta_src * scale)

    d0, _, _ = _clear(V_init)
    pen_before = int(np.sum(d0 < eps))
    worst_before = float(np.min(d0)) if len(d0) else 0.0

    V = V_init.copy()
    rhs_base = w_lap * _lap_transpose_apply(L_op, delta_target) + w_reg * V_init
    dat_clamps_total = 0

    for it in range(n_iters):
        d, a, na = _clear(V)
        w_c = np.zeros(N, dtype=np.float64)
        V_c = V.copy()

        pen = d < eps
        if np.any(pen):
            stiff = w_sep * (1.0 + 0.35 * it)
            w_c[pen] += stiff
            V_c[pen] = V[pen] + (eps - d[pen])[:, None] * na[pen]

        tight = tight_mask & (~pen) & (d > np.maximum(d_src, eps) + 0.012)
        if np.any(tight):
            desired = np.maximum(d_src[tight], eps)
            w_c[tight] += w_tight
            V_c[tight] = V[tight] + (desired - d[tight])[:, None] * na[tight]

        def _matvec(X, wc=w_c):
            return w_lap * _lap_transpose_apply(L_op, _lap_apply(L_op, X)) + (w_reg + wc)[:, None] * X

        rhs = rhs_base + w_c[:, None] * V_c
        V_cand = _cg_solve(_matvec, rhs, V, max_iters=45, tol=1e-5)
        V, n_clamped = planar_dat_project(V, V_cand, tgt_col_V, tgt_col_N, None, eps, layers=layers)
        dat_clamps_total += n_clamped

    # Final multi-pass Planar-DAT crease sweep (handles curved armpit/collar/pauldron corners cleanly)
    for _ in range(8):
        V_new, n_c = planar_dat_project(V, V, tgt_col_V, tgt_col_N, None, eps, layers=layers)
        dat_clamps_total += n_c
        V = V_new
        if n_c == 0:
            break

    d_end, _, _ = _clear(V)
    lap_drift = float(np.mean(np.linalg.norm(_lap_apply(L_op, V) - delta_init, axis=1)))
    return V, {
        "verts": int(N),
        "eps_m": float(eps),
        "pen_verts_before": pen_before,
        "pen_verts_after": int(np.sum(d_end < eps - 1e-4)),
        "worst_clearance_before_m": round(worst_before, 5),
        "worst_clearance_after_m": round(float(np.min(d_end)) if len(d_end) else 0.0, 5),
        "mean_clearance_after_m": round(float(np.mean(d_end)) if len(d_end) else 0.0, 5),
        "laplacian_drift_mm": round(lap_drift * 1000.0, 3),
        "planar_dat_clamps": int(dat_clamps_total),
    }


def transfer_skin_weights(garment, tgt_body, sk_src, sk_tgt, src_joints, src_weights):
    """Remap garment skin weights to target skeleton bone indices (matched by Bip01 name)."""
    tgt_idx = {name: i for i, name in enumerate(sk_tgt.names)}
    N, K = src_joints.shape
    new_j = np.zeros((N, K), dtype=np.int32)
    new_w = src_weights.astype(np.float32).copy()

    for bi, sname in enumerate(sk_src.names):
        t_bi = tgt_idx.get(sname, -1)
        if t_bi < 0:
            p = sk_src.parents[bi]
            while p >= 0 and t_bi < 0:
                t_bi = tgt_idx.get(sk_src.names[p], -1)
                p = sk_src.parents[p]
        if t_bi < 0:
            t_bi = 0
        new_j[src_joints == bi] = t_bi
    return new_j, new_w


def _load_model(mesh_path, skel_path=None):
    if mesh_path.lower().endswith(".mesh"):
        return ogre_load.load_mesh(mesh_path, skel_path)
    return gltf.load_glb(mesh_path)


def refit_garment(
    garment_path,
    out_path,
    src_race="human_male",
    tgt_race="shek_male",
    src_mesh=None,
    src_skel=None,
    tgt_mesh=None,
    tgt_skel=None,
    under_layers=(),
    kenshi_dir=None,
    eps_m=0.008,
    iters=10,
    preview_png=None,
):
    """End-to-end LoBoFit garment refitting from a source Kenshi body/race to a target Kenshi body/race."""
    sm_path, ss_path = resolve_race_paths(race=src_race, mesh=src_mesh, skeleton=src_skel, kenshi_dir=kenshi_dir)
    tm_path, ts_path = resolve_race_paths(race=tgt_race, mesh=tgt_mesh, skeleton=tgt_skel, kenshi_dir=kenshi_dir)

    src_body = _load_model(sm_path, ss_path)
    tgt_body = _load_model(tm_path, ts_path)
    garment = _load_model(garment_path, ss_path)
    if src_body.skeleton is None or tgt_body.skeleton is None:
        raise ValueError("Source and target bodies must have skeletons.")

    sk_src, sk_tgt = src_body.skeleton, tgt_body.skeleton
    src_frames = build_local_bone_frames(sk_src)
    tgt_frames = build_local_bone_frames(sk_tgt)

    src_j, src_w = resolve_garment_weights(garment, src_body, sk_src)
    V_src = np.asarray(garment.verts, dtype=np.float64)
    V_init = lobomap_transfer(V_src, src_frames, tgt_frames, sk_src, src_j, src_w)

    # Assemble target collider (target body + any already-refitted inner garment layers)
    src_bV = np.asarray(src_body.verts, dtype=np.float64)
    src_bN = compute_vertex_normals(src_bV, src_body.tris)

    tgt_bV = np.asarray(tgt_body.verts, dtype=np.float64)
    tgt_bN = compute_vertex_normals(tgt_bV, tgt_body.tris)
    collider_layers = [(tgt_bV, tgt_bN)]
    under_models = []
    for ul_path in under_layers:
        ul = _load_model(ul_path, ts_path)
        under_models.append(ul)
        uV = np.asarray(ul.verts, dtype=np.float64)
        uN = compute_vertex_normals(uV, ul.tris)
        collider_layers.append(_outer_collider_hull(uV, uN, tgt_bV, tgt_bN))

    V_opt, metrics = optimize_lobofit(
        V_init, V_src, garment.tris,
        src_bV, src_bN, tgt_bV, tgt_bN,
        eps=eps_m, n_iters=iters,
        collider_layers=collider_layers,
    )

    out_m = copy.copy(garment)
    out_m.verts = V_opt.astype(np.float32)
    out_m.normals = compute_vertex_normals(V_opt, garment.tris).astype(np.float32)
    out_m.skeleton = sk_tgt
    out_m.joints, out_m.weights = transfer_skin_weights(garment, tgt_body, sk_src, sk_tgt, src_j, src_w)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    gltf.write_glb(out_path, out_m, [])

    report = {
        "garment": os.path.basename(garment_path),
        "src_race": src_race if not src_mesh else os.path.basename(src_mesh),
        "tgt_race": tgt_race if not tgt_mesh else os.path.basename(tgt_mesh),
        "under_layers": [os.path.basename(p) for p in under_layers],
        "metrics": metrics,
        "out": out_path,
    }
    rep_path = os.path.splitext(out_path)[0] + ".refit.json"
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    if preview_png:
        _render_refit_preview(src_body, garment, tgt_body, out_m, preview_png,
                              f"Source ({report['src_race']})", f"LoBoFit -> {report['tgt_race']}",
                              tgt_under=under_models)
        report["preview_png"] = preview_png
    return out_m, report


def _combine_vis(body, garment, under_layers=()):
    """Combine body + optional under-layers + outer garment with distinct tones for preview."""
    m = copy.copy(body)
    verts = [body.verts]
    norms = [compute_vertex_normals(body.verts, body.tris).astype(np.float32)]
    tris = [body.tris.astype(np.int32)]
    uvs = [np.full((len(body.verts), 2), [1.0 / 6.0, 0.5], dtype=np.float32)]
    voff = len(body.verts)
    for ul in under_layers:
        verts.append(ul.verts)
        norms.append(compute_vertex_normals(ul.verts, ul.tris).astype(np.float32))
        tris.append((ul.tris + voff).astype(np.int32))
        uvs.append(np.full((len(ul.verts), 2), [3.0 / 6.0, 0.5], dtype=np.float32))
        voff += len(ul.verts)
    verts.append(garment.verts)
    norms.append(compute_vertex_normals(garment.verts, garment.tris).astype(np.float32))
    tris.append((garment.tris + voff).astype(np.int32))
    uvs.append(np.full((len(garment.verts), 2), [5.0 / 6.0, 0.5], dtype=np.float32))
    m.verts = np.vstack(verts).astype(np.float32)
    m.normals = np.vstack(norms)
    m.tris = np.vstack(tris)
    m.uvs = np.vstack(uvs)
    # 3x1 float32 RGB texture: warm body clay | bronze/steel armour | slate indigo cloak
    tex = np.array([[[0.78, 0.62, 0.50], [0.58, 0.48, 0.36], [0.24, 0.35, 0.52]]], dtype=np.float32)
    m.texture = {"image": tex, "factor": (1.0, 1.0, 1.0, 1.0)}
    return m


def _render_refit_preview(src_body, src_garm, tgt_body, tgt_garm, out_png, label_l, label_r, tgt_under=()):
    from PIL import Image, ImageDraw
    from . import render

    def _shot(body, garm, label, under=()):
        vis = _combine_vis(body, garm, under_layers=under)
        lo = vis.verts.min(axis=0)
        hi = vis.verts.max(axis=0)
        centre = np.array([0.0, 0.5 * float(hi[1] + lo[1]), 0.0])
        dist = max(1.45 * float(np.linalg.norm(hi - lo)), 2.3 * float(hi[1] - lo[1]))
        cam = render.Camera(centre, yaw_deg=28.0, pitch_deg=12.0, dist=dist, size=(480, 560))
        im = render.Renderer(vis, cam).frame(vis.verts, ground_y=float(lo[1]))
        dr = ImageDraw.Draw(im)
        dr.rectangle([8, 8, 360, 34], fill=(18, 18, 22))
        dr.text((16, 15), label, fill=(245, 240, 220))
        return im

    im_l = _shot(src_body, src_garm, label_l)
    im_r = _shot(tgt_body, tgt_garm, label_r, under=tgt_under)
    out = Image.new("RGB", (im_l.width + im_r.width, im_l.height))
    out.paste(im_l, (0, 0))
    out.paste(im_r, (im_l.width, 0))
    out.save(out_png)
