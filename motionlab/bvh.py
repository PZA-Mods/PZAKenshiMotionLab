# PZA's Kenshi Motion Lab - Pure-Python/NumPy BVH parser & skeleton-only .glb converter.
# Supports Bandai-Namco-Research-Motiondataset, 100STYLE, CMU, Rokoko, and any standard BVH.
# Author: PZA. GPLv3.
import os
import numpy as np

from . import bake, gltf, mathx as mx, model as ml_model


def _euler_to_quat_batch(angles_deg, order):
    """Convert (T, 3) intrinsic Euler angles in degrees with axis order (e.g. 'ZXY')
    to (T, 4) unit xyzw quaternions: Q = q(order[0]) * q(order[1]) * q(order[2])."""
    T = len(angles_deg)
    rad = np.radians(angles_deg)
    q = np.zeros((T, 4), dtype=np.float64)
    q[:, 3] = 1.0
    for k, ax in enumerate(order):
        half = 0.5 * rad[:, k]
        s = np.sin(half)
        c = np.cos(half)
        qi = np.zeros((T, 4), dtype=np.float64)
        qi[:, 3] = c
        if ax == "X":
            qi[:, 0] = s
        elif ax == "Y":
            qi[:, 1] = s
        elif ax == "Z":
            qi[:, 2] = s
        else:
            raise ValueError(f"Unsupported BVH rotation axis: {ax!r}")
        # Vectorized xyzw quaternion multiply: q = q * qi
        ax0, ay0, az0, aw0 = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        bx0, by0, bz0, bw0 = qi[:, 0], qi[:, 1], qi[:, 2], qi[:, 3]
        q = np.stack([
            aw0 * bx0 + ax0 * bw0 + ay0 * bz0 - az0 * by0,
            aw0 * by0 - ax0 * bz0 + ay0 * bw0 + az0 * bx0,
            aw0 * bz0 + ax0 * by0 - ay0 * bx0 + az0 * bw0,
            aw0 * bw0 - ax0 * bx0 - ay0 * by0 - az0 * bz0,
        ], axis=1)
    # Normalize & enforce sign continuity along time so SLERP never flips
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    for fi in range(1, T):
        if float(np.dot(q[fi - 1], q[fi])) < 0.0:
            q[fi] = -q[fi]
    return q


def parse_bvh(path):
    """Parse a BVH file into (names, parents, offsets, channels, frame_time, data).
    - names: list[str] of joint names (excluding End Sites)
    - parents: list[int] (-1 for root)
    - offsets: (N, 3) float64 raw offsets
    - channels: list[list[str]] per joint
    - frame_time: float seconds per frame
    - data: (T, C) float64 channel matrix
    """
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    names = []
    parents = []
    offsets = []
    channels = []
    stack = []
    in_end_site = False
    motion_idx = -1

    for li, raw in enumerate(lines):
        s = raw.strip()
        if not s:
            continue
        toks = s.split()
        head = toks[0].upper()
        if head == "MOTION":
            motion_idx = li
            break
        if head in ("ROOT", "JOINT"):
            jname = toks[1] if len(toks) > 1 else f"joint_{len(names)}"
            parent = stack[-1] if stack else -1
            idx = len(names)
            names.append(jname)
            parents.append(parent)
            offsets.append([0.0, 0.0, 0.0])
            channels.append([])
            stack.append(idx)
            in_end_site = False
        elif head == "END" and len(toks) > 1 and toks[1].upper() == "SITE":
            stack.append(-2)  # sentinel for End Site
            in_end_site = True
        elif head == "OFFSET":
            if stack and stack[-1] >= 0 and not in_end_site:
                offsets[stack[-1]] = [float(toks[1]), float(toks[2]), float(toks[3])]
        elif head == "CHANNELS":
            if stack and stack[-1] >= 0 and not in_end_site:
                n_ch = int(toks[1])
                channels[stack[-1]] = toks[2 : 2 + n_ch]
        elif head == "}":
            if stack:
                popped = stack.pop()
                if popped == -2:
                    in_end_site = False

    if motion_idx < 0:
        raise ValueError(f"BVH missing MOTION section: {path}")

    n_frames = 0
    frame_time = 1.0 / 30.0
    data_start = motion_idx + 1
    for li in range(motion_idx + 1, len(lines)):
        s = lines[li].strip()
        if not s:
            continue
        low = s.lower()
        if low.startswith("frames:"):
            n_frames = int(s.split(":", 1)[1].strip())
        elif low.startswith("frame time:"):
            frame_time = float(s.split(":", 1)[1].strip())
            data_start = li + 1
            break

    total_ch = sum(len(c) for c in channels)
    rows = []
    for li in range(data_start, len(lines)):
        s = lines[li].strip()
        if not s:
            continue
        vals = [float(x) for x in s.split()]
        if len(vals) >= total_ch:
            rows.append(vals[:total_ch])
    if not rows:
        raise ValueError(f"BVH has no motion frames: {path}")
    data = np.asarray(rows, dtype=np.float64)
    if n_frames > 0 and len(data) > n_frames:
        data = data[:n_frames]

    return names, parents, np.asarray(offsets, dtype=np.float64), channels, float(frame_time), data


def bvh_to_ref_glb(bvh_path, out_glb, clip_name=None, scale=None):
    """Convert any .bvh motion file into a skeleton-only reference .glb consumable by motionlab auto."""
    names, parents, offsets, channels, frame_time, data = parse_bvh(bvh_path)
    T = len(data)
    N = len(names)

    # Auto-detect cm -> m scaling when bone offsets are in centimetres (e.g. Bandai Namco ~94 cm hips)
    if scale is None:
        max_off = float(np.max(np.linalg.norm(offsets, axis=1))) if N else 0.0
        scale = 0.01 if max_off > 5.0 else 1.0

    rest_t = offsets * float(scale)
    rest_q = np.zeros((N, 4), dtype=np.float64)
    rest_q[:, 3] = 1.0
    rest_s = np.ones((N, 3), dtype=np.float64)

    times = np.arange(T, dtype=np.float64) * float(frame_time)
    tracks = {}
    col = 0
    for bi in range(N):
        ch = channels[bi]
        n_ch = len(ch)
        if n_ch == 0:
            col += n_ch
            continue
        block = data[:, col : col + n_ch]
        col += n_ch

        pos_idx = {}
        rot_axes = []
        rot_cols = []
        for ci, cname in enumerate(ch):
            cl = cname.lower()
            if cl == "xposition":
                pos_idx[0] = ci
            elif cl == "yposition":
                pos_idx[1] = ci
            elif cl == "zposition":
                pos_idx[2] = ci
            elif cl.endswith("rotation"):
                rot_axes.append(cname[0].upper())
                rot_cols.append(ci)

        tr = {}
        if len(pos_idx) == 3:
            t_arr = np.stack([block[:, pos_idx[0]], block[:, pos_idx[1]], block[:, pos_idx[2]]], axis=1) * float(scale)
            # Bandai Namco & MotionBuilder BVHs sometimes write zero translation on non-root joints when offset is static
            if bi == 0 or float(np.max(np.linalg.norm(t_arr, axis=1))) > 1e-6:
                tr["t"] = t_arr
        if len(rot_cols) == 3:
            ang = np.stack([block[:, c] for c in rot_cols], axis=1)
            tr["r"] = _euler_to_quat_batch(ang, "".join(rot_axes))
        if tr:
            tracks[bi] = tr

    # Use frame-0 upright pose for rest_q/rest_t when BVH encodes Maya/MotionBuilder bone-local +X offsets
    # with a ~90 deg Hips Z-rotation (e.g. Bandai Namco) so curves.extract() sees an upright rest skeleton!
    for bi in range(N):
        tr = tracks.get(bi)
        if tr:
            if "r" in tr:
                rest_q[bi] = tr["r"][0]
            if "t" in tr and bi > 0:
                rest_t[bi] = tr["t"][0]

    sk = ml_model.Skeleton()
    sk.names = list(names)
    sk.parents = [int(p) for p in parents]
    sk.rest_t = [np.asarray(rest_t[i], dtype=np.float64) for i in range(N)]
    sk.rest_q = [np.asarray(rest_q[i], dtype=np.float64) for i in range(N)]
    sk.rest_s = [np.asarray(rest_s[i], dtype=np.float64) for i in range(N)]

    # Minimal 1-triangle dummy mesh so gltf.write_glb produces a valid skinned skeleton-only reference GLB
    m = ml_model.Model()
    m.name = clip_name or os.path.splitext(os.path.basename(bvh_path))[0]
    m.verts = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0]], dtype=np.float32)
    m.normals = np.array([[0.0, 0.0, 1.0]] * 3, dtype=np.float32)
    m.tris = np.array([[0, 1, 2]], dtype=np.int32)
    m.uvs = np.zeros((3, 2), dtype=np.float32)
    m.skeleton = sk
    m.joints = np.zeros((3, 4), dtype=np.uint16)
    m.weights = np.zeros((3, 4), dtype=np.float32)
    m.weights[:, 0] = 1.0

    cname = clip_name or os.path.splitext(os.path.basename(bvh_path))[0]
    clip = bake.Clip(cname, times, tracks, loop=False)
    os.makedirs(os.path.dirname(os.path.abspath(out_glb)), exist_ok=True)
    gltf.write_glb(out_glb, m, [clip])
    return {
        "out_glb": out_glb,
        "frames": int(T),
        "length_s": round(float(times[-1]) if T > 0 else 0.0, 3),
        "bones": int(N),
        "scale": float(scale),
    }
