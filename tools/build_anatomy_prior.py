"""Build Layer 1 Learned Kenshi Anatomy Prior (motionlab/data/kenshi_anatomy_prior.json)
by measuring the empirical swing-twist joint ROM manifold across all vanilla Kenshi
animations in male_skeleton.skeleton and female_skeleton.skeleton.

Numbers only (statistical joint bounds); zero game assets or keyframes are stored.
Author: PZA. Licence: GPLv3 or later.
"""
import json
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from motionlab import mathx as mx
from motionlab.ogre import skeleton_read

KENSHI_SKELS = [
    r"C:\Program Files (x86)\Steam\steamapps\common\Kenshi\data\character\meshes\male_skeleton\male_skeleton.skeleton",
    r"C:\Program Files (x86)\Steam\steamapps\common\Kenshi\data\character\meshes\female_skeleton\female_skeleton.skeleton",
]
OUT_JSON = os.path.join(ROOT, "motionlab", "data", "kenshi_anatomy_prior.json")

# Canonical Bip01 bone name -> MotionLab role name
BIP01_TO_ROLE = {
    "Bip01 Spine": "spine",
    "Bip01 Spine1": "spine1",
    "Bip01 Spine2": "chest",
    "Bip01 Neck": "neck",
    "Bip01 Head": "head",
    "Bip01 L Clavicle": "l_clavicle",
    "Bip01 R Clavicle": "r_clavicle",
    "Bip01 L UpperArm": "l_shoulder",
    "Bip01 R UpperArm": "r_shoulder",
    "Bip01 L Forearm": "l_elbow",
    "Bip01 R Forearm": "r_elbow",
    "Bip01 L Hand": "l_hand",
    "Bip01 R Hand": "r_hand",
    "Bip01 L Thigh": "l_thigh",
    "Bip01 R Thigh": "r_thigh",
    "Bip01 L Calf": "l_knee",
    "Bip01 R Calf": "r_knee",
    "Bip01 L Foot": "l_foot",
    "Bip01 R Foot": "r_foot",
}


def swing_twist_deg(dq_xyzw, bone_axis):
    """Exact quaternion swing-twist decomposition of delta quaternion dq about unit bone_axis.

    Returns (twist_signed_deg, swing_deg, total_deg, swing_vec_deg).
    """
    q = np.asarray(dq_xyzw, dtype=np.float64)
    n = np.linalg.norm(q)
    if n < 1e-12:
        return 0.0, 0.0, 0.0, np.zeros(3)
    q = q / n
    if q[3] < 0.0:
        q = -q
    ax = mx.norm(bone_axis)
    # Project imaginary part onto bone_axis -> q_twist
    proj = float(np.dot(q[:3], ax)) * ax
    qt = np.array([proj[0], proj[1], proj[2], q[3]], dtype=np.float64)
    nt = np.linalg.norm(qt)
    if nt < 1e-12:
        qt = mx.q_identity()
    else:
        qt /= nt
    # q = q_swing * q_twist  =>  q_swing = q * conj(q_twist)
    qs = mx.q_mul(q, mx.q_conj(qt))
    if qs[3] < 0.0:
        qs = -qs

    tw_vec = mx.q_log(qt)
    sw_vec = mx.q_log(qs)
    tot_vec = mx.q_log(q)
    tw_signed = float(np.dot(tw_vec, ax))
    return (
        float(np.rad2deg(tw_signed)),
        float(np.rad2deg(np.linalg.norm(sw_vec))),
        float(np.rad2deg(np.linalg.norm(tot_vec))),
        np.rad2deg(sw_vec),
    )


def build_prior(skel_paths=KENSHI_SKELS, out_path=OUT_JSON):
    samples = {role: {"twist": [], "swing": [], "total": [], "sw_vec": []}
               for role in BIP01_TO_ROLE.values()}
    total_clips = 0
    total_keys = 0

    for sp in skel_paths:
        if not os.path.exists(sp):
            print(f"SKIP missing: {sp}")
            continue
        _, bones, parents, anims = skeleton_read.read(sp)
        # Map children per handle so we can compute each bone's local longitudinal axis
        children = {h: [] for h in bones}
        for ch, pa in parents.items():
            if pa in children:
                children[pa].append(ch)

        bone_axis = {}
        for h, (nm, pos, q, sc) in bones.items():
            ch_list = children.get(h, [])
            if ch_list:
                # Primary child's local translation in this bone's frame IS the bone's longitudinal axis
                vecs = [np.asarray(bones[c][1], dtype=np.float64) for c in ch_list]
                vecs = [v for v in vecs if np.linalg.norm(v) > 1e-4]
                if vecs:
                    bone_axis[h] = mx.norm(vecs[0])
                else:
                    bone_axis[h] = np.array([1.0, 0.0, 0.0])
            else:
                bone_axis[h] = np.array([1.0, 0.0, 0.0])

        for anim_name, length, tracks in anims:
            total_clips += 1
            for h, kfs in tracks.items():
                if h not in bones:
                    continue
                nm = bones[h][0]
                role = BIP01_TO_ROLE.get(nm)
                if role is None:
                    continue
                ax = bone_axis[h]
                for (_t, dq, _dt, _ds) in kfs:
                    tw, sw, tot, swv = swing_twist_deg(dq, ax)
                    samples[role]["twist"].append(tw)
                    samples[role]["swing"].append(sw)
                    samples[role]["total"].append(tot)
                    samples[role]["sw_vec"].append(swv)
                    total_keys += 1

    roles_out = {}
    for role, d in samples.items():
        if not d["total"]:
            continue
        tw = np.array(d["twist"], dtype=np.float64)
        sw = np.array(d["swing"], dtype=np.float64)
        tot = np.array(d["total"], dtype=np.float64)
        swv = np.array(d["sw_vec"], dtype=np.float64)
        # Principal swing axis (useful for 1-DOF hinge joints like elbow & knee)
        cov = (swv.T @ swv) / max(len(swv), 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(-eigvals)
        hinge_ratio = float(eigvals[order[0]] / max(float(np.sum(eigvals)), 1e-9))

        roles_out[role] = {
            "count": int(len(tot)),
            "twist_p01_deg": round(float(np.percentile(tw, 1)), 1),
            "twist_p99_deg": round(float(np.percentile(tw, 99)), 1),
            "twist_abs_p99_deg": round(float(np.percentile(np.abs(tw), 99)), 1),
            "swing_p99_deg": round(float(np.percentile(sw, 99)), 1),
            "total_p99_deg": round(float(np.percentile(tot, 99)), 1),
            "hinge_dominance": round(hinge_ratio, 3),
        }

    out = {
        "format": "pza_kenshi_anatomy_prior_v1",
        "source_clips": total_clips,
        "source_keyframes": total_keys,
        "roles": roles_out,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {out_path} ({total_clips} clips, {total_keys} keyframes, {len(roles_out)} roles)")
    for r in ("l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_hand", "r_hand", "l_knee", "r_knee"):
        if r in roles_out:
            d = roles_out[r]
            print(f"  {r:12s}: twist=[{d['twist_p01_deg']:6.1f}, {d['twist_p99_deg']:6.1f}] (|p99|={d['twist_abs_p99_deg']:5.1f}), swing_p99={d['swing_p99_deg']:5.1f}, total_p99={d['total_p99_deg']:5.1f}, hinge={d['hinge_dominance']:.2f}")


if __name__ == "__main__":
    build_prior()
