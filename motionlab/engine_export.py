# PZA's Kenshi Motion Lab - Multi-Engine Rig & Animation Export Presets (Godot 4, Unity Humanoid, UE5 Mannequin).
# Pure numpy + JSON glTF 2.0 remapping; works on file paths or in-memory bytes blobs.
# Author: PZA. Licence: GPLv3 or later.
"""Export rigged MotionLab .glb models & animations to Godot 4, Unity Mecanim Humanoid, and UE5 Mannequin conventions."""
import json, struct
from . import gltf, reference

ENGINE_PRESETS = ("kenshi", "godot", "unity_humanoid", "ue5_mannequin")

# Canonical anatomical role -> target engine bone name
ROLE_TO_UNITY = {
    "hips": "Hips",
    "spine": "Spine",
    "spine1": "Chest",
    "chest": "UpperChest",
    "neck": "Neck",
    "head": "Head",
    "l_clavicle": "LeftShoulder",
    "l_shoulder": "LeftUpperArm",
    "l_elbow": "LeftLowerArm",
    "l_hand": "LeftHand",
    "r_clavicle": "RightShoulder",
    "r_shoulder": "RightUpperArm",
    "r_elbow": "RightLowerArm",
    "r_hand": "RightHand",
    "l_thigh": "LeftUpperLeg",
    "l_knee": "LeftLowerLeg",
    "l_foot": "LeftFoot",
    "l_toe": "LeftToes",
    "r_thigh": "RightUpperLeg",
    "r_knee": "RightLowerLeg",
    "r_foot": "RightFoot",
    "r_toe": "RightToes",
}

ROLE_TO_UE5 = {
    "hips": "pelvis",
    "spine": "spine_01",
    "spine1": "spine_02",
    "chest": "spine_03",
    "neck": "neck_01",
    "head": "head",
    "l_clavicle": "clavicle_l",
    "l_shoulder": "upperarm_l",
    "l_elbow": "lowerarm_l",
    "l_hand": "hand_l",
    "r_clavicle": "clavicle_r",
    "r_shoulder": "upperarm_r",
    "r_elbow": "lowerarm_r",
    "r_hand": "hand_r",
    "l_thigh": "thigh_l",
    "l_knee": "calf_l",
    "l_foot": "foot_l",
    "l_toe": "ball_l",
    "r_thigh": "thigh_r",
    "r_knee": "calf_r",
    "r_foot": "foot_r",
    "r_toe": "ball_r",
}

# Godot 4 SkeletonProfileHumanoid standard bone names
ROLE_TO_GODOT = {
    "hips": "Hips",
    "spine": "Spine",
    "spine1": "Chest",
    "chest": "UpperChest",
    "neck": "Neck",
    "head": "Head",
    "l_clavicle": "LeftShoulder",
    "l_shoulder": "LeftUpperArm",
    "l_elbow": "LeftLowerArm",
    "l_hand": "LeftHand",
    "r_clavicle": "RightShoulder",
    "r_shoulder": "RightUpperArm",
    "r_elbow": "RightLowerArm",
    "r_hand": "RightHand",
    "l_thigh": "LeftUpperLeg",
    "l_knee": "LeftLowerLeg",
    "l_foot": "LeftFoot",
    "l_toe": "LeftToes",
    "r_thigh": "RightUpperLeg",
    "r_knee": "RightLowerLeg",
    "r_foot": "RightFoot",
    "r_toe": "RightToes",
}

DIRECT_RENAMES = {
    "unity_humanoid": {
        "Bip01": "Root",
        "Bip01 Spine1": "Chest",
        "Bip01 Spine2": "UpperChest",
        "Bip01 Prop2": "RightWeaponSocket",
        "Bip01 Prop1": "LeftWeaponSocket",
    },
    "ue5_mannequin": {
        "Bip01": "root",
        "Bip01 Spine1": "spine_02",
        "Bip01 Spine2": "spine_03",
        "Bip01 Prop2": "weapon_r",
        "Bip01 Prop1": "weapon_l",
    },
    "godot": {
        "Bip01": "Root",
        "Bip01 Spine1": "Chest",
        "Bip01 Spine2": "UpperChest",
        "Bip01 Prop2": "WeaponAttachmentR",
        "Bip01 Prop1": "WeaponAttachmentL",
    },
}


def _pack_glb_chunks(js, binc):
    jb = json.dumps(js, separators=(",", ":")).encode("utf-8")
    jb += b" " * ((4 - len(jb) % 4) % 4)
    pad_bin = bytes(binc) + (b"\x00" * ((4 - len(binc) % 4) % 4))
    total = 12 + 8 + len(jb) + 8 + len(pad_bin)
    return (
        struct.pack("<4sII", b"glTF", 2, total)
        + struct.pack("<II", len(jb), 0x4E4F534A)
        + jb
        + struct.pack("<II", len(pad_bin), 0x004E4942)
        + pad_bin
    )


def export_engine_glb(glb_path_or_bytes, out_path=None, preset="godot"):
    """Remap a rigged MotionLab .glb (humanoid or procedural creature) to `preset`
    ('godot', 'unity_humanoid', 'ue5_mannequin', or 'kenshi').

    When `out_path` is None, returns `(glb_bytes, report_dict)` in memory.
    """
    preset = str(preset).strip().lower()
    if preset not in ENGINE_PRESETS:
        raise ValueError(f"Unknown engine preset {preset!r} (valid: {', '.join(ENGINE_PRESETS)})")

    js, binc = gltf.read_glb_raw(glb_path_or_bytes)
    m = gltf.load_glb(glb_path_or_bytes)
    renamed = {}

    if preset != "kenshi" and m.skeleton is not None:
        sk = m.skeleton
        roles_map = reference.roles(sk)
        # Also detect Bip01 Spine1 vs Spine2 explicitly
        for extra_bn, extra_role in (("Bip01 Spine1", "spine1"),):
            if extra_bn in sk.names and extra_role not in roles_map:
                roles_map[extra_role] = sk.names.index(extra_bn)

        table = {
            "unity_humanoid": ROLE_TO_UNITY,
            "ue5_mannequin": ROLE_TO_UE5,
            "godot": ROLE_TO_GODOT,
        }[preset]
        direct = DIRECT_RENAMES.get(preset, {})

        # Build old_name -> new_name map without collisions
        used_names = set()
        bone_map = {}
        for old_nm, new_nm in direct.items():
            if old_nm in sk.names and new_nm not in used_names:
                bone_map[old_nm] = new_nm
                used_names.add(new_nm)
        for role, bi in roles_map.items():
            old_nm = sk.names[bi]
            if old_nm in bone_map:
                continue
            tgt_nm = table.get(role)
            if tgt_nm and tgt_nm not in used_names:
                bone_map[old_nm] = tgt_nm
                used_names.add(tgt_nm)

        for nd in js.get("nodes", []):
            nm = nd.get("name")
            if nm in bone_map:
                nd["name"] = bone_map[nm]
                renamed[nm] = bone_map[nm]

        js.setdefault("extras", {})["motionlab_engine_preset"] = {
            "preset": preset,
            "renamed_bones": renamed,
            "bone_count": len(sk.names),
        }

    out_bytes = _pack_glb_chunks(js, binc)
    rep = {
        "preset": preset,
        "bytes": len(out_bytes),
        "renamed_count": len(renamed),
        "renamed_bones": renamed,
        "clips": [a.get("name", "clip") for a in js.get("animations", [])],
    }
    if out_path is None:
        return out_bytes, rep
    import os
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = str(out_path) + ".tmp"
    with open(tmp, "wb") as f:
        f.write(out_bytes)
    os.replace(tmp, out_path)
    rep["out_path"] = out_path
    return rep
