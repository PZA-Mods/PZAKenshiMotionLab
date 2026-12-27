# PZA's Kenshi Motion Lab - Pure-Python FCS v16 `.mod` Serializer & 60-Second Playable Mod Packager.
# Zero .NET / FCS / gamedata.base dependency: runs identically on Windows, Linux, and serverless cloud workers.
# Author: PZA. Licence: GPLv3 or later.
"""Package MotionLab animations, combat moves, hair, or rigged creatures into a ready-to-enable
Kenshi + Meitou mod folder (or in-memory zip/blob dict) in one call.

Generates:
  - `<ModName>/<ModName>.mod` (binary Kenshi FCS v16 mod file with AnimationFile, Race links,
    Animation, and CombatTechnique records)
  - `<ModName>/meitou.json` (Meitou mod manifest)
  - `<ModName>/leaf.json` (automatic LEAF pendulum/cloth physics config when `LEAF_*` bones exist)
  - `<ModName>/models/*.skeleton` or `<ModName>/meshes/*.mesh` + `textures/*.dds`
  - `<ModName>/combat_contract.json`
"""
import io, json, os, re, struct, zipfile
import numpy as np
from . import asset_export, combat_eval, engine_export, gltf, grip, kenshi_export as ke

# Kenshi FCS v16 ItemType integer constants (verified byte-for-byte against OpenConstructionSet OcsWriter)
ITEM_RACE = 7
ITEM_COMBAT_TECHNIQUE = 17
ITEM_ANIMATION = 24
ITEM_ANIMATION_FILE = 112

SAVE_NEW = 0x10      # ItemSaveData(saveCount=1, ItemChangeType.New)
SAVE_CHANGED = 0x11  # ItemSaveData(saveCount=1, ItemChangeType.Changed)

# Vanilla Kenshi Race StringIds per body family (from OwnCombat.cs)
KENSHI_RACE_BODIES = [
    ("human_male", "human_female", ["17-gamedata.quack", "18019-gamedata.base"]),
    ("shek_male", "shek_female", ["5276-chareditor.mod"]),
    ("hive_worker", None, [
        "18960-gamedata.base", "18961-gamedata.base", "5346-stick_people.mod",
        "57770-Newwworld.mod", "57771-Newwworld.mod", "57772-Newwworld.mod",
        "42027-rebirth.mod", "42031-rebirth.mod", "18915-small_changes_otto.mod",
    ]),
    ("skeleton", None, [
        "17946-stick_people.mod", "65266-Newwworld.mod", "66529-Newwworld.mod",
        "95870-Newwworld.mod", "1533504-Newwworld.mod",
    ]),
]


class FileRef(str):
    """Marker wrapper distinguishing FCS FileValue strings from plain string fields."""


def _lpstr(s):
    b = str(s).encode("utf-8")
    return struct.pack("<i", len(b)) + b


def serialize_fcs_item(item_type, item_id, name, string_id, save_flag=SAVE_NEW, values=None, refs=None):
    """Serialize one Kenshi FCS v16 record item to bytes."""
    values = values or {}
    refs = refs or {}

    bools, floats, ints, strings, files = [], [], [], [], []
    for k, v in values.items():
        if isinstance(v, FileRef):
            files.append((k, str(v)))
        elif isinstance(v, bool):
            bools.append((k, v))
        elif isinstance(v, int):
            ints.append((k, v))
        elif isinstance(v, float):
            floats.append((k, v))
        elif isinstance(v, str):
            strings.append((k, v))
        else:
            raise TypeError(f"Unsupported FCS value type for {k!r}: {type(v)}")

    body = bytearray()
    body += struct.pack("<ii", int(item_type), int(item_id))
    body += _lpstr(name)
    body += _lpstr(string_id)
    body += struct.pack("<i", int(save_flag))

    # 1. bools
    bools.sort(key=lambda kv: kv[0])
    body += struct.pack("<i", len(bools))
    for k, v in bools:
        body += _lpstr(k) + struct.pack("<B", 1 if v else 0)

    # 2. floats
    floats.sort(key=lambda kv: kv[0])
    body += struct.pack("<i", len(floats))
    for k, v in floats:
        body += _lpstr(k) + struct.pack("<f", float(v))

    # 3. ints
    ints.sort(key=lambda kv: kv[0])
    body += struct.pack("<i", len(ints))
    for k, v in ints:
        body += _lpstr(k) + struct.pack("<i", int(v))

    # 4. vec3s (0) & 5. vec4s (0)
    body += struct.pack("<ii", 0, 0)

    # 6. strings
    strings.sort(key=lambda kv: kv[0])
    body += struct.pack("<i", len(strings))
    for k, v in strings:
        body += _lpstr(k) + _lpstr(v)

    # 7. filenames (FileValue)
    files.sort(key=lambda kv: kv[0])
    body += struct.pack("<i", len(files))
    for k, v in files:
        body += _lpstr(k) + _lpstr(v)

    # 8. reference categories
    cat_names = sorted(refs.keys())
    body += struct.pack("<i", len(cat_names))
    for cn in cat_names:
        rlist = refs[cn]
        body += _lpstr(cn) + struct.pack("<i", len(rlist))
        for r_entry in rlist:
            tid = r_entry[0]
            v0 = int(r_entry[1]) if len(r_entry) > 1 else 0
            v1 = int(r_entry[2]) if len(r_entry) > 2 else 0
            v2 = int(r_entry[3]) if len(r_entry) > 3 else 0
            body += _lpstr(tid) + struct.pack("<iii", v0, v1, v2)

    # 9. instances (0)
    body += struct.pack("<i", 0)

    return struct.pack("<i", len(body) + 4) + bytes(body)


def serialize_fcs_mod(items_bytes, last_id, author="PZA", description="", dependencies=("gamedata.base",), version=1):
    """Serialize a complete Kenshi FCS v16 `.mod` binary file."""
    out = bytearray()
    out += struct.pack("<ii", 16, int(version))
    out += _lpstr(author)
    out += _lpstr(description)
    out += _lpstr(",".join(dependencies))
    out += _lpstr("")  # references
    out += struct.pack("<ii", int(last_id), len(items_bytes))
    for ib in items_bytes:
        out += ib
    return bytes(out)


def build_combat_mod_bytes(mod_name, skeleton_rels_by_body, moves_meta, author="PZA", description=None):
    """Build `<mod_name>.mod` binary bytes linking race skeleton bundles and combat techniques.

    `skeleton_rels_by_body`: dict mapping body name ('human_male', 'human_female', ...) to mod-relative
    skeleton filename (e.g. 'models/pza_human_male.skeleton'). Missing bodies fall back to 'human_male'.
    `moves_meta`: list of dicts from `combat_eval.classify_combat_clip` (or empty for plain animation links).
    """
    mod_file = f"{mod_name}.mod"
    items = []
    n = 1

    fallback_male = next(iter(skeleton_rels_by_body.values())) if skeleton_rels_by_body else f"models/{mod_name.lower()}.skeleton"
    for body, female, race_sids in KENSHI_RACE_BODIES:
        if body not in skeleton_rels_by_body and "human_male" not in skeleton_rels_by_body:
            continue
        m_rel = skeleton_rels_by_body.get(body, fallback_male).replace("/", "\\")
        f_rel = skeleton_rels_by_body.get(female or body, m_rel).replace("/", "\\")
        af_sid = f"{n}-{mod_file}"
        items.append(serialize_fcs_item(
            ITEM_ANIMATION_FILE, n, f"{mod_name} ({body.split('_')[0]})", af_sid, SAVE_NEW,
            values={
                "male animation": FileRef(f".\\mods\\{mod_name}\\{m_rel}"),
                "female animation": FileRef(f".\\mods\\{mod_name}\\{f_rel}"),
            },
        ))
        n += 1
        for rsid in race_sids:
            rid = int(rsid.split("-")[0])
            items.append(serialize_fcs_item(
                ITEM_RACE, rid, "", rsid, SAVE_CHANGED,
                refs={"animation files": [(af_sid, 0, 0, 0)]},
            ))

    for m in (moves_meta or []):
        clip = str(m["clip"])
        dodge = bool(m.get("dodge", False))
        relocates = bool(m.get("relocates", abs(float(m.get("travel", 0.0))) > 0.05))
        anim_vals = {
            "anim name": clip,
            "loop": bool(m.get("loop", False)),
            "layer": str(m.get("layer", "all")),
            "relocates": relocates,
        }
        if dodge:
            anim_vals["play speed"] = 2.0
        items.append(serialize_fcs_item(ITEM_ANIMATION, n, clip, f"{n}-{mod_file}", SAVE_NEW, values=anim_vals))
        n += 1
        if dodge or m.get("animation_only"):
            continue

        cat = str(m.get("cat", "katana"))
        limb = int(m.get("limb", 4))
        power = int(m.get("power", 105))
        hit = float(m.get("hit", 0.45))
        way = int(m.get("direction", 1))
        reach_m = float(m.get("reach", 1.1))
        tv = {
            "anim name": clip,
            "disabled": False,
            "gains ground": True,
            "1 handed": False,
            "low strike": False,
            "is block": False,
            "is dodge": False,
            "is prone": False,
            "is stumble dodge": False,
            "katanas": cat == "katana",
            "sabre": cat == "sabre",
            "hackers": cat == "hacker",
            "blunt": cat == "blunt",
            "heavy weapons": cat == "heavy",
            "polearm": cat == "polearm",
            "unarmed": cat == "unarmed",
            "use L arm": limb == 0,
            "use R arm": limb != 0,
            "num frames": 1,
            "anim hesitate point": round(hit * 0.5, 3),
            "anim blocked frame 1": hit,
            "anim stop frame 1": round(min(1.0, hit + 0.12), 3),
            "anim blocked frame 2": 1.0,
            "anim stop frame 2": 1.0,
            "acceptable end time": 0.95,
            "anim speed mult": 1.2,
            "attack distance": round(reach_m * 10.0, 1),
            "attack distance min vs static": 6.0,
            "chance": 1.0,
            "min skill": float(m.get("minSkill", 0)),
            "max skill": 999.0,
            "max encumbrance": 999.0,
            "animal": 0,
            "attack direction 1": way,
            "attack direction 2": way,
            "limb 1": limb,
            "limb 2": limb,
            "max simultaneous hits": 99,
            "num techniques": 1,
            "power 1": power,
            "power 2": power,
        }
        hits = m.get("hits") or []
        if len(hits) > 1:
            tv["num techniques"] = len(hits)
            tv["use L arm"] = any(int(h["limb"]) == 0 for h in hits)
            tv["use R arm"] = any(int(h["limb"]) != 0 for h in hits)
            tv["anim hesitate point"] = round(float(hits[0]["at"]) * 0.5, 3)
            for k_idx, h in enumerate(hits):
                nxt = float(hits[k_idx + 1]["at"]) if k_idx + 1 < len(hits) else 1.0
                at_f = float(h["at"])
                tv[f"attack direction {k_idx + 1}"] = way
                tv[f"limb {k_idx + 1}"] = int(h["limb"])
                tv[f"power {k_idx + 1}"] = int(round(power * 0.7))
                tv[f"anim blocked frame {k_idx + 1}"] = at_f
                tv[f"anim stop frame {k_idx + 1}"] = round(min(at_f + 0.06, 0.5 * (at_f + nxt)), 3)
        items.append(serialize_fcs_item(ITEM_COMBAT_TECHNIQUE, n, clip, f"{n}-{mod_file}", SAVE_NEW, values=tv))
        n += 1

    desc = description or f"{mod_name}: built with PZA's Kenshi Motion Lab."
    return serialize_fcs_mod(items, last_id=n, author=author, description=desc)


def _clean_mod_name(name):
    cleaned = re.sub(r"[^A-Za-z0-9_]", "", str(name or "PZAMotionMod"))
    return cleaned or "PZAMotionMod"


def _build_leaf_config(sk, mesh_rel):
    """If `sk` has LEAF_chain_* bones, generate a ready-to-run `leaf.json` pendulum config."""
    if sk is None:
        return None
    chains = sorted({nm.rsplit("_", 1)[0] for nm in sk.names if nm.startswith("LEAF_chain_")})
    if not chains:
        return None
    return {
        "format": "pza.leaf.config",
        "version": 1,
        "author": "PZA",
        "items": [
            {
                "mesh": mesh_rel,
                "feel": "hair",
                "chains": chains,
            }
        ],
    }


def package_playable_mod(source_path_or_bytes, out_dir=None, mod_name="PZACustomMoves",
                         kind="auto", weapon_kind="katana", is_heavy=False, is_dodge=False,
                         races=("human_male", "human_female"), kenshi_dir=None,
                         skel_blobs=None, engine_presets=(), author="PZA", description=None,
                         make_zip=False):
    """Package a rigged `.glb` (combat animation, creature, or LEAF hair) into a complete
    playable Kenshi + Meitou mod folder (and/or in-memory `{rel_path: bytes}` + `.zip`).

    - `kind='combat'` (or `'auto'` when `Bip01` bones exist): links baked animation `.skeleton`(s)
      to Kenshi races and creates FCS `Animation` + `CombatTechnique` records.
    - `kind='asset'` (or `'auto'` for non-Bip01 creatures / hair meshes): exports binary `.mesh`,
      `.skeleton`, BC1/BC3 `.dds` textures, `meitou.json`, `.mod`, and optional `leaf.json`.
    """
    from . import auto as auto_mod, bake

    mod_name = _clean_mod_name(mod_name)
    mod_id = "pza." + re.sub(r"[^a-z0-9]", "", mod_name.lower())
    m = gltf.load_glb(source_path_or_bytes)
    raw_clips = gltf.read_clips(source_path_or_bytes)

    is_bip01 = m.skeleton is not None and "Bip01 Pelvis" in m.skeleton.names
    mode = kind
    if mode == "auto":
        if is_bip01 and raw_clips:
            mode = "combat"
        else:
            mode = "asset"

    files = {}
    moves_meta = []

    if mode == "combat":
        if not raw_clips:
            raise ValueError("combat mod packaging requires at least one animation clip in the input .glb")
        skel_rels = {}
        # Resolve target race base .skeleton bytes (from skel_blobs in cloud mode, or local Kenshi install)
        for race in races:
            if skel_blobs and race in skel_blobs:
                base_bytes = bytes(skel_blobs[race])
            else:
                _, sp = auto_mod.resolve_race_paths(race=race, kenshi_dir=kenshi_dir)
                with open(sp, "rb") as f:
                    base_bytes = f.read()
            anims, info = ke.build(source_path_or_bytes, base_bytes, prefix="pza_", fps=30.0, travel="keep")
            rel_sk = f"models/pza_{mod_name.lower()}_{race}.skeleton"
            files[rel_sk] = ke.write_skeleton_bytes(base_bytes, anims)
            skel_rels[race] = rel_sk

        # Measure FCS technique timing, reach & direction directly from each clip
        sk = m.skeleton
        grip.seat(sk)
        for cname, chans in raw_clips.items():
            length = max((float(c["times"][-1]) for c in chans.values() if len(c.get("times", ()))), default=1.0)
            n_f = max(4, int(round(length * 30.0)) + 1)
            ts = np.linspace(0.0, length, n_f)
            nb = len(sk.names)
            from . import mathx as mx
            Q = np.zeros((n_f, nb, 4))
            T_arr = np.zeros((n_f, nb, 3))
            S_arr = np.ones((n_f, nb, 3))
            for fi, tt in enumerate(ts):
                mats = bake.sample_read_clip(sk, chans, float(tt))
                for bi, M in enumerate(mats):
                    T_arr[fi, bi], Q[fi, bi], S_arr[fi, bi] = mx.decompose(M)
            clip_obj = bake.Clip(cname, ts, {bi: {"r": Q[:, bi], "t": T_arr[:, bi], "s": S_arr[:, bi]} for bi in range(nb)})
            kn = cname if cname.startswith("pza_") else f"pza_{cname}"
            meta = combat_eval.classify_combat_clip(
                clip_obj, sk, weapon_kind=weapon_kind, is_heavy=is_heavy, is_dodge=is_dodge, kenshi_name=kn
            )
            moves_meta.append(meta)

        mod_bytes = build_combat_mod_bytes(mod_name, skel_rels, moves_meta, author=author, description=description)
        files[f"{mod_name}.mod"] = mod_bytes
        files["combat_contract.json"] = json.dumps({"mod": mod_name, "moves": moves_meta}, indent=2).encode("utf-8")
    else:
        stem = mod_name.lower()
        blobs, manifest = asset_export.export_asset_blobs(source_path_or_bytes, name=stem, fps=30.0)
        for fn, bdata in blobs.items():
            if fn.endswith((".mesh", ".skeleton")):
                files[f"meshes/{fn}"] = bdata
            elif fn.endswith(".dds"):
                files[f"textures/{fn}"] = bdata
            else:
                files[fn] = bdata
        desc = description or f"{mod_name}: asset pack exported by PZA's Kenshi Motion Lab."
        files[f"{mod_name}.mod"] = serialize_fcs_mod([], last_id=1, author=author, description=desc)
        leaf_cfg = _build_leaf_config(m.skeleton, f"meshes/{stem}.mesh")
        if leaf_cfg is not None:
            files["leaf.json"] = json.dumps(leaf_cfg, indent=2).encode("utf-8")

    meitou_manifest = {
        "id": mod_id,
        "name": mod_name,
        "version": "0.1.0",
        "author": author,
        "gameVersion": ">=0.20.1",
        "modFile": f"{mod_name}.mod",
        "description": description or f"Generated by PZA's Kenshi Motion Lab ({mode} pack).",
    }
    files["meitou.json"] = json.dumps(meitou_manifest, indent=2).encode("utf-8")

    engine_outputs = {}
    for ep in (engine_presets or ()):
        ebytes, erep = engine_export.export_engine_glb(source_path_or_bytes, out_path=None, preset=ep)
        ep_rel = f"engines/{mod_name.lower()}_{ep}.glb"
        files[ep_rel] = ebytes
        engine_outputs[ep] = {"path": ep_rel, **erep}

    zip_bytes = None
    if make_zip or out_dir is None:
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for rel, raw in sorted(files.items()):
                zf.writestr(f"{mod_name}/{rel}", raw)
        zip_bytes = zbuf.getvalue()

    written_paths = []
    zip_path = None
    if out_dir is not None:
        mod_root = os.path.join(out_dir, mod_name)
        for rel, raw in sorted(files.items()):
            fp = os.path.join(mod_root, rel.replace("/", os.sep))
            os.makedirs(os.path.dirname(fp), exist_ok=True)
            with open(fp, "wb") as f:
                f.write(raw)
            written_paths.append(fp)
        if make_zip and zip_bytes is not None:
            zip_path = os.path.join(out_dir, f"{mod_name}.zip")
            with open(zip_path, "wb") as f:
                f.write(zip_bytes)

    summary = {
        "mod_name": mod_name,
        "mod_id": mod_id,
        "mode": mode,
        "files": sorted(files.keys()),
        "total_bytes": sum(len(v) for v in files.values()),
        "moves": moves_meta,
        "has_leaf_physics": "leaf.json" in files,
        "engines": engine_outputs,
    }
    if out_dir is not None:
        summary["mod_dir"] = os.path.join(out_dir, mod_name)
        summary["zip_path"] = zip_path
        return summary
    return summary, files, zip_bytes
