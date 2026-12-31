# PZA's Kenshi Motion Lab

Author: **PZA** | Licence: **GPLv3** (see [LICENSE](LICENSE)) | Status: **beta (0.4.0)**

Procedural creature auto-rigging, video-to-animation capture, Blender round-trips, physics-refined combat moves, and direct Kenshi / multi-engine export — driven from code instead of hand-keying every frame.

---

## Which Command Should I Use?

| Goal | Command |
|---|---|
| Turn a `.mp4`/`.mov`, Blender `.glb`, `.bvh`/`.hkx`, or `.move.json` into a game-ready Kenshi `.skeleton` | `python -m motionlab auto <input> -o out/<name> ...` |
| Auto-rig an unrigged 3D creature or character `.glb` (7 body plans) | `python -m motionlab rig <model.glb> -o out/<name> --plan auto` |
| Compare Strike Director & Skill Tier variants side-by-side (`A \| B \| C`) | `python -m motionlab sweep <input> -o out/sweep --variants "base,clearance,thrust,thrust:s90"` |
| Open the offline WebGL2 3D Studio in your browser | `python -m motionlab serve --port 8765 --glb <file.glb>` |
| Export a rigged `.glb` to Kenshi `.mesh` + `.skeleton` + `.dds` without Blender | `python -m motionlab export <rigged.glb> -o out/asset --name my_creature` |
| Export to Godot 4, Unity Humanoid, or UE5 Mannequin `.glb` | `python -m motionlab engine-export <rigged.glb> -o out/godot.glb --preset godot` |
| Package a playable Kenshi + Meitou `.mod` folder / `.zip` | `python -m motionlab package <rigged.glb> -o out/mod --mod-name MyMoves --zip` |

---

## Quick Start

Requires Python 3.10+ with `numpy` (and `pillow` for contact sheets/GIFs):

```bash
pip install numpy pillow
```

### 1. Blender Hand-Edit -> Kenshi `.skeleton` Round-Trip
Hand-edit any animation in Blender (with armor meshes visible to check clipping), export standard glTF `.glb`, and run:

```bash
python -m motionlab auto edited_attack.glb -o out/attack \
  --race human_male --weapon katana --grip 1h --director clearance --turntable
```

Produces an Ogre `[Serializer_v1.80]` `.skeleton` with 1-DOF knee/elbow hinge locks, upper-arm shoulder-twist cave-in protection, cloth-aware blade self-clearance, Kenshi likeness grading, and a 6-angle peak-frame turntable (`*_turntable_6view.png`). Pass `--check-armor <armor.mesh>` to measure exact centimetre blade penetration against a worn armor mesh.

### 2. Video Capture + Strike Director + Skill Tiers
Capture a locked-tripod martial arts video (commercial-clean GEM-X or GVHMR), add outboard chambering & stab wrist alignment, and derive Novice (`10`), Veteran (`50`), or Master (`90`) variants across multiple Kenshi races (`--races all` captures the video once and reuses it for every race):

```bash
python -m motionlab auto clip.mp4 -o out/sabre_leap \
  --capture gemx --trim 0.5:4.5 --weapon sabre --grip 1h \
  --director thrust --skill 90 --races human_male,shek_male,hive_worker
```

### 3. Procedural Creature Auto-Rigging (7 Body Plans)
`--plan auto` counts voxel limbs before checking proportions and rigs **`insect`**, **`arachnid`** (8-leg spider & pincer/stinger scorpion), **`serpent`**, **`crab`**, **`bird`**, **`quadruped`**, and **`biped`** meshes (3 weights per vertex, `<= 60` bones, walk/run/attack/flight/sting clips):

```bash
python -m motionlab rig "My Creature.glb" -o out/my_creature --plan auto --gifs
```

### 4. Blender 4.2+ Extension (1-Click UI)
1. Download `pza_motion_lab-0.4.0.zip` from the **Releases** page (or build with `python tools/build_addon.py`).
2. In Blender 4.2+: **Edit -> Preferences -> Get Extensions -> (v menu, top right) -> Install from Disk**, pick the zip.
3. Select your mesh, press **N**, open the **Motion Lab** tab -> **Auto-rig & Animate**, preview clips, adjust limb markers, or export.

No extra installs required — Blender bundles `numpy`.

---

## Key Features (v0.4.0)

- **Strike Director & Blade Self-Clearance (`motionlab/strike_director.py`, `mesh_clearance.py`):** Outboard chest-height chambering, forward thrust snap, natural stab wrist/prop alignment, upper-arm axial twist guard (prevents 3-weight LBS shoulder cave-in), cloth-aware 9-point blade-vs-body clearance, and exact winding-number mesh depth checks against worn armor.
- **Skill-Tier Form & Timing (`motionlab/skill_tier.py`):** Phase-aware Novice (`10`), Veteran (`50`), and Master (`90`) retiming, recovery wobble, and upper-body steadiness.
- **Active Ragdoll Hip-Pivot & ZMP Balance (`locomotion_physics.py`, `balance.py`, `footskate.py`):** Hip-pivot lag, centripetal lean, pelvic roll, landing dip, Kovar 5-phase footskate cleanup, and Cascadeur-style weapon-aware ZMP balance (enabled by default on `.move.json` combat sheets; `--hip-footwork` / `--no-hip-footwork` overrides).
- **1-DOF Hinges & Kenshi Likeness Grading (`hinge.py`, `likeness.py`):** Guarantees knees and elbows bend cleanly on one axis and grades exported `.skeleton` clips against statistics measured from vanilla Kenshi animations.
- **Offline WebGL2 3D Studio (`web_studio.py`) & 6-Angle Turntables (`sweep.py`):** Live browser viewport with hinge heatmaps, CoM/ZMP support polygons, weapon blade ribbons, A/B ghost overlays, 6-angle peak-frame turntables, and multi-variant `A | B | C` comparison sheets.
- **Companion MCP Server:** [PZA-Mods/PZAMotionLabMCP](https://github.com/PZA-Mods/PZAMotionLabMCP) exposes 23 tools for AI-driven animation, auto-rigging, Strike Director, skill tiers, and mod packaging.

---

## Verification Status & Known Gaps

- **What is verified:**
  - All 35 automated test suites (unit tests, fuzzers, and mutation tests) pass.
  - Earlier MotionLab animations have played in Kenshi; v0.4.0 combat moves, female bodies, and GEM-X video captures (`sabre_leap_attack`, `sabre_leap_finisher`, and the 60-move A/B pack across all 6 playable races) are visually verified in **PZA Sandbox** with **LEAF** cloth physics (`Lively`).
- **What still needs a v0.4.0 live in-game pass** (tracked in [docs/in-game-verification-checklist.md](docs/in-game-verification-checklist.md)):
  - Live in-game Kenshi + Meitou test of the newest v0.4.0 combat bakes (`HipsOn`, Strike Director, skill tiers), direct `.mod` packager output, and winged creature bone *scale* keys (`--ground-wings folded` is the safe fallback if Kenshi ignores scale keyframes).
  - Strict joint-limit counts: `motionlab auto` now reports final post-repair violations honestly (some extreme weapon swings, rolls, and knockdowns still exceed strict anatomical limits while passing Kenshi `likeness`).
  - One mesh per file is read (the first skinned mesh, otherwise the first mesh); polygon budgets are documented in [docs/polygon-budgets.md](docs/polygon-budgets.md).

---

## Documentation & Tests

- [docs/in-game-verification-checklist.md](docs/in-game-verification-checklist.md) — v0.4.0 live Kenshi + Meitou sign-off checklist
- [docs/technical-notes.md](docs/technical-notes.md) — deep-dive architecture, curve extraction, likeness grading, hinge math, and devlog history
- [docs/polygon-budgets.md](docs/polygon-budgets.md) — measured vanilla Kenshi triangle budgets

Run the core test suites (no game files required for unit tests):

```bash
python tests/test_pipeline.py
python tests/test_plans.py
python tests/test_flagship.py
python tests/test_locomotion_physics.py
python tests/test_strike_director.py
python tests/test_skill_tier.py
python tests/test_figure_upgrades.py
python tests/test_hinge.py
python tests/test_likeness.py
```

---

## Credits & Acknowledgements

- **[k1ngofpentacles](https://github.com/k1ngofpentacles/) — [Figure Bench for Meitou](https://github.com/k1ngofpentacles/meitou-figure-bench):** Inspired the upper-arm axial twist cave-in guard, Van Oosterom & Strackee winding-number signed mesh-depth check (`motionlab/mesh_clearance.py`), 6-angle peak-frame turntable, and multi-variant `sweep` comparison workflow (`motionlab/sweep.py`).
