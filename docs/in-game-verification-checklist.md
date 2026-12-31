# In-Game Kenshi Verification Checklist (v0.4.0)

Author: PZA | Licence: GPLv3

Use this checklist to validate v0.4.0 combat moves, creature rigs, and packaged `.mod` exports inside a live Kenshi + Meitou test save copy (never on your main save).

## 1. Pre-Flight & Mod Packaging
- [ ] **Isolate a single test mod (`PZAKatanaMoves` / creature test):** Place below vanilla/Meitou bases and disable overlapping animation or combat mods.
- [ ] **Verify binary FCS v16 records and asset paths:** Confirm `.mod`, `meitou.json`, `.mesh`, and `[Serializer_v1.80]` `.skeleton` paths resolve with zero missing-file logs.
- [ ] **Check submesh limits before launch:** Confirm `<= 60` bones per submesh, 3 weights per vertex, and valid `_d.dds`, `_n.dds` (Y-flipped green), and `_m.dds` textures.

## 2. Skeleton & Rig Integrity
- [ ] **Spawn base race and confirm bind/rest pose:** Test `human_male`, `human_female`, and target creature; check for T-pose snaps, collapsed hips, or inverted normals.
- [ ] **Verify 1-DOF hinge behavior under active combat:** Watch knees and elbows during blocks, swings, and recoveries for lateral twisting or sudden axis flips.
- [ ] **Check armor, Dustcoat, and LEAF cloth clearance:** Confirm blade self-clearance, shoulder twist clamping, and hinge locks prevent clipping through raised knees or skirts.

## 3. `Prop1` / `Prop2` & Weapon Sockets
- [ ] **Audit `1h_R` and `2h` weapon attachment on `Bip01 Prop2`:** Verify blade local `+Y` / edge `+Z` alignment, hilt seating, and zero detachment during 360-degree spins.
- [ ] **Check `Prop1` off-hand behavior:** Confirm off-hand grip stays near the hilt rather than snapping to `Prop1`'s anchor offset.
- [ ] **Check `socket_lowest` on low stances and get-ups:** Confirm held weapons do not clip deep through terrain during crouch, roll, or recovery frames.

## 4. Ground Speed & Locomotion
- [ ] **Run a timed straight-line walk and run benchmark:** Measure distance/time on flat terrain and compare against `motionlab likeness` and report speeds.
- [ ] **Compare male vs. female run foot-slide feel:** Evaluate `8.3` / `8.2` m/s heel-toe roll against Kenshi movement speed or FCS speed multipliers.
- [ ] **Verify quadruped and insect gait speed match:** Check for skating, paw-dragging, or front-leg shoulder pull during turns and grade changes.

## 5. Root Motion & Knockdowns
- [ ] **Test knockdowns and get-ups for drift vs. snap-back:** Verify whether Kenshi consumes root translation or requires in-place clips with FCS/engine relocation.
- [ ] **Check combat combo hit-stop and relocation sync:** Confirm hit frames, recovery transitions, and displacement match `combat_contract` telemetry.

## 6. Wing Scale Keys & Creature Physics
- [ ] **Test grounded wing scale keys vs. `--ground-wings folded`:** Confirm whether Kenshi honors bone scale keyframes; fall back to folded ground state if ignored or popped.
- [ ] **Verify takeoff (`0.25 s`), hover, and landing transitions:** Check for single-frame scale pops, `7.5 Hz` beat stability, and springy abdomen/antenna loop seams.

## 7. Sign-Off & Regression
- [ ] **Record pass/fail notes and update Known Gaps:** Log engine quirks, re-run `tests/test_likeness.py` and `tests/test_hinge.py`, and tag `v0.5`.
