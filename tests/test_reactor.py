# Unit tests for motionlab.reactor (ReActor physics-aware bilevel retargeting). Author: PZA. GPLv3.
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from motionlab import mathx as mx, reactor


def _human_rest():
    pos = {
        'hips':   np.array([0.0, 0.95, 0.0]),
        'chest':  np.array([0.0, 1.38, 0.0]),
        'head':   np.array([0.0, 1.65, 0.0]),
        'l_hand': np.array([0.45, 0.95, 0.0]),
        'r_hand': np.array([-0.45, 0.95, 0.0]),
        'l_foot': np.array([0.11, 0.08, 0.0]),
        'r_foot': np.array([-0.11, 0.08, 0.0]),
    }
    rot = {k: np.eye(3) for k in pos}
    return pos, rot


def _shek_rest():
    """Tall, broad-shouldered Shek morphology (2.15m tall, wider shoulders, higher hips)."""
    pos = {
        'hips':   np.array([0.0, 1.15, 0.0]),
        'chest':  np.array([0.0, 1.68, 0.02]),
        'head':   np.array([0.0, 2.02, 0.02]),
        'l_hand': np.array([0.62, 1.12, 0.0]),
        'r_hand': np.array([-0.62, 1.12, 0.0]),
        'l_foot': np.array([0.16, 0.10, 0.0]),
        'r_foot': np.array([-0.16, 0.10, 0.0]),
    }
    rot = {k: np.eye(3) for k in pos}
    return pos, rot


def _quadruped_rest():
    """Kenshi Bonedog-like quadruped morphology (ReActor Fig. 1 cross-morphology test)."""
    pos = {
        'hips':    np.array([0.0, 0.62, -0.35]),
        'chest':   np.array([0.0, 0.66,  0.30]),
        'head':    np.array([0.0, 0.82,  0.58]),
        'fl_foot': np.array([0.14, 0.05,  0.32]),
        'fr_foot': np.array([-0.14, 0.05, 0.32]),
        'bl_foot': np.array([0.14, 0.05, -0.36]),
        'br_foot': np.array([-0.14, 0.05, -0.36]),
    }
    rot = {k: np.eye(3) for k in pos}
    return pos, rot


def _synth_walk_seq(rest_pos, T=45, sink_offset=-0.12):
    """Generate a synthetic human walk with ground penetration / foot-slide artifact."""
    ts = np.linspace(0.0, 1.5, T)
    seq = {}
    for k, p0 in rest_pos.items():
        arr = np.broadcast_to(p0, (T, 3)).copy()
        arr[:, 2] += 0.9 * ts  # forward travel
        arr[:, 1] += sink_offset  # artificial ground penetration / height mismatch
        if k == 'l_foot':
            arr[:, 1] += np.maximum(0.0, np.sin(2.0 * np.pi * ts)) * 0.14
        elif k == 'r_foot':
            arr[:, 1] += np.maximum(0.0, -np.sin(2.0 * np.pi * ts)) * 0.14
        elif k == 'l_hand':
            arr[:, 2] -= np.sin(2.0 * np.pi * ts) * 0.18
        elif k == 'r_hand':
            # Deliberate over-reach / proportion conflict so bilevel p_pos must adapt
            arr[:, 2] += 0.55 + np.sin(2.0 * np.pi * ts) * 0.18
            arr[:, 0] -= 0.45
        seq[k] = arr
    return seq


def test_human_to_shek_bilevel():
    src_p, src_r = _human_rest()
    tgt_p, tgt_r = _shek_rest()
    seq = _synth_walk_seq(src_p, T=45, sink_offset=-0.12)

    params, s_pos, s_rot, rep = reactor.optimize_bilevel_retarget(
        src_p, src_r, tgt_p, tgt_r, seq, n_iters=35
    )
    print("Human->Shek ReActor report:", rep)
    assert rep['loss_end'] < rep['loss_start'], f"Expected bilevel loss to decrease: {rep}"
    assert np.min(s_pos['l_foot'][:, 1]) >= 0.099, "Left foot penetrated ground!"
    assert np.min(s_pos['r_foot'][:, 1]) >= 0.099, "Right foot penetrated ground!"
    print(f"PASS test_human_to_shek_bilevel: scale={rep['scale']}, loss {rep['loss_start']} -> {rep['loss_end']}")


def test_human_to_quadruped_bilevel():
    src_p, src_r = _human_rest()
    tgt_p, tgt_r = _quadruped_rest()
    seq = _synth_walk_seq(src_p, T=45, sink_offset=0.08)

    params, s_pos, s_rot, rep = reactor.optimize_bilevel_retarget(
        src_p, src_r, tgt_p, tgt_r, seq,
        pairs=reactor.HUMAN_TO_QUADRUPED_CORRESPONDENCES,
        n_iters=35
    )
    print("Human->Quadruped ReActor report:", rep)
    assert rep['pairs'] == 7
    assert rep['loss_end'] <= rep['loss_start']
    for paw in ('fl_foot', 'fr_foot', 'bl_foot', 'br_foot'):
        assert np.min(s_pos[paw][:, 1]) >= 0.049, f"Paw {paw} penetrated ground!"
    print(f"PASS test_human_to_quadruped_bilevel: scale={rep['scale']}, loss {rep['loss_start']} -> {rep['loss_end']}")


if __name__ == '__main__':
    test_human_to_shek_bilevel()
    test_human_to_quadruped_bilevel()
    print("ALL REACTOR TESTS PASSED")
