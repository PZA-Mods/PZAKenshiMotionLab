# Unit tests for motionlab.amor (AMOR airborne trajectory optimizer). Author: PZA. GPLv3.
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from motionlab import amor, mathx as mx


def _synthetic_body(T, tuck_profile):
    """Build synthetic biped role positions in pelvis frame with a tuck profile in [0, 1]."""
    tuck = np.asarray(tuck_profile, dtype=np.float64)
    pos = {}
    pos['hips'] = np.zeros((T, 3))
    pos['chest'] = np.column_stack([np.zeros(T), 0.45 - 0.10 * tuck, 0.12 * tuck])
    pos['neck'] = np.column_stack([np.zeros(T), 0.58 - 0.12 * tuck, 0.16 * tuck])
    pos['head'] = np.column_stack([np.zeros(T), 0.72 - 0.14 * tuck, 0.20 * tuck])
    for side, s in (('l_', 1.0), ('r_', -1.0)):
        pos[side + 'shoulder'] = np.column_stack([np.full(T, 0.18 * s), 0.48 - 0.10 * tuck, 0.10 * tuck])
        pos[side + 'elbow'] = np.column_stack([np.full(T, (0.35 - 0.15 * tuck) * s), 0.35 - 0.15 * tuck, 0.18 * tuck])
        pos[side + 'hand'] = np.column_stack([np.full(T, (0.50 - 0.32 * tuck) * s), 0.20 - 0.10 * tuck, 0.28 * tuck])
        pos[side + 'thigh'] = np.column_stack([np.full(T, 0.10 * s), np.full(T, -0.05), np.zeros(T)])
        pos[side + 'knee'] = np.column_stack([np.full(T, 0.12 * s), -0.45 + 0.55 * tuck, 0.32 * tuck])
        pos[side + 'foot'] = np.column_stack([np.full(T, 0.10 * s), -0.88 + 0.85 * tuck, 0.15 * tuck])
        pos[side + 'toe'] = np.column_stack([np.full(T, 0.10 * s), -0.92 + 0.85 * tuck, 0.15 * tuck + 0.12])
    return pos


def test_body_inertia_tuck():
    T = 10
    tuck = np.linspace(0.0, 1.0, T)
    c_body, I_body = amor.compute_body_inertia(_synthetic_body(T, tuck))
    assert c_body.shape == (T, 3)
    assert I_body.shape == (T, 3, 3)
    for t in range(T):
        # Symmetric positive definite
        assert np.allclose(I_body[t], I_body[t].T, atol=1e-9)
        eig = np.linalg.eigvalsh(I_body[t])
        assert np.all(eig > 0.0), f"Non-PD inertia at {t}: {eig}"
    # Pitch inertia I_xx must shrink noticeably when tucked
    assert I_body[-1, 0, 0] < 0.7 * I_body[0, 0, 0], (
        f"Expected tuck to reduce pitch inertia: {I_body[0,0,0]:.4f} -> {I_body[-1,0,0]:.4f}"
    )
    print(f"PASS test_body_inertia_tuck: I_xx {I_body[0,0,0]:.4f} -> {I_body[-1,0,0]:.4f}")


def test_homotopy_backflip_recovery():
    """Corrupt the middle 40% of a 2*pi backflip with wild HMR-style noise; AMOR must recover 2*pi spin."""
    T = 36
    dt = 1.0 / 30.0
    tuck = np.sin(np.linspace(0.0, np.pi, T)) ** 2 * 0.6
    c_body, I_body = amor.compute_body_inertia(_synthetic_body(T, tuck))

    # Ground-truth constant angular momentum L_true along pitch (-X) axis
    L_true = np.array([-0.65, 0.0, 0.0])
    q_gt = np.zeros((T, 4))
    q_gt[0] = mx.q_identity()
    for t in range(1, T):
        R = mx.q_to_m3(q_gt[t - 1])
        I_w = R @ I_body[t - 1] @ R.T
        w = np.linalg.solve(I_w, L_true)
        q_gt[t] = mx.q_mul(mx.q_exp(w * dt), q_gt[t - 1])
        q_gt[t] /= np.linalg.norm(q_gt[t])

    # Ground-truth parabolic CoM
    ts = np.arange(T) * dt
    g = np.array([0.0, -9.81, 0.0])
    c_gt = np.array([0.0, 1.0, 0.0])[None, :] + ts[:, None] * np.array([0.0, 5.5, 1.2])[None, :] + 0.5 * (ts[:, None] ** 2) * g[None, :]
    tau_gt = np.array([c_gt[t] - mx.q_to_m3(q_gt[t]) @ c_body[t] for t in range(T)])

    # Corrupt middle frames [11..24] with severe orientation flips & translation jitter
    rng = np.random.default_rng(42)
    q_noisy = q_gt.copy()
    tau_noisy = tau_gt + rng.normal(0.0, 0.08, size=tau_gt.shape)
    for t in range(11, 25):
        rand_rot = mx.q_exp(rng.normal(0.0, 1.8, size=3))
        q_noisy[t] = mx.q_mul(rand_rot, q_gt[t])

    q_star, tau_star, rep = amor.refine_airborne_trajectory(
        q_noisy, tau_noisy, c_body, I_body, dt=dt, gravity=g, known_gravity=True
    )
    print("Backflip report:", rep)
    assert rep['L_std_after'] < 0.15 * rep['L_std_before'], f"Expected big L_std drop: {rep}"
    assert rep['com_g_err'] < 1e-4, f"Expected exact parabolic CoM: {rep}"

    # Verify total accumulated pitch angle is close to ground truth (not collapsed to 0)
    w_gt = amor.angular_velocity(q_gt, dt)
    w_st = amor.angular_velocity(q_star, dt)
    ang_gt = float(np.sum(w_gt[:, 0]) * dt)
    ang_st = float(np.sum(w_st[:, 0]) * dt)
    assert abs(ang_st - ang_gt) < 0.8, f"Total spin mismatch: gt={ang_gt:.2f} rad, opt={ang_st:.2f} rad"
    print(f"PASS test_homotopy_backflip_recovery: spin gt={ang_gt:.2f} rad, recovered={ang_st:.2f} rad, L_std {rep['L_std_before']} -> {rep['L_std_after']}")


def test_tuck_spin_conservation():
    """Verify angular velocity increases during mid-air tuck to conserve L = I * omega."""
    T = 30
    dt = 1.0 / 30.0
    tuck = np.sin(np.linspace(0.0, np.pi, T)) ** 2
    c_body, I_body = amor.compute_body_inertia(_synthetic_body(T, tuck))

    # Start with naive constant-angular-velocity spin (violates L conservation when tucking!)
    w0 = np.array([-5.0, 0.0, 0.0])
    q_naive = np.array([mx.q_exp(w0 * (t * dt)) for t in range(T)])
    ts = np.arange(T) * dt
    tau_naive = np.column_stack([np.zeros(T), 1.0 + 4.5 * ts - 4.905 * ts * ts, 1.0 * ts])

    q_star, tau_star, rep = amor.refine_airborne_trajectory(
        q_naive, tau_naive, c_body, I_body, dt=dt, lam_seg=0.0005, lam_smooth=0.01
    )
    w_star = amor.angular_velocity(q_star, dt)
    speed_ends = 0.5 * (abs(w_star[0, 0]) + abs(w_star[-1, 0]))
    speed_mid = abs(w_star[len(w_star) // 2, 0])
    assert rep['L_std_after'] < 0.35 * rep['L_std_before'], f"L_std did not drop enough: {rep}"
    assert speed_mid > speed_ends * 1.15, f"Expected mid-air tuck speedup: ends={speed_ends:.2f}, mid={speed_mid:.2f}"
    print(f"PASS test_tuck_spin_conservation: speed ends={speed_ends:.2f} -> tuck={speed_mid:.2f} rad/s, L_std {rep['L_std_before']} -> {rep['L_std_after']}")


if __name__ == '__main__':
    test_body_inertia_tuck()
    test_homotopy_backflip_recovery()
    test_tuck_spin_conservation()
    print("ALL AMOR TESTS PASSED")
