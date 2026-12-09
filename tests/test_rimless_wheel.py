import numpy as np
import pytest

from rimless_wheel import RimlessWheel, simulate, simulate_euler

W = RimlessWheel()


def test_geometry():
    assert W.alpha == pytest.approx(np.pi / 8)
    assert W.theta_impact - W.theta_start == pytest.approx(2 * W.alpha)
    assert W.step_length == pytest.approx(2 * 0.1 * np.sin(np.pi / 8))


def test_reset_map_switches_spoke_and_loses_half_the_energy():
    th, om = W.reset(W.theta_impact, 4.0)
    assert th == pytest.approx(W.theta_start)
    assert (om / 4.0) ** 2 == pytest.approx(0.5)        # cos^2(2 alpha) = 1/2 for 8 spokes


def test_fixed_point_is_a_fixed_point():
    assert float(W.poincare(W.omega_star)) == pytest.approx(W.omega_star, rel=1e-12)
    assert W.walks and 0 < W.contraction < 1


def test_simulation_matches_the_return_map():
    traj = simulate(W, 6.0, 5.0)
    predicted = W.poincare(traj.impact_omegas[:-1])
    np.testing.assert_allclose(predicted, traj.impact_omegas[1:], rtol=1e-8)


def test_converges_to_the_periodic_gait():
    traj = simulate(W, 6.0, 10.0)
    assert traj.status == "running"
    assert abs(traj.impact_omegas[-1] - W.omega_star) < 1e-7


def test_energy_is_conserved_during_stance():
    traj = simulate(W, 4.0, 0.12)                       # first stance phase only
    e = W.energy(traj.theta[traj.step == 0], traj.omega[traj.step == 0])
    assert np.ptp(e) < 1e-8


def test_step_period_matches_simulation():
    traj = simulate(W, W.omega_star, 3.0)
    assert np.diff(traj.impact_times)[-1] == pytest.approx(W.step_period, rel=1e-6)


def test_too_slow_rolls_back():
    traj = simulate(W, 0.9 * W.omega_min, 3.0)
    assert traj.status == "rolled back" and traj.impact_times.size == 0


def test_mass_does_not_change_the_motion():
    a = simulate(RimlessWheel(mass=1.0), 5.0, 2.0)
    b = simulate(RimlessWheel(mass=50.0), 5.0, 2.0)
    np.testing.assert_allclose(a.impact_omegas, b.impact_omegas)


def test_euler_bias_is_first_order():
    errs = [abs(simulate_euler(W, 6.0, 12.0, dt=d).impact_omegas[-1] - W.omega_star)
            for d in (2e-3, 1e-3)]
    assert errs[0] / errs[1] == pytest.approx(2.0, rel=0.1)


def test_flat_ground_does_not_walk():
    assert not RimlessWheel(slope=0.0).walks
