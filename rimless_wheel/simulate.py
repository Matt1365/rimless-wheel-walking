"""Hybrid simulation of the rimless wheel: continuous stance phases joined by impacts.

Two integrators are provided:

* ``simulate``       - adaptive Runge-Kutta (scipy ``solve_ivp``) with exact event
                       detection of the impact; this is the reference solution.
* ``simulate_euler`` - fixed-step explicit Euler with linear interpolation of the
                       impact instant; kept to show how a first-order method
                       biases the long-run gait.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp

from .model import RimlessWheel


@dataclass
class Trajectory:
    t: np.ndarray                 # sample times [s]
    theta: np.ndarray             # stance angle [rad]
    omega: np.ndarray             # stance angular velocity [rad/s]
    step: np.ndarray              # index of the stance spoke for every sample
    impact_times: np.ndarray      # time of every impact [s]
    impact_omegas: np.ndarray     # angular velocity right after every impact [rad/s]
    status: str = "running"       # "running" until t_final, or "rolled back"
    wheel: RimlessWheel = field(default_factory=RimlessWheel)

    def contact_points(self) -> np.ndarray:
        """World position of the stance contact point for every sample [m].

        The first contact is at the origin; every impact moves it one step down the slope.
        """
        w = self.wheel
        direction = np.array([np.cos(w.slope), -np.sin(w.slope)])
        return self.step[:, None] * w.step_length * direction

    def hub(self) -> np.ndarray:
        """World position of the hub for every sample [m]."""
        w = self.wheel
        offset = w.length * np.column_stack([np.sin(self.theta), np.cos(self.theta)])
        return self.contact_points() + offset


def _finish(t, th, om, st, it, io, status, wheel) -> Trajectory:
    return Trajectory(np.asarray(t), np.asarray(th), np.asarray(om), np.asarray(st, dtype=int),
                      np.asarray(it), np.asarray(io), status, wheel)


def simulate(wheel: RimlessWheel, omega0: float, t_final: float = 10.0,
             theta0: float | None = None, dt: float = 1e-3,
             rtol: float = 1e-10, atol: float = 1e-12) -> Trajectory:
    """Event-driven simulation; samples the solution every ``dt`` seconds."""
    theta = wheel.theta_start if theta0 is None else theta0
    omega, t, step = float(omega0), 0.0, 0

    def impact(_, x):
        return x[0] - wheel.theta_impact
    impact.terminal, impact.direction = True, 1

    def rolled_back(_, x):
        return x[0] - wheel.theta_start
    rolled_back.terminal, rolled_back.direction = True, -1

    T, TH, OM, ST, IT, IO = [t], [theta], [omega], [0], [], []
    while t < t_final:
        sol = solve_ivp(wheel.rhs, (t, t_final), [theta, omega], method="DOP853",
                        events=(impact, rolled_back), dense_output=True, rtol=rtol, atol=atol)
        t_end = sol.t[-1]
        grid = np.arange(t + dt, t_end, dt)
        if grid.size:
            x = sol.sol(grid)
            T += list(grid); TH += list(x[0]); OM += list(x[1]); ST += [step] * grid.size

        if sol.t_events[0].size:                      # next spoke hits the ground
            theta_m, omega_m = sol.y_events[0][0]
            T.append(t_end); TH.append(theta_m); OM.append(omega_m); ST.append(step)
            theta, omega = wheel.reset(theta_m, omega_m)
            step += 1
            T.append(t_end); TH.append(theta); OM.append(omega); ST.append(step)
            IT.append(t_end); IO.append(omega)
            t = t_end
        elif sol.t_events[1].size:                    # fell back onto the previous spoke
            theta_m, omega_m = sol.y_events[1][0]
            T.append(t_end); TH.append(theta_m); OM.append(omega_m); ST.append(step)
            return _finish(T, TH, OM, ST, IT, IO, "rolled back", wheel)
        else:                                         # reached t_final mid-stance
            T.append(t_end); TH.append(sol.y[0, -1]); OM.append(sol.y[1, -1]); ST.append(step)
            break
    return _finish(T, TH, OM, ST, IT, IO, "running", wheel)


def simulate_euler(wheel: RimlessWheel, omega0: float, t_final: float = 10.0,
                   dt: float = 1e-3, theta0: float | None = None) -> Trajectory:
    """Explicit Euler with linear interpolation of the impact instant inside a step."""
    theta = wheel.theta_start if theta0 is None else theta0
    omega, t, step = float(omega0), 0.0, 0
    T, TH, OM, ST, IT, IO = [t], [theta], [omega], [0], [], []

    while t < t_final:
        h = min(dt, t_final - t)
        acc = wheel.stance_acceleration(theta)
        theta_c, omega_c = theta + omega * h, omega + acc * h

        if theta_c >= wheel.theta_impact:
            h_i = h * (wheel.theta_impact - theta) / (theta_c - theta)
            theta_m, omega_m, t = wheel.theta_impact, omega + acc * h_i, t + h_i
            T.append(t); TH.append(theta_m); OM.append(omega_m); ST.append(step)
            theta, omega = wheel.reset(theta_m, omega_m)
            step += 1
            T.append(t); TH.append(theta); OM.append(omega); ST.append(step)
            IT.append(t); IO.append(omega)
        elif omega_c < 0 and theta_c <= wheel.theta_start:
            T.append(t + h); TH.append(theta_c); OM.append(omega_c); ST.append(step)
            return _finish(T, TH, OM, ST, IT, IO, "rolled back", wheel)
        else:
            theta, omega, t = theta_c, omega_c, t + h
            T.append(t); TH.append(theta); OM.append(omega); ST.append(step)
    return _finish(T, TH, OM, ST, IT, IO, "running", wheel)
