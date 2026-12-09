"""Rimless wheel: parameters, stance dynamics, impact map and analytic Poincaré map.

Convention
----------
theta is the angle of the stance spoke measured from gravity's vertical,
positive when the hub is ahead of the contact point (downhill). The ground is
inclined by the slope angle gamma and falls in the +x direction.

A stance phase starts at theta = gamma - alpha and ends when the next spoke
touches the ground at theta = gamma + alpha, where 2*alpha is the angle
between neighbouring spokes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad


@dataclass(frozen=True)
class RimlessWheel:
    n_spokes: int = 8
    length: float = 0.1     # spoke length l [m]
    slope: float = 0.08     # ground slope gamma [rad]
    g: float = 9.81         # gravitational acceleration [m/s^2]
    mass: float = 1.0       # point mass at the hub [kg]; cancels out of the dynamics

    def __post_init__(self):
        if self.n_spokes < 3:
            raise ValueError("a rimless wheel needs at least 3 spokes")
        if self.length <= 0 or self.g <= 0:
            raise ValueError("spoke length and gravity must be positive")

    # --- geometry -----------------------------------------------------
    @property
    def alpha(self) -> float:
        """Half of the angle between neighbouring spokes [rad]."""
        return np.pi / self.n_spokes

    @property
    def theta_start(self) -> float:
        """Stance angle right after an impact [rad]."""
        return self.slope - self.alpha

    @property
    def theta_impact(self) -> float:
        """Stance angle at which the next spoke touches the ground [rad]."""
        return self.slope + self.alpha

    @property
    def step_length(self) -> float:
        """Distance along the slope between two consecutive contact points [m]."""
        return 2 * self.length * np.sin(self.alpha)

    # --- continuous dynamics ------------------------------------------
    def stance_acceleration(self, theta):
        """Inverted-pendulum dynamics about the contact point: m l^2 thdd = m g l sin(th)."""
        return (self.g / self.length) * np.sin(theta)

    def rhs(self, t, x):
        """State-space form x = [theta, theta_dot] for ODE solvers."""
        theta, omega = x
        return [omega, self.stance_acceleration(theta)]

    def energy(self, theta, omega):
        """Mechanical energy per unit mass relative to the contact point [J/kg]."""
        return 0.5 * self.length**2 * omega**2 + self.g * self.length * np.cos(theta)

    # --- impact -------------------------------------------------------
    @property
    def impact_factor(self) -> float:
        """Velocity ratio across an inelastic impact (angular momentum about the new contact)."""
        return np.cos(2 * self.alpha)

    def reset(self, theta_minus, omega_minus):
        """Impact map: switch to the new stance spoke and lose speed."""
        return theta_minus - 2 * self.alpha, omega_minus * self.impact_factor

    # --- return map ---------------------------------------------------
    @property
    def stance_gain(self) -> float:
        """Increase of omega^2 over one full stance phase [rad^2/s^2]."""
        return (2 * self.g / self.length) * (np.cos(self.theta_start) - np.cos(self.theta_impact))

    @property
    def omega_min(self) -> float:
        """Smallest post-impact speed that carries the hub over the top (theta = 0) [rad/s]."""
        return float(np.sqrt((2 * self.g / self.length) * (1 - np.cos(self.theta_start))))

    def poincare(self, omega):
        """Post-impact speed after the next step, omega_{n+1} = P(omega_n).

        Returns nan if the wheel does not reach the next impact (rolls back).
        """
        omega = np.asarray(omega, dtype=float)
        nxt = self.impact_factor * np.sqrt(omega**2 + self.stance_gain)
        return np.where(omega >= self.omega_min, nxt, np.nan)

    @property
    def omega_star(self) -> float:
        """Fixed point of the Poincaré map: the speed of the periodic rolling gait [rad/s]."""
        c2 = self.impact_factor**2
        return float(np.sqrt(c2 * self.stance_gain / (1 - c2)))

    @property
    def walks(self) -> bool:
        """True if the periodic gait exists, i.e. the fixed point clears the top."""
        return self.omega_star >= self.omega_min

    @property
    def contraction(self) -> float:
        """Slope of the return map at the fixed point; |dP/dw| < 1 means the gait is stable."""
        return self.impact_factor**2  # P(w)^2 = c^2 (w^2 + E)  ->  dP/dw = c^2 w / P = c^2 at w*

    @property
    def step_period(self) -> float:
        """Duration of one stance phase on the periodic gait [s]."""
        if not self.walks:
            return float("nan")
        k, w2 = 2 * self.g / self.length, self.omega_star**2
        integrand = lambda th: 1.0 / np.sqrt(w2 + k * (np.cos(self.theta_start) - np.cos(th)))
        return quad(integrand, self.theta_start, self.theta_impact)[0]

    @property
    def walking_speed(self) -> float:
        """Average speed along the slope on the periodic gait [m/s]."""
        return self.step_length / self.step_period
