# Rimless Wheel – Passive Dynamic Walking as a Hybrid System

![tests](https://github.com/Matt1365/rimless-wheel-walking/actions/workflows/tests.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

**Project type:** simulation and dynamics study · legged locomotion · hybrid dynamical systems · numerical methods

![Rimless wheel rolling down a slope next to its phase portrait](media/rimless_wheel.gif)

A wheel without a rim – just spokes – rolls down a gentle slope without any motor or controller.
It falls forward over the spoke on the ground, the next spoke hits the ground, the collision takes
energy out, gravity puts energy back in, and after a few steps the wheel settles into a steady
"walk". It is the simplest model of **passive dynamic walking** and contains the core ingredients of
every legged-robot model: continuous dynamics, discrete impacts, and a periodic gait whose stability
is analysed with a **Poincaré return map**.

This repository simulates the wheel as a hybrid system, derives the return map in closed form,
checks the simulation against it to 10⁻⁹, and shows how a first-order integrator quietly settles on
the wrong gait.

## Problem

| Symbol | Meaning | Value |
| --- | --- | --- |
| n | number of spokes | 8 |
| l | spoke length | 0.1 m |
| γ | ground slope | 0.08 rad (4.6°) |
| g | gravity | 9.81 m/s² |
| m | point mass at the hub | 1 kg (cancels out) |
| ω₀ | initial push | 6 rad/s |

Questions answered:

1. What are the equations of motion while one spoke is on the ground?
2. What happens to the state at the instant the next spoke hits the ground?
3. How do continuous phases and impacts combine into a simulation?
4. Does the motion settle into a periodic gait, how fast, and how does that gait depend on the wheel?

## Model

**Geometry.** Neighbouring spokes are 2α = 2π/n apart. θ is the angle of the stance spoke from the
vertical (positive = hub ahead of the contact point). A stance phase starts at θ = γ − α and ends
when the next spoke touches the ground at θ = γ + α.

**Stance phase (continuous).** The wheel is an inverted pendulum pivoting about the contact point:

$$ml^2\ddot\theta = mgl\sin\theta \quad\Rightarrow\quad \ddot\theta = \frac{g}{l}\sin\theta$$

**Impact (discrete).** The collision is inelastic and short, so angular momentum about the new
contact point is conserved. The state jumps:

$$\theta^+ = \theta^- - 2\alpha, \qquad \dot\theta^+ = \dot\theta^-\cos 2\alpha$$

With 8 spokes cos²2α = ½: **every step destroys half of the kinetic energy**.

**Return map.** Energy is conserved during stance, so the post-impact speed of step n+1 follows from
step n in closed form:

$$\omega_{n+1} = P(\omega_n) = \cos 2\alpha\,\sqrt{\omega_n^2 + \tfrac{2g}{l}\left[\cos(\gamma-\alpha) - \cos(\gamma+\alpha)\right]}$$

Its fixed point ω\* = P(ω\*) is the periodic gait:

$$\omega^* = \sqrt{\frac{\cos^2 2\alpha}{1-\cos^2 2\alpha}\,\frac{2g}{l}\left[\cos(\gamma-\alpha) - \cos(\gamma+\alpha)\right]}$$

Near ω\* the deviation shrinks by dP/dω = cos²2α = 0.5 per step, so the gait is stable. It exists
only if ω\* is large enough to carry the hub over the top of the spoke,
ω\* ≥ ω_min = √(2g/l · (1 − cos(γ − α))); otherwise the wheel rocks back and stops.

## Results

| Quantity | Value |
| --- | --- |
| fixed-point speed ω\* (after impact) | **3.4642 rad/s** |
| minimum speed to clear the top ω_min | 3.0845 rad/s |
| contraction per step | 0.5 |
| step length / step period | 76.5 mm / 0.327 s |
| average walking speed along the slope | 0.234 m/s |
| impacts in 10 s from ω₀ = 6 rad/s | 32 |
| final error, adaptive RK + event detection | 8 × 10⁻¹⁰ rad/s |
| final error, explicit Euler (dt = 1 ms) | 1.0 × 10⁻² rad/s |

### Stance angle and speed over time
The angle is a saw-tooth (one tooth per step); the speed rises during each stance, drops at every
impact, and the post-impact values approach ω\*.

![States over time](media/states.png)

### Return map, convergence and integrator error
(a) Cobweb of the return map from ω₀ = 6 rad/s: each orange step is one footfall. (b) With exact
event detection the error falls by exactly ×0.5 per step, as predicted. Explicit Euler follows at
first, then locks onto a **wrong** periodic gait about 0.01 rad/s too slow. (c) That bias halves when
the time step halves – first-order behaviour – so it never disappears at a practical step size.

![Return map and convergence](media/poincare.png)

### How the gait depends on the wheel
More spokes → smaller angle between spokes → gentler impacts → the wheel can walk on shallower
slopes and walks faster. The default wheel (8 spokes, γ = 0.08 rad) sits just above its threshold
slope of ≈ 0.068 rad (6 spokes need 0.178 rad, 12 spokes only 0.019 rad).

![Parameter study](media/parameter_study.png)

## Implementation notes

* **Hybrid simulation:** `scipy.integrate.solve_ivp` (DOP853, rtol 10⁻¹⁰) integrates each stance phase
  and stops on a terminal *event* θ = γ + α; the reset map is applied and integration restarts.
  A second event detects rolling back.
* **Reference Euler integrator** with linear interpolation of the impact instant, to quantify the
  bias of a fixed-step first-order scheme on a system with discrete jumps.
* **Closed-form analysis** of the return map, its stability and the step period (by quadrature),
  each verified against the simulation in the test suite.

## Run it

```bash
pip install -r requirements.txt
python scripts/make_figures.py      # regenerates media/ and results/summary.json
pytest                              # 11 tests
```

```python
from rimless_wheel import RimlessWheel, simulate

wheel = RimlessWheel(n_spokes=10, slope=0.1)
traj = simulate(wheel, omega0=5.0, t_final=5.0)
print(wheel.omega_star, traj.impact_omegas[-1], traj.status)
```

## Repository layout

```
rimless_wheel/   model (dynamics, impact, return map), simulate (event-based + Euler), plotting
scripts/         make_figures.py – all figures, the animation and results/summary.json
tests/           physics and numerics checks
media/           animation and figures
results/         summary.json with every number quoted above
```

## Background reading

* T. McGeer, "Passive Dynamic Walking", *International Journal of Robotics Research*, 1990.
* M. J. Coleman, A. Chatterjee, A. Ruina, "Motions of a rimless spoked wheel: a simple
  three-dimensional system with impacts", *Dynamics and Stability of Systems*, 1997.

## Licence

MIT © Mahdi Asqarian
