"""Figures and the rolling animation."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.optimize import brentq

from .model import RimlessWheel
from .simulate import Trajectory, simulate, simulate_euler

BLUE, ORANGE, RED, GREY, INK = "#2563eb", "#ea580c", "#dc2626", "#9ca3af", "#111827"
GROUND = "#8b5e34"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)


def _sample(traj: Trajectory, times: np.ndarray) -> np.ndarray:
    """Index of the last sample at or before each requested time."""
    return np.clip(np.searchsorted(traj.t, times, side="right") - 1, 0, traj.t.size - 1)


def animate(traj: Trajectory, path: str, fps: int = 25, duration: float | None = None,
            window: float = 0.55) -> None:
    """Write a GIF: the wheel rolling down the slope next to its phase portrait."""
    w = traj.wheel
    duration = traj.t[-1] if duration is None else min(duration, traj.t[-1])
    idx = _sample(traj, np.arange(0, duration, 1 / fps))
    hub, foot = traj.hub(), traj.contact_points()
    down = np.array([np.cos(w.slope), -np.sin(w.slope)])

    fig, (ax, ph) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.patch.set_facecolor("white")

    # left: the wheel on the slope (camera follows the hub)
    ax.set_aspect("equal"); ax.axis("off")
    s = np.linspace(-1, traj.step.max() + 6, 2) * w.step_length
    ax.plot(s * down[0], s * down[1], color=GROUND, lw=3, zorder=1)
    ax.fill_between(s * down[0], s * down[1], s * down[1] - 1, color=GROUND, alpha=0.12, zorder=0)
    contacts = ax.scatter([], [], s=14, color=GROUND, zorder=2)
    trail, = ax.plot([], [], color=BLUE, lw=1.2, alpha=0.5, zorder=2)
    spokes = [ax.plot([], [], color=INK, lw=2.2, solid_capstyle="round", zorder=3)[0]
              for _ in range(w.n_spokes)]
    hub_dot = plt.Circle((0, 0), 0.012, color=BLUE, zorder=4); ax.add_patch(hub_dot)
    flash = plt.Circle((0, 0), 0.02, fill=False, color=RED, lw=2, zorder=5); ax.add_patch(flash)
    label = ax.text(0.02, 0.97, "", transform=ax.transAxes, va="top", family="monospace", fontsize=9)
    ax.set_title("Rimless wheel rolling down a slope", fontsize=11)

    # right: phase portrait building up, converging to the limit cycle
    ph.plot(traj.theta, traj.omega, color=GREY, lw=0.6, alpha=0.5)
    for th in (w.theta_start, w.theta_impact):
        ph.axvline(th, color=GREY, ls=":", lw=1)
    ph.axhline(w.omega_star, color=ORANGE, ls="--", lw=1, label=r"fixed point $\omega^*$")
    path_line, = ph.plot([], [], color=BLUE, lw=1.4)
    dot, = ph.plot([], [], "o", color=BLUE, ms=6)
    imp = ph.scatter([], [], s=18, color=ORANGE, zorder=4, label="post-impact speed")
    ph.set_xlabel(r"stance angle $\theta$ [rad]"); ph.set_ylabel(r"angular velocity $\dot\theta$ [rad/s]")
    ph.set_title("Phase portrait", fontsize=11); ph.legend(loc="lower left", fontsize=8, frameon=False)
    _style(ph)
    fig.tight_layout()

    def frame(k):
        i = idx[k]
        h, f, th, n = hub[i], foot[i], traj.theta[i], traj.step[i]
        for j, line in enumerate(spokes):
            a = th - 2 * w.alpha * j
            tip = h - w.length * np.array([np.sin(a), np.cos(a)])
            line.set_data([h[0], tip[0]], [h[1], tip[1]])
            line.set_color(BLUE if j == 0 else INK)
        hub_dot.center = h
        recent = traj.impact_times[(traj.impact_times <= traj.t[i]) & (traj.impact_times > traj.t[i] - 0.06)]
        flash.center = f
        flash.set_visible(bool(recent.size))
        trail.set_data(hub[: i + 1, 0], hub[: i + 1, 1])
        past = np.arange(n + 1)[:, None] * w.step_length * down
        contacts.set_offsets(past)
        ax.set_xlim(h[0] - window / 2, h[0] + window / 2)
        ax.set_ylim(h[1] - 0.17, h[1] + 0.12)
        label.set_text(f"t = {traj.t[i]:5.2f} s\nsteps = {n:3d}\nspeed = {traj.omega[i]:4.2f} rad/s")
        path_line.set_data(traj.theta[: i + 1], traj.omega[: i + 1])
        dot.set_data([th], [traj.omega[i]])
        done = traj.impact_times <= traj.t[i]
        imp.set_offsets(np.column_stack([np.full(done.sum(), w.theta_start), traj.impact_omegas[done]])
                        if done.any() else np.empty((0, 2)))
        return spokes + [hub_dot, flash, trail, contacts, label, path_line, dot, imp]

    anim = FuncAnimation(fig, frame, frames=len(idx), blit=False)
    anim.save(path, writer=PillowWriter(fps=fps), dpi=80)
    plt.close(fig)


def plot_states(traj: Trajectory, path: str) -> None:
    w = traj.wheel
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
    axes[0].plot(traj.t, traj.theta, color=BLUE, lw=1.2)
    for th in (w.theta_start, w.theta_impact):
        axes[0].axhline(th, color=GREY, ls=":", lw=1)
    axes[0].set_ylabel(r"$\theta$ [rad]")
    axes[0].set_title("Stance angle: a saw-tooth, one tooth per step")
    axes[1].plot(traj.t, traj.omega, color=BLUE, lw=1.2)
    axes[1].scatter(traj.impact_times, traj.impact_omegas, s=12, color=ORANGE, zorder=3,
                    label="right after each impact")
    axes[1].axhline(w.omega_star, color=ORANGE, ls="--", lw=1, label=r"$\omega^*$")
    axes[1].set_ylabel(r"$\dot\theta$ [rad/s]"); axes[1].set_xlabel("time [s]")
    axes[1].set_title("Angular velocity: gravity speeds it up, every impact slows it down")
    axes[1].legend(frameon=False, fontsize=8)
    for a in axes:
        _style(a)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_poincare(wheel: RimlessWheel, omega0: float, path: str) -> dict:
    """Cobweb of the return map, convergence of both integrators, Euler error vs time step."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

    # (a) cobweb
    ax = axes[0]
    w_grid = np.linspace(wheel.omega_min, 6.5, 300)
    ax.plot(w_grid, wheel.poincare(w_grid), color=BLUE, label=r"$P(\omega)$")
    ax.plot(w_grid, w_grid, color=GREY, ls="--", lw=1, label=r"$\omega_{n+1}=\omega_n$")
    x = omega0
    for _ in range(8):
        y = float(wheel.poincare(x))
        ax.plot([x, x, y], [x, y, y], color=ORANGE, lw=1)
        x = y
    ax.plot(wheel.omega_star, wheel.omega_star, "o", color=ORANGE)
    ax.axvspan(0, wheel.omega_min, color=RED, alpha=0.08)
    ax.text(wheel.omega_min * 0.99, 6.2, "rolls back", ha="right", fontsize=8, color=RED)
    ax.set_xlim(2.5, 6.5); ax.set_ylim(2.5, 6.5)
    ax.set_xlabel(r"$\omega_n$ [rad/s]"); ax.set_ylabel(r"$\omega_{n+1}$ [rad/s]")
    ax.set_title("(a) Return map: cobweb from $\\omega_0$ = %.0f rad/s" % omega0)
    ax.legend(frameon=False, fontsize=8, loc="lower right")

    # (b) convergence of the post-impact speed
    ax = axes[1]
    ref = simulate(wheel, omega0, 10.0)
    eul = simulate_euler(wheel, omega0, 10.0, dt=1e-3)
    ax.semilogy(np.abs(ref.impact_omegas - wheel.omega_star), "o-", ms=3, color=BLUE,
                label="adaptive RK + event detection")
    ax.semilogy(np.abs(eul.impact_omegas - wheel.omega_star), "s-", ms=3, color=ORANGE,
                label="explicit Euler, dt = 1 ms")
    n = np.arange(ref.impact_omegas.size)
    ax.semilogy(n, (abs(ref.impact_omegas[0] - wheel.omega_star)) * wheel.contraction**n,
                color=GREY, ls=":", label=r"theory: error $\times\,\cos^2 2\alpha$ per step")
    ax.set_xlabel("step n"); ax.set_ylabel(r"$|\omega_n-\omega^*|$ [rad/s]")
    ax.set_title("(b) Convergence to the periodic gait")
    ax.legend(frameon=False, fontsize=8)

    # (c) Euler bias vs time step
    ax = axes[2]
    dts = np.array([4e-3, 2e-3, 1e-3, 5e-4, 2.5e-4, 1.25e-4])
    bias = np.array([abs(simulate_euler(wheel, omega0, 12.0, dt=d).impact_omegas[-1] - wheel.omega_star)
                     for d in dts])
    ax.loglog(dts * 1e3, bias, "s-", color=ORANGE, label="explicit Euler")
    ax.loglog(dts * 1e3, bias[0] * dts / dts[0], color=GREY, ls=":", label="slope 1 (first order)")
    ax.axhline(abs(ref.impact_omegas[-1] - wheel.omega_star), color=BLUE, ls="--", lw=1,
               label="adaptive RK + events")
    ax.set_xticks(dts * 1e3, [f"{d*1e3:g}" for d in dts]); ax.minorticks_off()
    ax.set_xlabel("time step [ms]"); ax.set_ylabel(r"final $|\omega-\omega^*|$ [rad/s]")
    ax.set_title("(c) Euler settles on a wrong gait")
    ax.legend(frameon=False, fontsize=8)

    for a in axes:
        _style(a)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    return {"rk_error": float(abs(ref.impact_omegas[-1] - wheel.omega_star)),
            "euler_error_1ms": float(abs(eul.impact_omegas[-1] - wheel.omega_star)),
            "euler_dts": dts.tolist(), "euler_bias": bias.tolist()}


def plot_parameter_study(path: str, length: float = 0.1, g: float = 9.81) -> None:
    """Gait speed over slope for several spoke counts; where no gait exists the line stops."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    slopes = np.linspace(0.005, 0.4, 120)
    colors = plt.cm.viridis(np.linspace(0.1, 0.85, 4))
    for n, c in zip((6, 8, 10, 12), colors):
        onset = brentq(lambda s: RimlessWheel(n, length, s, g).omega_star
                       - RimlessWheel(n, length, s, g).omega_min, 1e-4, 1.0)
        grid = np.sort(np.append(slopes, onset * (1 + 1e-9)))
        ws = [RimlessWheel(n, length, s, g) for s in grid]
        star = np.array([x.omega_star if x.walks else np.nan for x in ws])
        axes[0].plot(grid, star, color=c, label=f"{n} spokes")
        speed = np.array([x.walking_speed if x.walks else np.nan for x in ws])
        axes[1].plot(grid, speed, color=c, label=f"{n} spokes")
        axes[0].axvline(onset, color=c, ls=":", lw=0.8)
    axes[0].set_xlabel(r"slope $\gamma$ [rad]"); axes[0].set_ylabel(r"$\omega^*$ [rad/s]")
    axes[0].set_title("(a) Post-impact speed of the periodic gait\n(dotted: smallest slope that sustains rolling)")
    axes[1].set_xlabel(r"slope $\gamma$ [rad]"); axes[1].set_ylabel("average speed along the slope [m/s]")
    axes[1].set_title("(b) Walking speed of the periodic gait")
    for a in axes:
        _style(a); a.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
