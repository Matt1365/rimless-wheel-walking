"""Regenerate every figure and the animation in media/.

    python scripts/make_figures.py            # all figures + GIF
    python scripts/make_figures.py --no-gif   # skip the (slower) animation
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rimless_wheel import RimlessWheel, simulate                       # noqa: E402
from rimless_wheel.plotting import (animate, plot_parameter_study,      # noqa: E402
                                    plot_poincare, plot_states)

OMEGA0 = 6.0      # initial push [rad/s]
T_FINAL = 10.0    # simulated time [s]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-gif", action="store_true")
    args = parser.parse_args()

    media = ROOT / "media"
    media.mkdir(exist_ok=True)
    wheel = RimlessWheel()
    traj = simulate(wheel, OMEGA0, T_FINAL)

    plot_states(traj, media / "states.png")
    numbers = plot_poincare(wheel, OMEGA0, media / "poincare.png")
    plot_parameter_study(media / "parameter_study.png")
    if not args.no_gif:
        animate(traj, media / "rimless_wheel.gif", duration=8.0)

    summary = {
        "alpha_rad": wheel.alpha, "theta_start_rad": wheel.theta_start,
        "theta_impact_rad": wheel.theta_impact, "omega_min": wheel.omega_min,
        "omega_star": wheel.omega_star, "contraction_per_step": wheel.contraction,
        "step_length_m": wheel.step_length, "step_period_s": wheel.step_period,
        "walking_speed_m_s": wheel.walking_speed, "impacts_in_10s": int(traj.impact_times.size),
        **numbers,
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
