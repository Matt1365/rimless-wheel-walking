"""Rimless wheel: a minimal hybrid model of passive dynamic walking."""

from .model import RimlessWheel
from .simulate import Trajectory, simulate, simulate_euler

__all__ = ["RimlessWheel", "Trajectory", "simulate", "simulate_euler"]
__version__ = "1.0.0"
