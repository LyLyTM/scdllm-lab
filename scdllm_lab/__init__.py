"""Toy simulation of semi-continuous diffusion LLMs (SC-dLLM)."""

from .core import Config, Result, calibration_bins, implied_passes, simulate

__all__ = ["Config", "Result", "calibration_bins", "implied_passes", "simulate"]
__version__ = "0.1.0"
