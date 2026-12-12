"""Adaptation methods applied to a frozen, pretrained source model.

* ``fit_temperature``: temperature scaling (fixes calibration, keeps the ranking).
* ``fit_linear_probe``: retrain only the classification head on target labels.
"""

from .linear_probe import fit_linear_probe
from .temperature import fit_temperature

__all__ = ["fit_temperature", "fit_linear_probe"]
