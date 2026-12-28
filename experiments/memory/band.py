"""Explicit target shared by training, validation, refits and outer scoring."""
import json

import demo
import numpy as np
from experiments.verified import score

BAND = "450 < |x| < 600"
OLD = "300 < |x| < 450"


def total(label):
    if not isinstance(label, dict):
        label = json.loads(label)
    x = np.abs(np.asarray(label["wavelength_spectrum_x"], dtype=float))
    y = np.asarray(label["wavelength_spectrum_y"], dtype=float)
    mask = (x > 450) & (x < 600)
    value = float(y[mask].sum())
    if not mask.any() or not np.isfinite(value) or value < 0:
        raise ValueError("Invalid intensity total")
    return value


def target(label):
    if label is None:
        return None
    return float(np.log10(100.0 + total(label)))


def truth(rows):
    return np.asarray([target(r["label"]) for r in rows], dtype=float)


def install_target():
    demo.model._label_target = target
    demo.truth = truth


def score_one(job):
    install_target()
    return score.score_one(job)
