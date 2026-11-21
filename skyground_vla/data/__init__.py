"""Datasets. Every loader returns samples in one schema, so models, training and metrics never depend on a dataset:

    {"dataset": str, "split": str,
     "sensors": {"rgb": path, "tir": path, ...},   # one image file per sensor, co-registered
     "expr": str,                                   # the referring expression
     "targets": [[x1, y1, x2, y2], ...],            # original pixels; [] means nothing matches
     ...}                                           # dataset metadata

Adding a dataset: see the recipe in docs/architecture.md.
"""

import os

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")

__all__ = ["ROOT", "load"]


def load(name: str, split: str) -> list[dict]:
    """Samples of one split of one dataset."""
    if name == "refdrone":
        from skyground_vla.data import refdrone

        return refdrone.load(split)
    if name == "dvref":
        from skyground_vla.data import dvref

        return dvref.load(split)
    if name == "m3ot":
        from skyground_vla.data import m3ot

        return m3ot.load(split)
    if name == "d5probe":
        from skyground_vla.data import d5probe

        return d5probe.load(split)
    if name == "d6expert":
        from skyground_vla.data import d6expert

        return d6expert.load(split)
    if name in ("d6dagger", "d6dagger2"):
        from skyground_vla.data import d6expert

        rounds = 2 if name == "d6dagger2" else 1
        return d6expert.load(split, d6expert.RUNS + d6expert.DAGGER[:rounds])
    raise ValueError(f"unknown dataset: {name}")
