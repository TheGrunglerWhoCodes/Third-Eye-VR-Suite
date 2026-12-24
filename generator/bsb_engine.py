"""Backward-compatible wrapper forwarding Bigscreen Beyond calls to `conformal_engine.py`.

All closed-loop conformal headset CAD generation (Bigscreen Beyond 1 / 2 / 2e, Valve Index,
Meta Quest 2 / 3 / 3S) now lives in the unified, profile-driven `generator/conformal_engine.py`.
"""
from __future__ import annotations

from .conformal_engine import (
    _eval_bsb_z_front,
    build_fast_conformal_preview_stl as build_fast_bsb_preview_stl,
    generate_conformal_interface as generate_bsb_interface,
    load_conformal_grid,
)


def _load_bsb_grid() -> dict:
    return load_conformal_grid("bsb2e")


__all__ = [
    "_eval_bsb_z_front",
    "_load_bsb_grid",
    "build_fast_bsb_preview_stl",
    "generate_bsb_interface",
]
