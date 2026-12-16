# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Paths and configurations for project-owned assets."""

from pathlib import Path

_PACKAGE_ASSETS_DIR = Path(__file__).resolve().parent

Z_LAB_ASSETS_DIR = _PACKAGE_ASSETS_DIR / "data"
"""Path to project-owned asset data."""
if not Z_LAB_ASSETS_DIR.is_dir():
    Z_LAB_ASSETS_DIR = _PACKAGE_ASSETS_DIR.parents[2] / "assets"
