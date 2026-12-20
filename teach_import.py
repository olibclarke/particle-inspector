# SPDX-License-Identifier: AGPL-3.0-only
"""Adapted for Particle Inspector from Live Picker (teach_import.py, a71517e)."""


def _centre(row, factor, fx, fy):
    """Map native pixel centres to Teach corner coordinates."""
    if not (0 <= fx < 1 and 0 <= fy < 1):
        return None
    height, width = row["native_shape"]
    x, y = (fx*width + .5) / factor, (fy*height + .5) / factor
    h, w = row["shape"]
    if x < w and y < h:
        return x, y
    # Binning discards incomplete rows and columns. Never clip picks to the edge.
    return None
