"""Lightweight geometry shared by Manager and WD."""

import math


def pixel_box(box):
    """Cover fractional detector coordinates without modifying the saved bbox."""
    x, y, right, bottom = box
    return [math.floor(x), math.floor(y), math.ceil(right), math.ceil(bottom)]


def _axis(start, end, size, config):
    length = end - start
    amount = config.padding_value
    if config.padding_unit == "percent":
        amount = length * amount / 100
    elif config.padding_unit == "fraction":
        amount *= length
    if not math.isfinite(amount):
        raise ValueError("WD padding too large")
    pad = math.ceil(amount)
    if config.edge_policy == "clip":
        return pad, max(0, start - pad), min(size, end + pad)
    desired = length + 2 * pad
    slack = size - desired
    origin = min(max(start - pad, min(0, slack)), max(0, slack))
    return pad, origin, origin + desired


def region_window(box, image_size, config):
    width, height = image_size
    x1, y1, x2, y2 = pixel_box(box)
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("bbox outside frame")
    px, left, right = _axis(x1, x2, width, config)
    py, top, bottom = _axis(y1, y2, height, config)
    size = (right - left, bottom - top)
    if config.edge_policy == "redistribute" and (
        max(size) > 16384 or math.prod(size) > 16777216
    ):
        raise ValueError(
            f"WD input too large: {size}, максимум 16384 по оси и 16777216 пикселей"
        )
    crop_bbox = [max(0, left), max(0, top), min(width, right), min(height, bottom)]
    return [left, top, right, bottom], crop_bbox, size, (px, py)
