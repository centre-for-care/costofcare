"""Recover interval rectangles from the archived Matplotlib effect figures."""
import re

import numpy as np
import pandas as pd


def vector_panels(page):
    """Read clipping rectangles, coefficient locations and CI paths in PDF points."""
    content = page.read_contents().decode("latin1")
    blocks = re.split(r"(?<!\S)q ([-\d. ]+) re W n ", content)[1:]
    panels = {}
    for box, drawing in zip(blocks[::2], blocks[1::2]):
        style, _, commands = drawing.partition("\n\n")
        clip = tuple(map(float, box.split()))
        markers, bounds = panels.setdefault(clip, ([], []))
        if ("0.1960784314" in style or "0.8352941176" in style) and " rg" in style:
            path = commands.split("\nh\n", 1)[0]
            corners = re.findall(r"^([\d.-]+) ([\d.-]+) [ml]$", path, re.MULTILINE)
            if len(corners) == 4:
                (left, low), (right, _), (_, high), _ = corners
                bounds.append(((float(left) + float(right)) / 2, float(low), float(high)))
        elif ("0.368627451" in style or "0.6196078431" in style) and " RG" in style:
            symbols = re.search(r"\nq\n((?:1 0 0 1 [-\d.]+ [-\d.]+ cm /M\d+ Do\n)+)Q", commands)
            if symbols:
                moves = re.findall(r"1 0 0 1 ([-\d.]+) ([-\d.]+) cm", symbols[1])
                markers.extend(np.cumsum(np.asarray(moves, dtype=float), axis=0))
    return [
        (clip, np.array(sorted(markers, key=lambda xy: xy[0])), np.array(sorted(bounds)))
        for clip, (markers, bounds) in sorted(panels.items(), key=lambda item: (-item[0][1], item[0][0]))
        if markers and bounds
    ]


def published_intervals(panel, means):
    """Convert vector coordinates to pounds after matching every published coefficient."""
    _, markers, rectangles = panel
    scale, offset = np.polyfit(means, markers[:, 1], 1)
    np.testing.assert_allclose(scale * means + offset, markers[:, 1], rtol=0, atol=2e-9)
    np.testing.assert_allclose(rectangles[:, 0], markers[:, 0], rtol=0, atol=1e-6)
    bounds = (rectangles[:, 1:] - offset) / scale
    return pd.DataFrame(bounds, index=means.index, columns=["low_ci", "high_ci"])
