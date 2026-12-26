"""The town map that the in-game plugin shows as minimap and full map: a north-up picture in its own .ytd."""
from __future__ import annotations

import numpy as np
import shapely
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import LineString, box

from . import rsc, textures
from .roads import RANK, stations

NAME = "rw2gta_chart"
SIZE = 2048
LAND, GREEN, WATER, PAVED, BUILDING, HOUSE = (52, 56, 58), (52, 74, 56), (58, 92, 122), (66, 69, 72), (96, 98, 102), (82, 84, 88)
TRACK = (128, 122, 116)
ROAD, MAIN, PATH, EDGE = (188, 190, 192), (238, 214, 150), (110, 112, 112), (34, 36, 38)


def extent(w):
    """Square around the map in local metres: x0, y0, x1, y1."""
    h = max(w.half_w, w.half_h)
    return -h, -h, h, h


def draw(w, size=SIZE) -> np.ndarray:
    x0, _, _, y1 = extent(w)
    f = size / (2 * y1)
    img = Image.new("RGB", (size, size), WATER)
    d = ImageDraw.Draw(img)
    at = lambda c: [((x - x0) * f, (y1 - y) * f) for x, y in np.asarray(c)[:, :2]]

    def fill(geom, colour, outline=None):
        for p in shapely.get_parts(geom):
            if p.geom_type != "Polygon" or p.area * f * f < 1:
                continue
            if p.interiors:                                  # holes: paint through a mask
                mask = Image.new("1", (size, size))
                m = ImageDraw.Draw(mask)
                m.polygon(at(p.exterior.coords), fill=1)
                for h in p.interiors:
                    if len(h.coords) > 3:
                        m.polygon(at(h.coords), fill=0)
                img.paste(colour, (0, 0), mask)
            else:
                d.polygon(at(p.exterior.coords), fill=colour, outline=outline)

    fill(w.extent, LAND)
    for a in w.areas:
        if a.cls in ("park", "forest", "wood", "golf_course", "cemetery", "recreation_ground", "pitch", "garden", "nature_reserve"):
            fill(a.poly, GREEN)
    if "parking" in w.layers:
        fill(w.layers["parking"], PAVED)
    if not w.water.is_empty:
        fill(w.water, WATER)
    for b in w.buildings:
        fill(b.poly, HOUSE if b.kind in ("house", "shed") else BUILDING, EDGE)
    roads = sorted((r for r in w.roads if not r.tunnel and len(r.line) > 1 and r.subclass != "driveway"), key=lambda r: RANK.get(r.cls, -1))
    for r in getattr(w, "rails", ()):
        if not r.tags.get("flush") and len(r.line) > 1:
            d.line(at(r.line), fill=TRACK, width=max(1, round(1.6 * f)))
    for grow in (2.0, 0.0):
        for r in roads:
            if not r.drivable:
                if not grow and r.subclass not in ("sidewalk", "crosswalk"):
                    d.line(at(r.line), fill=PATH, width=max(1, round(1.4 * f)))
                continue
            wide = max(2, round((r.width * 0.9 + grow) * f))
            colour = EDGE if grow else MAIN if RANK.get(r.cls, 0) >= 3 else ROAD
            d.line(at(r.line), fill=colour, width=wide, joint="curve")
            for x, y in (at(r.line)[0], at(r.line)[-1]):
                d.ellipse((x - wide / 2, y - wide / 2, x + wide / 2, y + wide / 2), fill=colour)
    _names(img, w, at, f)
    return np.asarray(img)


def _names(img, w, at, f):
    """Street names along the middle of their longest pieces, turned so that they read left to right."""
    font = ImageFont.load_default(size=max(16, round(9 * f)))
    longest: dict[str, tuple[float, np.ndarray]] = {}
    for r in w.roads:
        if r.name and r.drivable and not r.tunnel and len(r.line) > 1:
            line = LineString(r.line).intersection(w.extent)
            for g in shapely.get_parts(line):
                if g.geom_type == "LineString" and g.length > longest.get(r.name, (40.0,))[0]:
                    longest[r.name] = g.length, np.asarray(g.coords)[:, :2]
    placed = []
    for name, (length, line) in sorted(longest.items(), key=lambda q: -q[1][0]):
        s = stations(line)
        a, m, b = ([np.interp(length * t, s, line[:, i]) for i in (0, 1)] for t in (0.4, 0.5, 0.6))
        (ax, ay), (mx, my), (bx, by) = at((a, m, b))
        turn = np.degrees(np.arctan2(-(by - ay), bx - ax))
        turn = turn - 180 if turn > 90 else turn + 180 if turn <= -90 else turn
        x0, y0, x1, y1 = font.getbbox(name, stroke_width=2)
        if x1 - x0 > length * f * 1.3:
            continue
        tag = Image.new("RGBA", (int(x1 - x0) + 8, int(y1 - y0) + 8))
        ImageDraw.Draw(tag).text((4 - x0, 4 - y0), name, font=font, fill=(255, 255, 255, 255), stroke_width=2, stroke_fill=(20, 22, 24, 255))
        tag = tag.rotate(turn, expand=True, resample=Image.BICUBIC)
        spot = box(mx - tag.width / 2, my - tag.height / 2, mx + tag.width / 2, my + tag.height / 2)
        if any(spot.intersects(p) for p in placed):
            continue
        placed.append(spot)
        img.paste(tag, (round(mx - tag.width / 2), round(my - tag.height / 2)), tag)


def _shape(draw, size=64) -> tuple[int, int, str, list[bytes]]:
    """A white picture with a soft dark rim, as BC3: eight-step alpha in front of ordinary BC1 colour."""
    big = Image.new("L", (size * 4, size * 4))
    draw(ImageDraw.Draw(big), size * 4)
    shape = np.asarray(big.resize((size, size), Image.LANCZOS))
    inner = np.asarray(big.resize((size - 16, size - 16), Image.LANCZOS))
    white = np.zeros((size, size))
    white[10:size - 6, 8:size - 8] = inner
    return size, size, "BC3", [textures.bc3(np.dstack((white, white, white, shape)).astype(np.uint8))]


def _arrow(d, s):
    d.polygon([(x * s, y * s) for x, y in ((0.5, 0.06), (0.86, 0.9), (0.5, 0.7), (0.14, 0.9))], fill=255)


def _dot(d, s):
    d.ellipse((0.04 * s, 0.04 * s, 0.96 * s, 0.96 * s), fill=255)


def _pin(d, s):
    """Its point is at the middle of the lower edge."""
    d.ellipse((0.18 * s, 0.02 * s, 0.82 * s, 0.66 * s), fill=255)
    d.polygon([(x * s, y * s) for x, y in ((0.21, 0.47), (0.79, 0.47), (0.5, 0.99))], fill=255)
    d.ellipse((0.38 * s, 0.22 * s, 0.62 * s, 0.46 * s), fill=0)


def files(w, size=0) -> dict[str, bytes]:
    size = size or (SIZE if w.x1 - w.x0 <= 2100 else 2 * SIZE)          # large maps need more points, or alleys disappear
    return {f"{NAME}.ytd": rsc.ytd({"chart": textures.to_gta(draw(w, size))}), f"{NAME}_arrow.ytd": rsc.ytd({"arrow": _shape(_arrow), "dot": _shape(_dot), "pin": _shape(_pin)})}
