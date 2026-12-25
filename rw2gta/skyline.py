"""What large maps show in the distance: one very simple model for every 300 m, with a single picture for all of it.

Only the blocks around the player are loaded in full. Beyond that the game draws these: a coarse sheet of ground with the view from above
on it, and buildings as boxes whose walls take a window pattern from the lower edge of the same picture. They lie a little inside
the real ones, so nothing flickers where both are drawn for a while.
"""
from __future__ import annotations

import functools
from types import SimpleNamespace

import numpy as np
import shapely
from PIL import Image, ImageDraw
from shapely.geometry import box

from . import climate, plans
from .mesh import MeshBuilder, triangulate
from .styles import Look

SIDE = 300.0                 # metres of a block
SIZE, GROUND = 512, 448      # picture, and the rows of it that show the ground; walls are below
SWATCH = 64
STEP = 25.0
SINK, INSET = 0.5, 0.4       # metres below the real ground and inside the real walls
LIGHT = (0.85, 0.02, 0.47, 1.0)
SMALL = 28.0                 # square metres of the smallest building shown
WATER, CROWN = (70, 92, 104), np.array((62, 82, 44))


def cells(core) -> list:
    """Squares of about 300 m that fill a part of the map."""
    x0, y0, x1, y1 = core.bounds
    nx, ny = max(1, round((x1 - x0) / SIDE)), max(1, round((y1 - y0) / SIDE))
    xs, ys = np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1)
    return [box(xs[i], ys[j], xs[i + 1], ys[j + 1]) for j in range(ny) for i in range(nx)]


@functools.lru_cache(maxsize=None)
def _tone(name: str, c) -> tuple[int, int, int]:
    """Mean colour of a material."""
    from .pipeline import make_texture
    return tuple(int(v) for v in np.asarray(make_texture(name, c), float)[..., :3].mean((0, 1)))


def _roof(plan) -> str:
    return "b_r_" + (plan.look.skin if plan.wings or plan.sheet or plan.attic else plan.look.deck)


def _walls(tones) -> np.ndarray:
    """The strip with eight walls, each eight storeys of windows high and wide."""
    out = np.zeros((SIZE - GROUND, SIZE, 3), np.uint8)
    y, x = np.mgrid[0:SWATCH, 0:SWATCH] % 8
    pane = (x >= 2) & (x < 6) & (y >= 2) & (y < 6)
    for k, tone in enumerate(tones):
        wall = np.where(pane[..., None], np.array(tone) * 0.45 + (12, 16, 22), tone)
        out[:, k * SWATCH:(k + 1) * SWATCH] = np.clip(wall, 0, 255)
    return out


def _picture(w, cell, made, tones, trees) -> np.ndarray:
    x0, y0, x1, y1 = cell.bounds
    fx, fy = SIZE / (x1 - x0), GROUND / (y1 - y0)
    c, img = climate.of(w), Image.new("RGB", (SIZE, GROUND), _tone("grass", climate.of(w)))
    d = ImageDraw.Draw(img)
    at = lambda q: list(zip(((q[:, 0] - x0) * fx).tolist(), ((y1 - q[:, 1]) * fy).tolist()))
    near = cell.buffer(2)
    parts = []
    for p in w.strata.patches:
        if p.geom.intersects(near):
            tone = WATER if p.lake else _tone(p.material, c)
            parts += [(q, tone) for q in shapely.get_parts(p.geom) if q.geom_type == "Polygon" and q.intersects(near)]
    # the patches do not overlap, so one that lies in a hole of another is the smaller of the two
    for q, tone in sorted(parts, key=lambda v: -shapely.Polygon(v[0].exterior).area):
        d.polygon(at(shapely.get_coordinates(q.exterior)), fill=tone)
    for x, y, r in trees:
        tone = tuple((CROWN + 9 * np.sin((x * 7.1 + y * 3.3, x * 5.7, y * 4.9))).astype(int).tolist())
        d.ellipse(((x - x0 - r) * fx, (y1 - y - r) * fy, (x - x0 + r) * fx, (y1 - y + r) * fy), fill=tone)
    for p in made:
        d.polygon(at(shapely.get_coordinates(p.b.poly.exterior)), fill=_tone(_roof(p), c))
    grain = np.random.default_rng(3).normal(0, 5, (GROUND, SIZE, 1))
    return np.vstack((np.clip(np.asarray(img) + grain, 0, 255).astype(np.uint8), _walls(tones)))


def _low(w, x, y, reach=STEP / 2):
    """Lowest ground around each point, so that the sheet never comes up through the real ground. Banks stay where they are:
    a dry point does not look at the bed of the water next to it."""
    o = np.array((-1.0, -0.5, 0.0, 0.5, 1.0)) * reach
    x, y = np.asarray(x, float)[..., None, None] + o[:, None], np.asarray(y, float)[..., None, None] + o
    x, y = np.clip(x, w.x0, w.x1), np.clip(y, w.y0, w.y1)
    z = w.sample(w.dem, x, y)
    wet = w.sample(w.land, x, y) - z > 0.3
    dry = ~wet[..., 2:3, 2:3]
    return np.where(dry & wet, np.inf, z).min((-2, -1)) - SINK


def _sheet(w, cell, name, mb) -> None:
    x0, y0, x1, y1 = cell.bounds
    nx, ny = round((x1 - x0) / STEP), round((y1 - y0) / STEP)
    xs, ys = np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1)
    gx, gy = np.meshgrid(xs, ys)
    z = _low(w, gx, gy)
    # at the border of the map it runs down below the sea
    for border, side, axis in ((x0 <= w.x0 + 0.01, 0, 1), (x1 >= w.x1 - 0.01, -1, 1), (y0 <= w.y0 + 0.01, 0, 0), (y1 >= w.y1 - 0.01, -1, 0)):
        if border:
            line = lambda a: np.expand_dims(np.take(a, side, axis), axis)
            away = 60.0 if side else -60.0
            join = lambda a, more: np.concatenate((a, more) if side else (more, a), axis)
            gx, gy, z = join(gx, line(gx) + (away if axis == 1 else 0)), join(gy, line(gy) + (away if axis == 0 else 0)), join(z, line(z) * 0 - 8.0)
    ny, nx = gx.shape
    u = np.clip((gx - x0) / (x1 - x0), 0.004, 0.996)
    v = np.clip((y1 - gy) / (y1 - y0), 0.004, 0.99) * GROUND / SIZE
    i = np.arange((ny - 1) * nx).reshape(ny - 1, nx)[:, :-1].ravel()
    tris = np.concatenate((np.column_stack((i, i + 1, i + nx + 1)), np.column_stack((i, i + nx + 1, i + nx))))
    mb.add(name, np.column_stack((gx.ravel(), gy.ravel(), z.ravel())), np.column_stack((u.ravel(), v.ravel())), tris, color=LIGHT, collide=None)


def _boxes(w, cell, made, swatch, name, mb) -> None:
    x0, y0, x1, y1 = cell.bounds
    for p in made:
        b = p.b
        flat = shapely.simplify(b.poly.buffer(-INSET, join_style="mitre"), 1.2)
        if flat.geom_type != "Polygon" or flat.is_empty or flat.area < SMALL * 0.6:
            flat = shapely.minimum_rotated_rectangle(b.poly).buffer(-INSET, join_style="mitre")
            if flat.geom_type != "Polygon" or flat.is_empty:
                continue
        flat = shapely.geometry.polygon.orient(shapely.Polygon(flat.exterior), 1.0)
        ring = shapely.get_coordinates(flat.exterior)[:-1]
        ground = float(w.height(*b.poly.representative_point().coords[0]))
        rise = max((q.rise for q in p.wings), default=0.0) if p.wings else p.sheet.rise if p.sheet else 0.0
        low, top = ground + (b.min_height if p.raised else -1.5), ground + b.height - 0.5 * rise - INSET
        if top - low < 1.5:
            continue
        a, c = ring, np.roll(ring, -1, 0)
        long, n = np.hypot(*(c - a).T), len(ring)
        high = np.clip((top - low) / 26.0, 0.12, 0.96)
        wide = np.clip(np.maximum(np.round(long / 3.2), 1) / 8, 0.125, 0.96)
        u0, v1 = (swatch[id(p)] + 0.02) * SWATCH / SIZE, (SIZE - 1) / SIZE
        v0 = v1 - high * SWATCH / SIZE
        pos = np.stack([np.column_stack((q, np.full(n, z))) for q, z in ((a, low), (c, low), (c, top), (a, top))], 1)
        uv = np.stack([np.column_stack(np.broadcast_arrays(u, v)) for u, v in
                       ((np.full(n, u0), v1), (u0 + wide * SWATCH / SIZE, v1), (u0 + wide * SWATCH / SIZE, v0), (np.full(n, u0), v0))], 1)
        base = np.arange(n)[:, None] * 4
        out = np.column_stack(((c - a)[:, 1], (a - c)[:, 0], np.zeros(n)))
        mb.add(name, pos.reshape(-1, 3), uv.reshape(-1, 2), np.concatenate((base + (0, 1, 2), base + (0, 2, 3))),
               normals=np.repeat(out, 4, axis=0), color=(0.6, 0.02, 0.47, 1.0), collide=None)
        xy, tris = triangulate(flat)
        if len(tris):
            uv = np.column_stack((np.clip((xy[:, 0] - x0) / (x1 - x0), 0.002, 0.998), np.clip((y1 - xy[:, 1]) / (y1 - y0), 0.002, 0.99) * GROUND / SIZE))
            mb.add(name, np.column_stack((xy, np.full(len(xy), top))), uv, tris, normals=np.tile((0.0, 0, 1), (len(xy), 1)), color=LIGHT, collide=None)


def _bridges(w, cell, name, mb) -> None:
    """Decks as ribbons; the picture has the road on them."""
    x0, y0, x1, y1 = cell.bounds
    for d in w.strata.decks:
        if not d.road.drivable or not d.outline.intersects(cell):
            continue
        s = np.linspace(0, d.line.length, max(2, round(d.line.length / 20)) + 1)
        c = shapely.get_coordinates(shapely.line_interpolate_point(d.line, s))[:, :2]
        t = np.gradient(c, axis=0)
        t /= np.maximum(np.hypot(*t.T), 1e-6)[:, None]
        side = np.column_stack((-t[:, 1], t[:, 0])) * (d.edge - 0.3)
        z = d.z(*c.T) - SINK
        mid = (c[:-1] + c[1:]) / 2
        k = np.flatnonzero((mid[:, 0] >= x0) & (mid[:, 0] < x1) & (mid[:, 1] >= y0) & (mid[:, 1] < y1))
        if len(k):
            pos = np.concatenate((np.column_stack((c + side, z)), np.column_stack((c - side, z))))
            uv = np.tile((7.1 * SWATCH / SIZE, (GROUND + 0.5) / SIZE), (len(pos), 1))
            n = len(c)
            mb.add(name, pos, uv, np.concatenate((np.column_stack((k + n, k + n + 1, k + 1)), np.column_stack((k + n, k + 1, k)))), color=LIGHT, collide=None)


def build(w, prefix: str):
    """[(name, cell, mesh, picture)] for the squares of `w.core`. Needs the finished ground, buildings and trees of `w`."""
    c, out = climate.of(w), []
    plain = Look(wall="stucco_grey", deck="flat_light")      # stadiums, tanks and the like have no plan
    every = plans.all_plans(w)[1] + [SimpleNamespace(b=b, look=plain, wings=(), sheet=None, attic=None, raised=b.min_height > 2) for b in w.buildings if b.special]
    spots = shapely.points([p.b.poly.representative_point().coords[0] for p in every]) if every else np.array([], object)
    placed = [(x, y, 0.22 * h * s) for kind, _, x, y, _, s, h in getattr(w, "placed", ()) if kind == "tree"]
    xy = np.array([t[:2] for t in placed]).reshape(-1, 2)
    for k, cell in enumerate(cells(w.core)):
        name, mb = f"{prefix}_x{k}", MeshBuilder()
        made = [every[i] for i in np.flatnonzero(shapely.intersects(cell, spots))] if len(spots) else []
        made = [p for p in made if p.b.poly.area >= SMALL]
        x0, y0, x1, y1 = cell.bounds
        tall = [placed[i] for i in np.flatnonzero((xy[:, 0] > x0 - 5) & (xy[:, 0] < x1 + 5) & (xy[:, 1] > y0 - 5) & (xy[:, 1] < y1 + 5))]
        count: dict = {}
        for p in made:
            tone = _tone("b_w_" + p.look.wall, c)
            count[tone] = count.get(tone, 0) + p.b.height
        tones = sorted(count, key=lambda t: -count[t])[:7]   # the last field is asphalt for bridges
        swatch = {id(p): int(np.argmin([np.abs(np.subtract(_tone("b_w_" + p.look.wall, c), t)).sum() for t in tones])) for p in made} if tones else {}
        _sheet(w, cell, name, mb)
        _boxes(w, cell, made, swatch, name, mb)
        _bridges(w, cell, name, mb)
        road = _tone("road", c)
        picture = _picture(w, cell, made, tones + [road] * (8 - len(tones)), tall)
        out.append((name, cell, mb, picture))
    return out
