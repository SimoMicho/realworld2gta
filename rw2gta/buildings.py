"""Procedural buildings from real footprints: a detailed version for close up and a cheap one for far away.

`plans` decides the shape, `elevations` models the facades, `roofs` the pitched roofs, `styles` the look
and `facades` the textures. The cheap version doubles as the collision shape of the detailed one, so only
its walls and roofs (and in the detailed one steps, porches and balconies) carry a collision material.
"""
from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import Point, Polygon

from . import boats, night, people, plans, roofs, rooms, special, styles, supports
from .elevations import Elevation, Opening, bay_texture, mouldings
from .facades import cell, pattern
from .mesh import MeshBuilder
from .plans import Plan, Site, Tier
from .shapes import Frame, Sink, arch, flat_face, offset, offset_ok, ring_box
from .world import World


def _wall_top(plan: Plan, tier: Tier, edge, last: bool):
    """Upper edge of a wall as (s, z) points: level, or following a sheet roof."""
    ln = edge.length
    if plan.sheet and last:
        return [(t * ln, tier.top + h) for t, h in plan.sheet.top(edge.a, edge.b)]
    top = tier.top + (plan.parapet if not plan.wings else 0.0)
    return [(0.0, top), (ln, top)]


# ---------------------------------------------------------------- roofs

def _gable_wall(plan: Plan, detail: bool, collide=None):
    look = plan.look
    mat = "b_w_" + (look.gable or look.wall)
    if pattern(mat) == "curtain":
        mat = "b_w_concrete_light"

    def draw(_side, f: Frame, outline):
        hole = roofs.attic_opening(outline, round_top=look.arch == "round" or plan.kind == "religious") if detail and plan.kind != "industrial" else None
        if not hole:
            f.wall(mat, outline, collide=collide)
            return
        line, (s0, z0, s1, z1) = hole
        f.wall(mat, outline, [line])
        e = _Loose(plan, f)
        e._fill(Opening(s0, z0, s1, z1, "win", rise=(s1 - s0) / 2 if len(line) > 4 else 0.0))
    return draw


class _Loose(Elevation):
    """Just enough of an Elevation to fill one opening in a gable or a dormer."""

    def __init__(self, plan: Plan, f: Frame):
        tier = plan.tiers[-1]
        edge = plans.Edge(np.array(f.at(0, 0)[:2]), np.array(f.at(f.length, 0)[:2]), (0, 0), np.inf, -np.inf)
        super().__init__(f.sink, None, plan, tier, edge, 7, False, True)
        self.f = f


def _pitched(sink: Sink, plan: Plan, detail: bool):
    look, top = plan.look, plan.z + plan.tiers[-1].top
    skin, trim = "b_r_" + look.skin, "b_t_" + look.trim
    collide = None if detail else "ROOF_TILE"
    if plan.sheet:
        roofs.cover(sink, plan.sheet, plan.tiers[-1].rings[0], top, skin, trim, look.over if detail else 0.0, detail, collide)
        return
    shape = look.roof if look.roof in ("gambrel", "mansard") else ""
    for wg in plan.wings:
        roofs.wing(sink, wg, top, skin, trim, shape, look.over, min(0.3, look.over), detail, collide, _gable_wall(plan, detail, None if detail else "CONCRETE"))
    if not detail:
        return
    main, rnd = plan.wings[0], plan.rnd(99)
    slope = main.rise / main.half
    if look.chimney == "yes" and main.length > 5 and not shape:
        s, d = main.length * rnd.choice((0.2, 0.3, 0.72, 0.8)), main.half * rnd.choice((-0.3, 0.3, 0.12))
        _chimney(sink, main, s, d, top + main.rise - abs(d) * slope, look.wall if pattern("b_w_" + look.wall) in ("brick", "ashlar", "rubble") else rnd.choice(("brick_red", "brick_dark", "brick_brown")))
    if look.dormers == "yes" and slope > 0.6 and main.rise > 2.5 and not shape and main.length > 6 and plan.kind != "religious":
        n = min(4, int((main.length - 2) / 3.2))
        room = main.half if "hip" in main.ends else 0.9
        for side in (1, -1):
            edge_street = min((e.street for e in plan.tiers[-1].edges[0] if _faces(main, side, e)), default=np.inf)
            if edge_street > 30 and side < 0:
                continue
            for i in range(n):
                s = main.length * (i + 0.5) / n
                if room < s < main.length - room and not _covered(plan, main.at(s, side * main.half * 0.7)):
                    roofs.dormer(sink, main, s, side, top, "b_w_" + look.wall, skin, trim, lambda f, ln, h: _dormer_front(plan, f, ln, h))


def _faces(w: roofs.Wing, side: int, e) -> bool:
    out = (w.a0 + w.a1 - w.b0 - w.b1) * side
    n = np.array(((e.b - e.a)[1], -(e.b - e.a)[0]))
    return out @ n > 0.9 * np.linalg.norm(out) * np.linalg.norm(n)


def _covered(plan: Plan, p) -> bool:
    return any(Polygon([w.a0, w.a1, w.b1, w.b0]).buffer(0.9).contains(Point(p)) for w in plan.wings[1:])


def _dormer_front(plan: Plan, f: Frame, ln, h):
    line = [(0.17, 0.12), (ln - 0.17, 0.12), (ln - 0.17, h - 0.12), (0.17, h - 0.12)]
    f.wall("b_w_" + plan.look.wall, [(0, 0), (ln, 0), (ln, h), (0, h)], [line])
    _Loose(plan, f)._fill(Opening(*line[0], *line[2], "win", column=plan.seed % 4), plain=True)


def _chimney(sink, w, s, d, z, wall):
    a, b = w.at(s - 0.35, d), w.at(s + 0.35, d)
    f = Frame(sink, a, b, z)
    f.box("b_w_" + wall, 0, -0.9, -0.28, f.length, 1.25, 0.28, "fklr")
    f.box("b_t_concrete", -0.06, 1.25, -0.34, f.length + 0.06, 1.37, 0.34, "fklrtb")
    for k in (0.2, 0.5):
        f.box("b_t_bronze", k - 0.09, 1.37, -0.09, k + 0.09, 1.66, 0.09, "fklrt")


def _flat(sink: Sink, plan: Plan, tier: Tier, last: bool, hole, detail: bool):
    """Parapet, coping and roof deck; `hole` is the outline of the tier standing on this one."""
    look, z = plan.look, plan.z + tier.top
    collide = None if detail else "ROOF_FELT"
    if plan.attic and last:
        return _attic(sink, plan, tier, z, detail)
    if plan.crown and last:
        return _crown(sink, plan, tier.rings[0], z, None if detail else "ROOF_TILE")
    height = plan.parapet
    inner = [offset_ok(r, -0.28) for r in tier.rings]
    if any(r is None for r in inner):
        inner, height = None, 0.0
    area = Polygon(tier.rings[0], tier.rings[1:]) if inner is None else Polygon(inner[0], inner[1:])
    if not area.is_valid:
        area = area.buffer(0)
    deck = area.difference(Polygon(hole).buffer(-0.02)) if hole is not None else area
    flat_face(sink, "b_r_" + look.deck, deck, z + (0.0 if inner else plan.parapet), collide)
    if inner is None:
        return
    wall = "b_w_" + (look.wall if pattern("b_w_" + look.wall) != "curtain" else "concrete_dark")
    for ring, back in zip(tier.rings, inner):
        ring_box(sink, wall, back, ring, z, z + height, "k", None if detail else "CONCRETE")
        if detail:
            ring_box(sink, "b_t_" + (look.trim if look.trim != "wood" else "dark"), offset(ring, -0.33), offset(ring, 0.05), z + height, z + height + 0.09, "fktb")
        else:
            ring_box(sink, wall, back, ring, z, z + height, "t", "CONCRETE")
    if detail:
        _rooftop(sink, plan, deck, z)


CROWNS = {"pyramidal": [(1, 0), (0, 1)], "cone": [(1, 0), (0, 1)], "dome": [(np.cos(a), np.sin(a)) for a in np.linspace(0, np.pi / 2, 7)],
          "shikhara": [(1, 0), (0.97, 0.22), (0.86, 0.45), (0.68, 0.68), (0.44, 0.87), (0.2, 0.96), (0.26, 0.97), (0.26, 1.0), (0, 1.06)],
          "onion": [(1, 0), (0.98, 0.15), (0.86, 0.33), (0.6, 0.52), (0.3, 0.68), (0.1, 0.82), (0, 1)]}


def _crown(sink: Sink, plan: Plan, ring, z, collide, crown=None, skin=""):
    """Domes, onions and pyramids: the outline shrinks towards its middle on the way up."""
    shape, high = crown or plan.crown
    mid = np.asarray(Polygon(ring).centroid.coords[0])
    size = np.hypot(*(np.roll(ring, -1, 0) - ring).T)
    along = np.concatenate(([0], np.cumsum(size)))
    skin = skin or "b_r_" + (plan.look.skin if not plan.look.skin.startswith("tile") or shape == "pyramidal" else "seam_grey")
    reach, run = float(np.hypot(*(ring - mid).T).max()), 0.0
    for (k0, h0), (k1, h1) in zip(CROWNS[shape][:-1], CROWNS[shape][1:]):
        a, b = mid + (ring - mid) * k0, mid + (ring - mid) * k1
        up = float(np.hypot((k0 - k1) * reach, (h1 - h0) * high))
        for i in range(len(ring)):
            j = (i + 1) % len(ring)
            u0, u1 = along[i], along[i + 1]
            if u1 - u0 < 0.02:
                continue
            pts = [(*a[i], z + h0 * high), (*a[j], z + h0 * high), (*b[j], z + h1 * high), (*b[i], z + h1 * high)]
            uv = [(u0, -run), (u1, -run), (u1, -run - up), (u0, -run - up)]
            if k1 < 1e-6:
                pts, uv = pts[:3], uv[:3]
            sink.face(skin, pts, uv, collide)
        run += up


def _attic(sink: Sink, plan: Plan, tier: Tier, z, detail: bool):
    """Steep storey under a nearly flat top, as on the boulevards of Paris: zinc, dormers, chimney walls on the party walls."""
    look, rnd, high = plan.look, plan.rnd(17), plans.ATTIC[1]
    skin, wall, collide = "b_r_" + look.skin, "b_w_" + look.wall, None if detail else "ROOF_TILE"
    win = f"b_win_{look.frame}"
    for ring, inner, edges in zip(tier.rings, plan.attic, tier.edges):
        for i, e in enumerate(edges):
            j = (i + 1) % len(ring)
            if e.length < 0.05:
                continue
            f = Frame(sink, e.a, e.b, z)
            local = [((p - ring[i]) @ np.array(f.u), (p - ring[i]) @ np.array(f.n)) for p in (inner[j], inner[i])]
            (s1, d1), (s0, d0) = local
            party = min(d0, d1) > -0.05
            f.quad(wall if party else skin, (0, 0, 0), (e.length, 0, 0), (s1, high, d1), (s0, high, d0), None, "CONCRETE" if party and not detail else collide)
            if not detail:
                continue
            if party:
                if e.length > 6:                             # a wall of flues with clay pots
                    a, b = e.length * 0.3, e.length * 0.3 + min(3.2, e.length * 0.4)
                    f.box("b_w_brick_buff" if rnd.random() < 0.4 else wall, a, high, -0.62, b, high + 1.3, -0.06, "fklrt")
                    for s in np.arange(a + 0.25, b - 0.1, 0.42):
                        f.box("b_r_tile_red", s - 0.09, high + 1.3, -0.43, s + 0.09, high + 1.65, -0.25, "t")
                        f.box("b_w_stucco_terracotta", s - 0.09, high + 1.3, -0.43, s + 0.09, high + 1.65, -0.25, "fklr")
                continue
            if e.street > 40 and not e.front or min(d0, d1) > -0.6:
                continue
            n = int((e.length - 1.2) / look.bay + 0.5) if e.length > 2.6 else 0
            for k in range(n):
                s, w = e.length * (k + 0.5) / n, 0.62
                back = lambda h: -plans.ATTIC[0] * h / high
                for side in (-1, 1):                         # cheeks end on the slope
                    p = [(s + side * w, 0.35, -0.12), (s + side * w, 2.2, back(2.2)), (s + side * w, 2.2, -0.12)]
                    if side < 0:
                        p = [p[0], p[2], p[1]]
                    sink.face("b_t_" + look.trim, [f.at(*q) for q in p], [(q[2], -q[1]) for q in p])
                f.front("b_t_" + look.trim, s - w, 0.3, s + w, 2.2, -0.12)
                f.front(win, s - w + 0.14, 0.45, s + w - 0.14, 2.05, -0.1, cell(win, k % 2, 2))
                f.box(skin, s - w - 0.1, 2.2, back(2.2) - 0.1, s + w + 0.1, 2.3, 0.0, "t")
                f.box("b_t_" + look.trim, s - w - 0.1, 2.2, back(2.2) - 0.1, s + w + 0.1, 2.3, 0.0, "flr")
    flat_face(sink, skin, Polygon(plan.attic[0], plan.attic[1:]), z + high, collide)


def _rooftop(sink: Sink, plan: Plan, deck, z):
    """Stair house, air handling units, vents, skylights and, in old American cities, water tanks."""
    rnd = plan.rnd(int(z * 10))
    floors, tall = plan.b.floors, plan.tiers[-1].top > 14
    room = deck.buffer(-1.2)
    if room.is_empty or deck.area < 45:
        return
    taken = []
    e = plan.tiers[0].edges[0][0]
    u = (e.b - e.a) / max(e.length, 0.1)

    def place(wide, deep):
        x0, y0, x1, y1 = room.bounds
        for _ in range(14):
            c = np.array((rnd.uniform(x0, x1), rnd.uniform(y0, y1)))
            n = np.array((u[1], -u[0]))
            spot = Polygon([c + u * a * wide / 2 + n * b * deep / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            if room.contains(spot) and not any(spot.distance(t) < 0.6 for t in taken):
                taken.append(spot)
                return Frame(sink, c - u * wide / 2, c + u * wide / 2, z)
        return None

    wall = plan.look.wall if pattern("b_w_" + plan.look.wall) != "curtain" else "concrete_dark"
    if floors >= 3 and deck.area > 110 and plan.kind != "religious" and (f := place(3.0, 4.2)):
        f.box("b_w_" + wall, 0, 0, -2.1, 3.0, 2.5, 2.1, "fklr", "CONCRETE")
        f.box("b_t_grey", -0.1, 2.5, -2.2, 3.1, 2.65, 2.2, "fklrt", "CONCRETE")
        f.front("b_door", 1.0, 0.05, 1.9, 2.1, 2.12, cell("b_door", 4, 1))
    if tall and plan.where in ("us", "us_midwest") and plan.kind != "office" and rnd.random() < 0.55 and (f := place(3.0, 3.0)):
        _tank(f)
    if plan.kind not in ("house", "shed", "religious"):
        for _ in range(min(6, int(deck.area / 130) + (deck.area > 70))):
            wide, high = rnd.uniform(1.4, 2.8), rnd.uniform(0.9, 1.5)
            if f := place(wide, 1.5):
                f.box("b_hvac", 0, 0.2, -0.75, wide, high, 0.75, "fklrt")
                f.box("b_t_dark", 0.1, 0, -0.65, wide - 0.1, 0.2, 0.65, "fklr")
    if plan.where in ("south_asia", "latin", "desert", "tropic", "levant", "med") and plan.kind not in ("shed", "religious", "industrial"):
        for _ in range(rnd.choice((1, 1, 2, 3)) if deck.area > 60 else 1):
            if f := place(1.5, 1.5):
                _cistern(f, rnd.choice({"south_asia": ("black", "black", "black", "white"), "latin": ("blue", "blue", "black"), "levant": ("white", "white", "black")}.get(plan.where, ("white", "blue", "black"))))
    for _ in range(min(5, 1 + int(deck.area / 120))):
        if f := place(0.4, 0.4):
            f.box("b_t_steel", 0, 0, -0.2, 0.4, rnd.uniform(0.5, 0.9), 0.2, "fklrt")


def _cistern(f: Frame, tone: str):
    """Plastic water tank on a low stand, as on every other roof between Mexico and Manila."""
    c, n, mat = f.at(0.75, 0, 0), 8, "b_t_" + tone
    f.box("b_t_concrete", 0.05, 0, -0.7, 1.45, 0.35, 0.7, "fklrt")
    p = lambda k, z, r: (c[0] + np.cos(k * 2 * np.pi / n) * r, c[1] + np.sin(k * 2 * np.pi / n) * r, c[2] + z)
    for r0, z0, r1, z1 in ((0.62, 0.35, 0.62, 1.45), (0.62, 1.45, 0.25, 1.68)):
        for k in range(n):
            f.sink.face(mat, [p(k, z0, r0), p(k + 1, z0, r0), p(k + 1, z1, r1), p(k, z1, r1)], [(0, 0), (0.4, 0), (0.4, -1), (0, -1)])
    f.sink.face(mat, [p(k, 1.68, 0.25) for k in range(n)], [p(k, 0, 0.25)[:2] for k in range(n)])


def _tank(f: Frame):
    c, n = np.array(f.at(1.5, 0, 0)), 10
    ring = [(np.cos(t) * 1.35, np.sin(t) * 1.35) for t in np.linspace(0, 2 * np.pi, n, endpoint=False)]
    for a in (0.6, 2.4):
        for d in (-0.9, 0.9):
            f.box("b_t_dark", a - 0.09, 0, d - 0.09, a + 0.09, 2.2, d + 0.09, "fklr")
    p = lambda k, z, r=1.0: (c[0] + ring[k % n][0] * r, c[1] + ring[k % n][1] * r, c[2] + z)
    for k in range(n):
        s = 0.83
        f.sink.face("b_t_wood", [p(k, 2.2), p(k + 1, 2.2), p(k + 1, 5.0), p(k, 5.0)], [(k * s, 0), (k * s + s, 0), (k * s + s, -2.8), (k * s, -2.8)])
        f.sink.face("b_t_darkwood", [p(k, 5.0, 1.08), p(k + 1, 5.0, 1.08), (c[0], c[1], c[2] + 6.1)], [(0, 0), (s, 0), (s / 2, -1.4)])
    f.sink.face("b_t_dark", [p(-k, 2.2) for k in range(n)], ring)


# ---------------------------------------------------------------- churches

def _church_tower(plan: Plan):
    """(frame corners, side, height) of the tower at the entrance, or None."""
    edge = next(e for e in plan.tiers[0].edges[0] if e.front)
    kind = styles.faith(plan.b, plan.where) if plan.kind == "religious" else ""
    if kind in ("temple", "hall"):
        return None
    if plan.kind != "religious" or plan.b.parent or plan.crown or plan.tiers[-1].top < (2.4 if kind == "mosque" else 3.5) or edge.length < (4 if kind == "mosque" else 6) or plan.b.poly.area < (60 if kind == "mosque" else 140):
        return None
    side = float(np.clip(edge.length * 0.36, 3.2, 7.0)) if kind == "church" else 2.4
    u = (edge.b - edge.a) / edge.length
    n = np.array((u[1], -u[0]))
    mid = (edge.a + edge.b) / 2 + n * 0.7
    if kind == "mosque":                                     # a minaret at the corner
        mid = edge.a + u * side / 2
    a = mid - u * side / 2
    ring = np.array([a, a + u * side, a + u * side - n * side, a - n * side])
    rise = plan.wings[0].rise if plan.wings else 0.0
    if kind == "mosque":
        return ring, side, plan.tiers[-1].top * 1.3 + 9.0
    return ring, side, (plan.tiers[-1].top + rise) * 1.12 + 3.5


def _shrine(sink: Sink, plan: Plan, detail: bool):
    """The dome of a mosque or the tower of an Indian temple, in the middle of a flat roof."""
    if plan.kind != "religious" or plan.b.parent or plan.crown or plan.wings or plan.sheet or plan.b.poly.area < 60:
        return
    kind = styles.faith(plan.b, plan.where)
    if kind not in ("mosque", "temple"):
        return
    body, z = Polygon(plan.tiers[-1].rings[0], plan.tiers[-1].rings[1:]), plan.z + plan.tiers[-1].top
    c = body.centroid if body.buffer(-1.5).contains(body.centroid) else body.representative_point()
    r = min(c.distance(body.boundary) * 0.72, 0.28 * body.area ** 0.5, 9.0)
    if r < 1.2:
        return
    n = 16 if kind == "mosque" else 4
    e = plan.tiers[0].edges[0][0]
    turn = np.arctan2(*(e.b - e.a)[::-1]) + np.pi / n
    ring = np.array([(c.x + r * np.cos(turn + a), c.y + r * np.sin(turn + a)) for a in np.arange(n) * 2 * np.pi / n])
    wall, collide = "b_w_" + plan.look.wall, None if detail else "CONCRETE"
    drum = 0.35 * r + 0.6
    for i in range(n):
        f = Frame(sink, ring[i], ring[(i + 1) % n], z)
        f.front(wall, 0, 0, f.length, drum, 0.0, None, collide)
    if kind == "mosque":
        _crown(sink, plan, ring, z + drum, collide, ("dome", r), "b_r_" + ("seam_green", "seam_grey", "flat_light", "flat_light")[plan.seed % 4])
    else:
        _crown(sink, plan, ring, z + drum, collide, ("shikhara", 2.3 * r), wall)


def _tower(sink: Sink, plan: Plan, detail: bool):
    got = _church_tower(plan)
    if not got:
        return
    ring, side, high = got
    look = plan.look
    wall, trim = "b_w_" + look.wall, "b_t_" + look.trim
    collide = None if detail else "CONCRETE"
    for i in range(4):
        f = Frame(sink, ring[i], ring[(i + 1) % 4], plan.z)
        holes = []
        if detail:
            holes = [Opening(side / 2 - 0.55, high - 3.2, side / 2 + 0.55, high - 0.9, "louvre", 0.55)]
            if i == 0:
                holes += [Opening(side / 2 - 0.95, 0.0, side / 2 + 0.95, 3.3, "gate", 0.95), Opening(side / 2 - 0.5, 4.6, side / 2 + 0.5, 7.2, "win", 0.5)][:2 if high > 11 else 1]
        outline = [(0, plan.low - 0.4), (side, plan.low - 0.4), (side, high), (0, high)]
        f.wall(wall, outline, [arch(o.s0, o.z0, o.s1, o.z1, o.rise) for o in holes], collide)
        e = _Loose(plan, f)
        for o in holes:
            e._fill(o)
            e._archivolt(o, f)
    top = plan.z + high
    if detail:
        for z0, z1, d in ((high - 0.3, high, 0.22), (high - 3.9, high - 3.7, 0.12)):
            ring_box(sink, trim, ring, offset(ring, d), plan.z + z0, plan.z + z1)
    eave = offset(ring, 0.28)
    tip = (*ring.mean(0), top + side * (1.5 if side < 3 or look.pitch > 0.7 else 0.55))
    run = float(np.hypot(side / 2, tip[2] - top))
    for i in range(4):
        a, b = eave[i], eave[(i + 1) % 4]
        sink.face("b_r_" + (look.skin if side > 2.5 else "seam_green"), [(*a, top), (*b, top), tip], [(0, 0), (side, 0), (side / 2, -run)], None if detail else "ROOF_TILE")


# ---------------------------------------------------------------- whole buildings

def _underside(sink, w, plan, collide=None):
    if plan.raised:
        supports.draw(sink, w, plan, collide is None)
        flat_face(sink, "b_t_concrete", Polygon(plan.tiers[0].rings[0], plan.tiers[0].rings[1:]), plan.z, collide, up=False)


def _detailed(sink: Sink, site: Site, plan: Plan):
    count = 0
    for k, tier in enumerate(plan.tiers):
        last = k == len(plan.tiers) - 1
        for edges in tier.edges:
            for e in edges:
                count += 1
                if e.length > 0.05:
                    Elevation(sink, site, plan, tier, e, count, k == 0 and not plan.raised, last).draw(_wall_top(plan, tier, e, last))
        mouldings(sink, plan, tier, last, k == 0 and not plan.raised)
        if not (last and (plan.wings or plan.sheet)):
            _flat(sink, plan, tier, last, None if last else plan.tiers[k + 1].rings[0], True)
    if plan.wings or plan.sheet:
        _pitched(sink, plan, True)
    _tower(sink, plan, True)
    _shrine(sink, plan, True)
    for r in plan.rooms:
        rooms.draw(sink, plan, r, people.crowd(site.w))
    _underside(sink, site.w, plan)


def _simple(sink: Sink, site: Site, plan: Plan):
    """Flat painted walls and bare roofs, with no two faces in the same plane."""
    look, z = plan.look, plan.z
    wall, bay = "b_w_" + look.wall, bay_texture(plan)
    glassy = pattern(wall) == "curtain"
    for k, tier in enumerate(plan.tiers):
        last, lv = k == len(plan.tiers) - 1, tier.levels
        for e in (e for edges in tier.edges for e in edges):
            ln = e.length
            if ln < 0.05:
                continue
            f = Frame(sink, e.a, e.b, z)
            open_ = k == 0 and rooms.holes(plan, e)
            quad = lambda mat, z0, z1, uv=None: f.front(mat, 0, z0, ln, z1, 0.0, uv, None if open_ and z1 > 0.01 else "CONCRETE")
            if open_:
                rooms.solid_wall(sink, plan, e, lv[-1])
            line = _wall_top(plan, tier, e, last)
            if k == 0 and not plan.raised:
                below = plan.basements(e)
                bottom = -plans.BASEMENT * below
                quad("b_w_" + look.foot, min(e.ground[0], bottom) - 0.4, bottom)
                if below and glassy:
                    quad(wall, bottom, 0.0, (0, 0, max(1, round(ln / 1.5)) / 4, below / 2))
                elif below:
                    quad(bay, bottom, 0.0, (0, 0, max(1, round(ln / look.bay)), below))
            if e.blank > tier.top - 0.5 or ln < 1.6 or plan.kind == "shed" or plan.hall and not plan.shops(e):
                f.wall(wall if not glassy else "b_w_concrete_dark", [(0, lv[0]), (ln, lv[0]), *reversed(line)], collide="CONCRETE")
                continue
            start = lv[0]
            if k == 0 and plan.level_shops(e) and not glassy and (len(lv) > 2 or open_ or plan.hall):
                head = min(2.9, lv[1] - 0.7)
                for i, (a, c, use) in enumerate(plan.units(e)):
                    if use == "-":
                        f.front(bay, a, 0, c, head, 0.0, (0, 0, max(1, round((c - a) / look.bay)), 0.94), None if open_ else "CONCRETE")
                    else:
                        f.front("b_shop", a, 0, c, head, 0.0, cell("b_shop", (plan.seed + i) % 4, i % 2), None if open_ else "CONCRETE")
                quad("b_w_" + (look.base or look.wall), head, lv[1])
                start = lv[1]
            rows = len([v for v in lv if v >= start]) - 1
            if not rows:
                if max(p[1] for p in line) > start + 0.01:
                    f.wall(wall, [(0, start), (ln, start), *reversed(line)], collide="CONCRETE")
                continue
            if glassy:
                quad(wall, start, lv[-1], (0, 0, max(1, round(ln / 1.5)) / 4, rows / 2))
            else:
                quad(bay, start, lv[-1], (0, 0, max(1, round(ln / look.bay)), rows))
            if max(p[1] for p in line) > lv[-1] + 0.01:
                f.wall(wall if not glassy else "b_t_" + look.trim, [(0, lv[-1]), (ln, lv[-1]), *reversed(line)], collide="CONCRETE")
        if not (last and (plan.wings or plan.sheet)):
            _flat(sink, plan, tier, last, None if last else plan.tiers[k + 1].rings[0], False)
    if plan.wings or plan.sheet:
        _pitched(sink, plan, False)
    _tower(sink, plan, False)
    _shrine(sink, plan, False)
    _underside(sink, site.w, plan, "CONCRETE")


def _per_tile(w, tiles, progress, message, draw) -> list[MeshBuilder]:
    site, made = plans.all_plans(w, progress)
    detail = draw is _detailed
    if detail:
        w.doors = []                                         # both ends of every door at the ground: nothing is put in front
    rooms.design(site, made)
    sinks = [Sink() for _ in tiles]
    tree = shapely.STRtree(tiles)
    for i, plan in enumerate(made):
        if i % 100 == 0:
            progress(message, i / len(made))
        hit = tree.query(plan.b.poly.representative_point(), predicate="intersects")
        if len(hit):
            draw(sinks[hit[0]], site, plan)
    for b in w.buildings:
        if b.special:
            for i in tree.query(b.poly.representative_point(), predicate="intersects")[:1]:
                special.draw(sinks[i], w, b, detail)
    for s in getattr(w, "structures", ()):
        for i in tree.query(Point(s.x, s.y), predicate="intersects")[:1]:
            special.draw_point(sinks[i], w, s, detail)
    if getattr(w, "wires", None):
        special.draw_wires(sinks, w, tiles)
    for b in w.boats:
        for i in tree.query(b.poly.representative_point(), predicate="intersects")[:1]:
            boats.draw(sinks[i], w, b)
    if detail:
        w.lit = [[] for _ in tiles]
    out = []
    for sink, lit in zip(sinks, w.lit):
        (night.windows if detail else night.distant)(sink, lit)
        if detail:
            night.upstairs(sink, lit)
        mb = MeshBuilder()
        sink.flush(mb)
        out.append(mb)
    return out


def build(w: World, tiles, progress=lambda *_: None) -> list[MeshBuilder]:
    """Detailed buildings, one mesh per tile."""
    return _per_tile(w, tiles, progress, "Building houses and shops", _detailed)


def build_lod(w: World, tiles, progress=lambda *_: None) -> list[MeshBuilder]:
    """Cheap buildings for the distance, with the collision of the walls and roofs."""
    return _per_tile(w, tiles, progress, "Simplifying distant buildings", _simple)
