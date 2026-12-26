"""Facade detail in real geometry: openings, frames, shopfronts, porches, balconies, cornices.

Heights are relative to the building's floor level. Everything here is only drawn near the
player; collision comes from the simple version of the building, except for what one can stand on.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
from shapely.geometry import Polygon

from . import places, roofs
from .facades import SASHES, cell, nearest_trim, pattern
from .plans import BASEMENT, Edge, Plan, Site, Tier
from .shapes import Frame, Sink, arch, offset, ring_box

MODELLED = 17.0                  # above this height windows are painted, not built
GARAGE = (2.7, 4.8)              # single and double garage door
PORTICO = 6.2                    # wall height a columned entrance with its gable needs
WOODEN = ("siding", "shake", "batten")
ROOM_WALL = 0.42                                             # thickness of a front wall with a room behind it, see `rooms`


@dataclasses.dataclass
class Opening:
    s0: float
    z0: float
    s1: float
    z1: float
    kind: str                    # win | shop | door | glassdoor | service | gate | garage | dock | louvre
    rise: float = 0.0            # arch height
    column: int = 0              # atlas column, for things that should match

    @property
    def mid(self):
        return (self.s0 + self.s1) / 2


def _split(length, bay, margin):
    n = max(1, int((length - 2 * margin) / bay + 0.35))
    step = (length - 2 * margin) / n
    return [margin + step * (i + 0.5) for i in range(n)], step


HEADROOM = 2.1                                               # metres free under an awning


class Elevation:
    """Draws one wall of one tier."""

    def __init__(self, sink: Sink, site: Site, plan: Plan, tier: Tier, edge: Edge, number: int, ground_tier: bool, last_tier: bool):
        self.sink, self.site, self.plan, self.tier, self.edge = sink, site, plan, tier, edge
        self.look, self.kind = plan.look, plan.kind
        self.rnd = plan.rnd(number)
        shared = plan.rnd()                                  # choices that every wall of a building shares
        self.leaf = shared.randrange(8)
        self.paint = "b_t_" + shared.choice(("dark", "black", "green", "blue", "red", "bronze", "cream", "wood"))
        self.fins, self.ledges = shared.choice((1, 2, 2, 4)), shared.choice((0, 0, 1, 3))
        self.railing = shared.choice(("b_t_frost", "b_t_" + plan.look.trim, "b_t_dark", "b_t_steel"))
        self.every = shared.choice((1, 2))
        self.f = Frame(sink, edge.a, edge.b, plan.z)
        self.length = self.f.length
        self.ground_tier, self.last_tier = ground_tier, last_tier
        self.wall = "b_w_" + self.look.wall
        self.base = "b_w_" + (self.look.base or self.look.wall)
        self.trim = "b_t_" + self.look.trim
        self.quoin = "b_t_" + nearest_trim(self.wall)
        self.openings: list[Opening] = []
        self.blocked: list[tuple] = []                       # (s0, z0, s1, z1) where a porch roof meets the wall
        self.wooden = pattern(self.wall) in WOODEN
        self.w, self.h = (float(v) for v in self.look.size.split("x"))
        self.rich = edge.front or edge.street < 18           # walls seen from the street get full frames

    # ------------------------------------------------------------ helpers

    def ground(self, s, d=0.4) -> float:
        x, y, _ = self.f.at(s, 0, d)
        return self.site.height((x, y)) - self.plan.z

    def clear(self, s0, s1, d) -> bool:
        """Room in front of the wall for something d metres deep."""
        if not self.ground_tier:
            return True
        if self.edge.street < d + 0.4:
            return False
        q = [self.f.at(s, 0, e)[:2] for s, e in ((s0, 0.15), (s1, 0.15), (s1, d), (s0, d))]
        return self.site.free(self.plan.b, Polygon(q))

    def add(self, s0, z0, s1, z1, kind="win", rise=0.0, column=0) -> bool:
        """Cut an opening unless it is underground, behind a neighbour, or hits another one."""
        if s0 < 0.12 or s1 > self.length - 0.12 or s1 - s0 < 0.35 or z1 - z0 < 0.35:
            return False
        if self.ground_tier and max(self.ground(s0), self.ground(s1)) > z0 + (0.25 if kind != "win" else 0.1):
            return False
        if z0 < self.edge.blank + 0.4 or any(s0 < o.s1 + 0.09 and s1 > o.s0 - 0.09 and z0 < o.z1 + 0.05 and z1 > o.z0 - 0.05 for o in self.openings):
            return False
        if any(s0 < b[2] and s1 > b[0] and z0 < b[3] and z1 > b[1] for b in self.blocked):
            return False
        self.openings.append(Opening(s0, z0, s1, z1, kind, min(rise, (s1 - s0) / 2, (z1 - z0) * 0.6), column))
        return True

    # ------------------------------------------------------------ composition

    def draw(self, wall_top):
        """`wall_top(s0..s1)` outline of the upper wall edge as [(s, z)] from left to right."""
        e, lv = self.edge, self.tier.levels
        bottom = min(e.ground[0], 0.0) - 0.4 if self.ground_tier and not self.plan.raised else lv[0]
        if e.blank > self.tier.top - 0.5 or self.length < 0.9:
            self._skin(bottom, wall_top, [])
            return
        glassy = pattern(self.wall) == "curtain"
        below = self.plan.basements(e) if self.ground_tier else 0
        painted = [z for z in lv if z >= max(MODELLED, lv[0] + 0.1)]
        top_real = lv[-1] if glassy or not painted else painted[0]
        if self.ground_tier:
            self._ground_floor(below)
        if not glassy and not self.plan.hall:
            for j, (za, zb) in enumerate(zip(lv[:-1], lv[1:])):
                if zb <= top_real + 0.01:
                    self._windows(za, zb, j)
            for k in range(1, below + 1):
                self._windows(-BASEMENT * k, -BASEMENT * (k - 1), -k)
        self._skin(bottom, wall_top, lv, below, top_real)
        self._corners(max(bottom, -BASEMENT * below - 0.02) if self.ground_tier else lv[0], top_real if painted else lv[-1])
        for o in self.openings:
            self._fill(o)
            if self.ground_tier and o.kind in ("glassdoor", "gate", "door", "garage", "dock") and hasattr(self.site.w, "doors"):
                self.site.w.doors.append([self.f.at(s, 0, 0)[:2] for s in (o.s0, o.s1)])

    def _skin(self, bottom, wall_top, lv, below=0, top_real=1e9):
        """Wall faces with the openings cut out, split where the material changes."""
        f, ln = self.f, self.length
        holes = [arch(o.s0, o.z0, o.s1, o.z1, o.rise) for o in self.openings]
        zones = []
        start = bottom
        if self.ground_tier and not self.plan.raised:
            foot = min([-BASEMENT * below, *(o.z0 for o in self.openings)]) - 0.02   # garage doors reach below the floor
            if bottom < foot - 0.02:
                self.f.box("b_w_" + self.look.foot, -0.05, bottom, 0, ln + 0.05, foot + 0.02, 0.05, "ft")
            start = max(foot - 0.03, bottom)
        if self.base != self.wall and lv and self.ground_tier and len(lv) > 1 and lv[1] < wall_top[0][1] - 0.5:
            zones.append((start, lv[1], self.base))
            start = lv[1]
        glassy = pattern(self.wall) == "curtain"
        top_line = [tuple(p) for p in wall_top]
        high = max(z for _, z in top_line)
        if glassy and lv:
            self._glass(start, [-BASEMENT * k for k in range(below, 0, -1)] + list(lv))
            if high > lv[-1] + 0.01:
                f.front(self.trim, 0, lv[-1], ln, high)
            return
        if lv and top_real < lv[-1] - 0.01:
            zones.append((start, top_real, self.wall))
            self._painted(top_real, lv)
            start = lv[-1]
        for z0, z1, mat in zones:
            f.wall(mat, [(0, z0), (ln, z0), (ln, z1), (0, z1)], [h for h, o in zip(holes, self.openings) if z0 <= o.z0 and o.z1 <= z1])
        if high > start + 0.01:
            used = [h for h, o in zip(holes, self.openings) if o.z0 >= start - 1e-6]
            f.wall(self.wall, [(0, start), (ln, start), *reversed(top_line)], used)

    def _painted(self, z0, lv):
        """Storeys above MODELLED: painted windows between modelled piers."""
        f, ln = self.f, self.length
        storeys = [z for z in lv if z > z0 + 0.01]
        mat, n = bay_texture(self.plan), max(1, round(ln / self.look.bay))
        blank = self.edge.blank
        for za, zb in zip([z0, *storeys[:-1]], storeys):
            if zb < blank + 1 or ln < 1.6:
                f.front(self.wall, 0, za, ln, zb)
            else:
                f.quad(mat, (0, za, 0), (ln, za, 0), (ln, zb, 0), (0, zb, 0), (0, 0, n, 1))
        if blank < z0 and ln > 5 and self.look.corner == "pilaster":
            for i in range(n + 1):
                s = i * ln / n
                f.box(self.wall, max(0, s - 0.22), z0, 0, min(ln, s + 0.22), lv[-1], 0.14, "flr")

    def _glass(self, start, lv):
        """Curtain wall: one texture row per storey and real vertical fins."""
        f, ln = self.f, self.length
        n = max(1, round(ln / 1.5))
        u = n / 4
        if start < lv[0]:
            f.front("b_w_concrete_dark", 0, start, ln, lv[0])
        for j, (za, zb) in enumerate(zip(lv[:-1], lv[1:])):
            v = (j % 2) / 2
            f.quad(self.wall, (0, za, 0), (ln, za, 0), (ln, zb, 0), (0, zb, 0), (0, v, u, v + 0.5))
        for i in range(0, n + 1, self.fins):
            s = i * ln / n
            f.box(self.trim, max(0, s - 0.05), lv[0], 0, min(ln, s + 0.05), lv[-1], 0.16, "flr")
        if self.ledges:
            for z in lv[1:-1:self.ledges]:
                f.box(self.trim, 0, z - 0.12, 0, ln, z + 0.12, 0.22, "ftb")

    # ------------------------------------------------------------ ground floor by kind

    def _ground_floor(self, below):
        e, lv, k = self.edge, self.tier.levels, self.kind
        top = lv[1]
        public = e.front or e.street < 16
        if self.plan.shops(e) and pattern(self.wall) != "curtain":
            self._shopfront(top)
            if k != "commercial" and e.front:                # the door to the flats, between the shops
                self._entrance(0.0)
            return
        if pattern(self.wall) == "curtain":
            if e.front:
                self._lobby(min(top, 3.6), self._street_floor(below))
            return
        if k == "industrial":
            self._works(top, public)
            return
        if self.plan.hall:
            self._back(top)
            return
        if k == "shed":
            if e.front:
                wide = min(GARAGE[self.length > 5.6], self.length - 0.7)
                if self.plan.b.garage and wide > 2 and top > 2.25:
                    self._opening_with_trim(self.length / 2, wide, min(2.15, top - 0.2), "garage")
                else:
                    self._opening_with_trim(self.length / 2, 0.85, 2.0, "service")
            return
        if not e.front:
            if k in ("apartments", "commercial", "office", "civic") and self.length > 8 and self.rnd.random() < 0.6:
                s = self.rnd.uniform(1.5, self.length - 1.5)
                if self.add(s - 0.5, 0.0, s + 0.5, 2.1, "service", column=self.rnd.randrange(4, 6)):
                    self._steps(s, 1.3, 0.0)
            return
        if k == "religious":
            self._church_door(top)
            return
        self._entrance(self._street_floor(below))

    def _street_floor(self, below) -> float:
        """Floor of the storey that is level with the ground in front of the wall."""
        drop = -self.ground(self.length / 2, 1.0)
        if self.kind != "house" and drop > 1.3 and round(drop / BASEMENT) > below - (abs(drop / BASEMENT - round(drop / BASEMENT)) > 0.2):
            return 0.05 - drop                               # between two storeys: stairs go on behind the door
        return -BASEMENT * min(below, round(drop / BASEMENT)) if below and drop > 2.0 else 0.0

    def _entrance(self, floor):
        """Front door of houses, apartments, offices and civic buildings, with its porch; maybe a garage door."""
        k, ln, look = self.kind, self.length, self.look
        centres, step = _split(ln, look.bay, 0.4)
        n = len(centres)
        if self.plan.garage:
            s, wide = self.plan.garage
            self.add(s - wide / 2, self.ground(s, 0.3) + 0.04, s + wide / 2, floor + 2.2, "garage", column=self.leaf)
        free = [i for i in range(n) if not self.openings or not (self.openings[0].s0 - 1.0 < centres[i] < self.openings[0].s1 + 1.0)]
        if not free:
            return
        if k != "house":                                     # on a slope the door sits where the street is level with the floor
            best = min(abs(floor - self.ground(centres[i], 1.0)) for i in free)
            free = [i for i in free if abs(floor - self.ground(centres[i], 1.0)) < best + 0.25 and self.ground(centres[i]) < floor + 0.2] or free
        door = free[len(free) // 2] if k != "house" or self.rnd.random() < 0.5 else self.rnd.choice((free[0], free[-1]))
        s = centres[door] if self.plan.door is None else self.plan.door
        if k in ("house", "apartments") or ln < 6:
            wide, high, kind = (1.0, 2.15, "door") if k == "house" else (1.7, 2.3, "glassdoor")
        else:
            wide, high, kind = 2.0, 2.6, "gate" if k == "civic" else "glassdoor"
        wide = min(wide, ln - 0.6)
        if not self.add(s - wide / 2, floor, s + wide / 2, floor + high, kind, column=self.leaf):
            return
        if k == "civic" and self.tier.top < floor + PORTICO:
            k = "office"                                     # no room for columns under this roof
        use = self.plan.b.use
        if self.kind != "house" and use in places.SIGN_USES and self.edge.front:
            sw = min(5.6 if self.kind == "civic" else 3.6, ln - 0.6)
            z = floor + (high + 0.6 if k != "civic" else high + 1.62)
            if k != "civic" and z + sw / 8 < self.tier.top - 0.2 or k == "civic" and z + sw / 8 < self.tier.top - 1:
                if k != "civic":
                    self._sign(use, s, z, sw, 0.06 if k != "civic" else 2.7)
                    self.blocked.append((s - sw / 2, z - 0.1, s + sw / 2, z + sw / 8 + 0.1))
        porch = {"house": look.porch, "civic": "portico", "office": "hood", "apartments": "hood"}.get(k, "hood")
        self._porch(porch, s, wide, floor, high)

    def _porch(self, kind, s, wide, floor, high):
        ln, f = self.length, self.f
        roof = "b_r_" + (self.look.skin if self.look.roof != "flat" and kind != "portico" else "seam_grey")
        deep, half = 1.6, wide / 2 + 0.55
        if kind == "veranda":
            half, deep = ln / 2, 2.0
            s = ln / 2
            if any(o.kind == "garage" for o in self.openings):
                kind, half, s = "porch", wide / 2 + 0.75, self.openings[-1].mid
        elif kind == "portico":
            half, deep = min(ln / 2 - 0.3, 4.2), 2.6
        elif kind == "porch":
            half = wide / 2 + 0.75
        door = self.openings[-1].mid
        s0, s1 = max(0.05, s - half), min(ln - 0.05, s + half)
        if kind in ("porch", "veranda", "portico") and not self.clear(s0, s1, deep + 0.9):
            kind = "hood"
        drop = floor - self.ground(door, deep)
        if kind in ("porch", "veranda", "portico"):
            low = min(self.ground(s0, deep), self.ground(s1, deep), self.ground(s0), self.ground(s1), floor) - 0.35
            f.box("b_t_concrete" if kind == "portico" else "b_w_" + self.look.foot, s0, low, 0, s1, floor - 0.02, deep, "flrt", "CONCRETE")
            if self.wooden:
                f.box("b_t_wood", s0, floor - 0.02, 0, s1, floor + 0.01, deep + 0.04, "ftlr")
            head = floor + (high + 0.45 if kind != "portico" else high + 1.3)
            count = 2 if s1 - s0 < 3.4 else max(3, round((s1 - s0) / 2.6) + 1)
            if kind == "portico":
                count = max(4, 2 * round((s1 - s0) / 3.6) + 2)
            t = 0.21 if kind == "portico" else 0.08
            for i in range(count):
                c = s0 + 0.12 + t + (s1 - s0 - 0.24 - 2 * t) * i / (count - 1)
                f.box(self.trim, c - t, floor, deep - 0.12 - 2 * t, c + t, head, deep - 0.12, "fklr", "CONCRETE")
                for za, zb in ((floor, floor + 0.18), (head - 0.16, head)):
                    f.box(self.trim, c - t - 0.05, za, deep - 0.17 - 2 * t, c + t + 0.05, zb, deep - 0.07, "fklr")
            f.box(self.trim, s0, head, 0, s1, head + 0.24, deep, "flrb")
            if kind == "veranda" or s1 - s0 > 4.6 and kind == "porch":
                self._lean_to(roof, s0 - 0.2, s1 + 0.2, head + 0.24, 0.55, deep + 0.25)
            else:
                pitch = 0.42 if kind == "portico" else 0.55
                self._porch_gable(roof, s0, s1, head + 0.24, deep, pitch)
                self.blocked.append((s0 - 0.2, head, s1 + 0.2, head + 0.24 + (s1 - s0) / 2 * pitch))
            if kind == "veranda":
                self._railing(s0, s1, door, floor, deep)
            self._steps(door, min(1.6, s1 - s0) if kind != "portico" else s1 - s0 - 0.6, floor, deep)
            return
        if kind == "hood":
            c0, c1 = max(0.0, door - half), min(ln, door + half)
            if self.wooden or self.kind == "house":
                self._lean_to(roof, c0, c1, floor + high + 0.2, 0.32, 0.9)
            else:
                f.box(self.trim, c0, floor + high + 0.25, 0, c1, floor + high + 0.45, 1.2, "flrtb")
        if drop > 0.05:
            self._steps(door, wide + 0.5, floor, 0.0, landing=1.1 if drop > 0.3 else 0.0)

    def _porch_gable(self, roof, s0, s1, z, deep, pitch):
        f = self.f
        p = lambda s, d: np.array(f.at(s, 0, d)[:2])
        rise = (s1 - s0) / 2 * pitch
        back = -0.3                                          # above low eaves it runs on into the main roof
        if self.plan.wings:
            back -= max(0.0, z + rise - self.tier.top) / max(self.look.pitch, 0.3)
        w = roofs.Wing(p(s0, back), p(s0, deep), p(s1, back), p(s1, deep), ("inside", "gable"), rise)
        wall = self.trim if self.kind == "civic" else "b_w_" + (self.look.gable or self.look.wall)
        roofs.wing(self.sink, w, f.z + z, roof, self.trim, over=0.22, rake=0.2, gable=lambda _, g, line: g.wall(wall, line))

    def _lean_to(self, roof, s0, s1, z, rise, deep):
        """Single-slope roof against the wall."""
        f, t = self.f, 0.1
        run = math.hypot(rise, deep)
        a, b, c, d = (s0, z + t, deep), (s1, z + t, deep), (s1, z + t + rise, 0), (s0, z + t + rise, 0)
        self.sink.face(roof, [f.at(*q) for q in (a, b, c, d)], [(s0, 0), (s1, 0), (s1, -run), (s0, -run)])
        f.box(self.trim, s0, z, 0, s1, z + t, deep, "fb")
        for s, order in ((s1, (0, 1, 2, 3)), (s0, (1, 0, 3, 2))):
            q = [(s, z, deep), (s, z, 0), (s, z + t + rise, 0), (s, z + t, deep)]
            f.quad(self.trim, *(q[i] for i in order))

    def _railing(self, s0, s1, door, floor, deep):
        f = self.f
        for a, b in ((s0 + 0.2, door - 0.85), (door + 0.85, s1 - 0.2)):
            if b - a < 0.6:
                continue
            f.box(self.trim, a, floor + 0.85, deep - 0.24, b, floor + 0.93, deep - 0.16, "fktb")
            for i in range(n := max(2, int((b - a) / 0.3))):
                s = a + (b - a) * (i + 0.5) / n
                f.box(self.trim, s - 0.025, floor, deep - 0.22, s + 0.025, floor + 0.85, deep - 0.18, "fk")

    def _steps(self, s, wide, floor, start=0.0, landing=0.0):
        """Flight from `floor` down to the ground, treads one can walk on."""
        f, mat = self.f, "b_t_concrete"
        s0, s1 = max(0.0, s - wide / 2), min(self.length, s + wide / 2)
        if landing:
            if not self.clear(s0, s1, landing):
                landing = 0.35
            low = min(self.ground(s0, landing), self.ground(s1, landing)) - 0.3
            f.box(mat, s0, low, 0, s1, floor - 0.01, landing, "flrt", "CONCRETE")
            start = landing
        drop = floor - self.ground(s, start + 0.3)
        n = max(0, math.ceil(drop / 0.18) - 1)
        if n and n <= 16 and self.clear(s0, s1, start + n * 0.29):
            for i in range(1, n + 1):
                d = start + 0.29 * i
                low = min(self.ground(s0, d), self.ground(s1, d)) - 0.25
                f.box(mat, s0, low, d - 0.29, s1, floor - drop * i / (n + 1), d, "flrt", "CONCRETE")
        elif n and start > 0.8:
            self._side_steps(s0, s1, floor, start)

    def _side_steps(self, s0, s1, floor, deep):
        """Steps along the wall, for doors too close to the street."""
        for sg, edge in sorted(((-1, s0), (1, s1)), key=lambda q: -self.ground(q[1] + q[0] * 1.5, deep / 2)):
            n = 0
            while n < 16 and floor - 0.18 * (n + 1) > self.ground(edge + sg * 0.29 * (n + 1), deep / 2):
                n += 1
            a, b = sorted((edge, edge + sg * 0.29 * n))
            if n == 16 or a < 0 or b > self.length or not self.clear(a, b, deep):
                continue
            for i in range(1, n + 1):
                p, q = sorted((edge + sg * 0.29 * (i - 1), edge + sg * 0.29 * i))
                low = min(self.ground(p, 0.1), self.ground(q, deep)) - 0.25
                self.f.box("b_t_concrete", p, low, 0, q, floor - 0.18 * i, deep, "flrt", "CONCRETE")
            return

    def _opening_with_trim(self, s, wide, high, kind):
        z = max(0.0, self.ground(s, 0.2) + 0.02)
        self.add(s - wide / 2, z, s + wide / 2, max(high, z + 1.7), kind, column=self.leaf)

    def _shopfront(self, top):
        """Shop units: piers, glazing over a bulkhead, a recessed door, sign band and awning."""
        f, ln, look = self.f, self.length, self.look
        units = self.plan.units(self.edge)
        if len(self.tier.levels) == 2:                       # leave the cornice clear of the sign
            top -= {"bracket": 0.5, "plain": 0.25}.get(look.cornice, 0.0)
        full, cap = max(min(2.9, top - 0.75), min(2.4, top - 0.5)), top      # under a low roof the sign gives way first
        roofed = self.plan.hall and top > 4.3 and self.plan.rnd(5).random() < 0.7 and self.clear(0, ln, 1.9)
        if roofed:                                           # one canopy along the whole row, signs above it
            f.box(self.trim, 0, full + 0.02, 0, ln, full + 0.3, 1.7, "flrtb")
        door_col = self.leaf
        paints = ("b_t_dark", "b_t_black", "b_t_green", "b_t_blue", "b_t_red", "b_t_bronze", "b_t_wood")
        alive = bool(getattr(self.site.w, "places", None))
        for i, (start, end, use) in enumerate(units):
            a, b = start + 0.35, end - 0.35
            if b - a < 1.6 or use == "-":
                continue
            if not use and not alive:                        # no business data for this part of the world
                use = self.rnd.choice(("restaurant", "clothes", "convenience", "hair", "pharmacy", "cafe", "bakery", "electronics", "hardware", "gifts"))
            front = self.paint if len(units) == 1 or self.rnd.random() < 0.3 else self.rnd.choice(paints)
            down = max(self.ground(a), self.ground(b), self.ground((a + b) / 2))
            floor = down + 0.03 if down < -0.7 else 0.0      # on a slope every shop has its own floor
            level, head = max(down, 0.0) if floor == 0 else floor, floor + full
            top = cap if floor == 0 else head + 0.78
            if level > floor + 1.0:
                continue
            if b - a > 18:                                   # a large store: windows around the entrance, bare wall beside them
                a, b = (a + b) / 2 - 8, (a + b) / 2 + 8
            where = (a + b) / 2 if end - start > 12 else a + 0.75 if self.rnd.random() < 0.35 else b - 0.75 if self.rnd.random() < 0.5 else (a + b) / 2
            has_door = self.add(where - 0.55, max(floor, self.ground(where, 0.3) + 0.02), where + 0.55, min(floor + 2.35, head), "glassdoor", column=door_col)
            if has_door:
                f.front(front, where - 0.55, min(floor + 2.35, head), where + 0.55, head, 0.03)
                self._steps(where, 1.5, floor)
            spans = [(a, where - 0.7), (where + 0.7, b)] if has_door else [(a, b)]
            for p, q in spans:
                parts = max(1, round((q - p) / 2.6))
                for k in range(parts):
                    x0, x1 = p + (q - p) * k / parts + 0.05, p + (q - p) * (k + 1) / parts - 0.05
                    self.add(x0, 0.5 + level, x1, head, "shop", column=self.rnd.randrange(8))
                if q - p > 0.7:
                    f.box(front, p, level - 0.05, 0, q, level + 0.42, 0.06, "flrt")
            z0 = head + (0.4 if roofed else 0.08)
            z1 = min(z0 + (1.0 if end - start > 12 else 0.8 if self.plan.hall else 0.62), top - 0.1)
            f.box(front, a - 0.12, z0 - 0.06, 0, b + 0.12, z1 + 0.06, 0.1, "flrtb")
            if use:
                self._sign(use, (a + b) / 2, z0, min((z1 - z0) * 8, b - a, 8.0 if end - start > 12 else 6.4), 0.115)
            if look.awning != "none" and not roofed and self.rnd.random() < 0.6 and self.edge.street > 0.9:
                self._awning(a, b, head + 0.02, min(1.3, self.edge.street - 0.3), level)
            for s in (start, end):
                p, q = max(0.0, s - 0.24), min(ln, s + 0.24)
                f.box(self.trim if self.wooden else self.base, p, min(self.edge.ground[0], 0) - 0.3, 0, q, top - 0.12, 0.11, "flrt")

    def _sign(self, use, s, z, wide, d):
        """Lettered board, eight times as wide as it is high."""
        mat, row = places.sign(self.site.w, use)
        self.f.front(mat, s - wide / 2, z, s + wide / 2, z + wide / 8, d, cell(mat, 0, row))

    def _awning(self, a, b, z, deep, floor):
        """People walk under it: a low one is flatter, and where even that is too low there is none."""
        f = self.f
        mat = "b_awn_" + self.look.awning
        val = 0.22
        drop = min(0.62, z + 0.1 - val - floor - HEADROOM)
        if drop < 0.15:
            return
        z0, z1 = z - drop + 0.1, z + 0.1
        run = math.hypot(drop, deep)
        self.sink.face(mat, [f.at(a, z0, deep), f.at(b, z0, deep), f.at(b, z1, 0.12), f.at(a, z1, 0.12)], [(a, run), (b, run), (b, 0), (a, 0)])
        self.sink.face(mat, [f.at(b, z0 - 0.02, deep), f.at(a, z0 - 0.02, deep), f.at(a, z1 - 0.02, 0.12), f.at(b, z1 - 0.02, 0.12)], [(b, run), (a, run), (a, 0), (b, 0)])
        f.box(mat, a, z0 - val, deep - 0.02, b, z0, deep, "fk")
        for s, pts in ((b, ((z0, deep), (z0, 0.12), (z1, 0.12))), (a, ((z0, 0.12), (z0, deep), (z1, 0.12)))):
            self.sink.face(mat, [f.at(s, q, d) for q, d in pts], [(0.1, 0)] * 3)

    def _lobby(self, top, floor=0.0):
        """Entrance of a glass building: a projecting portal with doors."""
        f, ln = self.f, self.length
        w = min(3.0, ln / 2 - 0.4)
        if w < 1:
            return
        s, top = ln / 2, top + floor
        f.box("b_t_steel", s - w, floor - 0.3, 0, s - w + 0.3, top, 0.9, "flr")
        f.box("b_t_steel", s + w - 0.3, floor - 0.3, 0, s + w, top, 0.9, "flr")
        f.box("b_t_steel", s - w, top - 0.45, 0, s + w, top, 1.5, "flrtb")
        n = max(2, int((2 * w - 0.6) / 1.1))
        for i in range(n):
            a = s - w + 0.3 + (2 * w - 0.6) * i / n
            f.front("b_door", a, floor, a + (2 * w - 0.6) / n, top - 0.45, 0.22, cell("b_door", 8, 1))
        self._steps(s, 2 * w, floor)

    def _works(self, top, public):
        """Factories and warehouses: roller doors with canopies and a service door."""
        f, ln = self.f, self.length
        if ln < 5 or not (public or self.rnd.random() < 0.4):
            return
        n = min(5, max(1, int(ln / 8)))
        high = min(3.6, top - 0.7)
        for i in range(n):
            s = ln * (i + 0.5) / n
            if self.add(s - 1.7, max(0.0, self.ground(s, 0.3) + 0.03), s + 1.7, high, "dock", column=self.leaf):
                f.box("b_t_dark", s - 2.0, high + 0.12, 0, s + 2.0, high + 0.26, 1.3, "flrtb")
                for k in (-1, 1):
                    f.box("b_t_dark", s + k * 1.85 - 0.12, -0.3, 0, s + k * 1.85 + 0.12, 1.0, 0.3, "flrt")
        s = ln / n + 0.3 if n > 1 else 1.0
        if self.add(s - 0.5, 0.0, s + 0.5, 2.1, "service", column=4):
            self._steps(s, 1.3, 0.0)

    def _back(self, top):
        """Behind the shops: bare wall, a door for the staff every few shops and one for lorries."""
        ln = self.length
        for i in range(n := int(ln / 13)):
            s = ln * (i + 0.5) / n
            if ln > 30 and i == n // 2 and top > 4:
                self.add(s - 1.5, max(0.0, self.ground(s, 0.3) + 0.03), s + 1.5, 3.2, "dock", column=self.leaf)
            elif self.add(s - 0.5, max(0.0, self.ground(s, 0.3) + 0.02), s + 0.5, 2.15, "service", column=4 + i % 2):
                self._steps(s, 1.3, 0.0)

    def _church_door(self, top):
        s = self.length / 2
        self.add(s - 1.1, 0.0, s + 1.1, min(3.4, top - 0.4), "gate", rise=1.1)
        self._steps(s, 3.4, 0.0, landing=1.2)

    # ------------------------------------------------------------ windows

    def _windows(self, za, zb, j):
        """One storey of regular windows; ground floor features already hold their places."""
        look, ln, k = self.look, self.length, self.kind
        if k == "shed" and (self.edge.front or ln < 2.5):
            return
        centres, step = _split(ln, look.bay * (1 if self.edge.front else 1.35 if k == "house" else 1 if self.rich else 1.3), 0.4)
        w = min(self.w, step - 0.5 if step > 1.4 else ln - 0.7)
        if w < 0.45 or ln < 1.5:
            return
        sill = look.sill
        if k == "industrial":
            sill = max(2.7, zb - za - 1.8)
        h = min(self.h, zb - za - sill - (0.34 if zb < self.tier.top - 0.01 else {"none": 0.34, "plain": 0.55}.get(look.cornice, 0.85)))
        if h < 0.6:
            sill, h = 0.5, zb - za - 0.95
        if h < 0.45:
            return
        rise = w / 2 if look.arch == "round" else 0.18 if look.arch == "segment" else 0.0
        balcony = look.balcony == "yes" and k == "apartments" and j >= 1 and ln > 6
        skip = 0.28 if k == "house" and not self.edge.front else 0.15 if k == "commercial" and not self.rich else 0.0
        bay = look.bayw == "yes" and self.edge.front and j in (0, 1) and k in ("house", "apartments")
        for i, s in enumerate(centres):
            if self.rnd.random() < skip or (k == "religious" and self.edge.front and abs(s - ln / 2) < ln * 0.2 + w):
                continue
            col = self.rnd.randrange(4)
            if bay and not any(o.s0 - 1.3 < s < o.s1 + 1.3 for o in self.openings if o.z0 < zb and o.z1 > za) and self.ground_tier and self.clear(s - 1.3, s + 1.3, 1.1):
                bay = False
                self._bay(s, za, zb, h, sill, j)
            elif balcony and i % self.every == 0 and self.clear(s - 1.2, s + 1.2, 1.5):
                d = min(1.8, step - 0.6)
                if self.add(s - d / 2, za + 0.03, s + d / 2, za + min(2.25, zb - za - 0.35), "win", column=col):
                    self._balcony(s, min(step - 0.3, 3.0), za)
            else:
                self.add(s - w / 2, za + sill, s + w / 2, za + sill + h, "win", rise, col)

    def _balcony(self, s, wide, z):
        f = self.f
        panel = self.railing
        a, b, d = s - wide / 2, s + wide / 2, 1.25
        f.box("b_t_concrete", a, z - 0.16, 0, b, z, d, "flrtb", "CONCRETE")
        if panel != "b_t_frost" and self.plan.b.floors <= 5:
            for i in range(n := int(wide / 0.24)):
                x = a + 0.05 + (wide - 0.1) * i / (n - 1)
                f.box(panel, x - 0.018, z, d - 0.07, x + 0.018, z + 0.95, d - 0.03, "fk")
            for i in range(1, 5):
                for x in (a, b - 0.04):
                    f.box(panel, x, z, d * i / 5 - 0.02, x + 0.04, z + 0.95, d * i / 5 + 0.02, "lr")
        else:
            f.box(panel, a, z, d - 0.09, b, z + 0.95, d - 0.02, "fk")
            for x in (a, b - 0.06):
                f.box(panel, x, z, 0, x + 0.06, z + 0.95, d - 0.02, "lr")
        for x0, d0, x1, d1 in ((a, d - 0.1, b, d), (a, 0, a + 0.07, d - 0.1), (b - 0.07, 0, b, d - 0.1)):
            f.box("b_t_steel" if panel == "b_t_frost" else panel, x0, z + 0.95, d0, x1, z + 1.02, d1, "fklrtb")

    def _bay(self, s, za, zb, h, sill, j):
        """Canted bay window with its own little roof."""
        f, d = self.f, 0.75
        low = self.edge.ground[0] - 0.3 if j == 0 else za - 0.1
        pts = [(s - 1.25, 0.0), (s - 0.7, d), (s + 0.7, d), (s + 1.25, 0.0)]
        top = za + sill + h + 0.22
        for (a, da), (b, db) in zip(pts[:-1], pts[1:]):
            g = Frame(self.sink, f.at(a, 0, da)[:2], f.at(b, 0, db)[:2], f.z)
            ln = g.length
            o = Opening(0.14, za + sill, ln - 0.14, za + sill + h, "win", column=self.rnd.randrange(4))
            g.wall(self.wall, [(0, low), (ln, low), (ln, top), (0, top)], [arch(o.s0, o.z0, o.s1, o.z1, 0)])
            self._fill(o, g, plain=True)
        eave = [(s - 1.45, 0.0), (s - 0.8, d + 0.18), (s + 0.8, d + 0.18), (s + 1.45, 0.0)]
        crown = [(s - 0.85, 0.0), (s - 0.45, 0.12), (s + 0.45, 0.12), (s + 0.85, 0.0)]
        roof = "b_r_" + (self.look.skin if self.look.roof != "flat" else "seam_grey")
        for (a, da), (b, db), (c, dc), (e, de) in zip(eave[:-1], eave[1:], crown[1:], crown[:-1]):
            self.sink.face(self.trim, [f.at(a, top, da), f.at(b, top, db), f.at(b, top + 0.12, db), f.at(a, top + 0.12, da)], [(a, 0), (b, 0), (b, -0.12), (a, -0.12)])
            self.sink.face(roof, [f.at(a, top + 0.12, da), f.at(b, top + 0.12, db), f.at(c, top + 0.55, dc), f.at(e, top + 0.55, de)],
                           [(a, 0), (b, 0), (c, -0.8), (e, -0.8)])
        for shape, z in ((eave, top), (pts, low)):           # undersides
            self.sink.face(self.trim, [f.at(a, z, da) for a, da in reversed(shape)], list(reversed(shape)))

    def _fill(self, o: Opening, f=None, plain=False):
        """Reveal, glass or door leaf, and the frame around one opening."""
        f = f or self.f
        look = self.look
        shop = o.kind in ("shop", "glassdoor")
        deep = {"dock": 0.35, "garage": 0.22, "gate": 0.4, "shop": 0.16, "glassdoor": 0.32}.get(o.kind, 0.12 if self.wooden else 0.18)
        if not self.rich and o.kind == "win" and look.casing != "none" and not o.rise:
            deep = 0.0                                       # walls away from the street save their reveals
        side = self.trim if self.wooden or shop or plain else self.wall
        room = self._room(o) if self.ground_tier and self.plan.rooms and not plain else None
        if room:                                             # one can see and walk through
            deep = ROOM_WALL
        line = arch(o.s0, o.z0, o.s1, o.z1, o.rise)
        for p, q in zip(line, line[1:] + line[:1]) if deep else ():
            if o.kind not in ("win", "shop", "louvre") and p[1] == q[1] == o.z0:
                f.quad("b_t_concrete", (*p, 0), (*q, 0), (*q, -deep), (*p, -deep), None, "CONCRETE")
                continue
            if o.kind != "win" or p[1] != o.z0 or q[1] != o.z0:  # the sill covers the bottom reveal
                f.quad(side, (*p, 0), (*q, 0), (*q, -deep), (*p, -deep))
        sash = SASHES.index(look.sash)
        if room:
            if o.kind == "shop":
                f.front("d_glass", o.s0, o.z0, o.s1, o.z1, -0.16, (0, 0, 1, 1))
                f.quad("d_glass", (o.s1, o.z0, -0.18), (o.s0, o.z0, -0.18), (o.s0, o.z1, -0.18), (o.s1, o.z1, -0.18), (0, 0, 1, 1))
        elif o.kind == "win":
            mat = f"b_win_{look.frame}"
            uv = cell(mat, o.column, sash)
        elif o.kind == "shop":
            mat, uv = "b_shop", cell("b_shop", o.column % 4, o.column // 4)
        elif o.kind in ("garage", "dock"):
            mat, uv = "b_garage", cell("b_garage", o.column, 0 if o.kind == "garage" else 1)
        else:
            row, col = {"door": (0, o.column), "glassdoor": (1, o.column % 4), "service": (1, 4 + o.column % 2), "gate": (1, 6 + o.column % 2)}.get(o.kind, (1, 7))
            mat, uv = "b_door", cell("b_door", col, row)
        if room:
            pass
        elif o.kind == "glassdoor" and o.s1 - o.s0 > 1.5:
            f.front(mat, o.s0, o.z0, o.mid, o.z1, -deep, uv)
            f.front(mat, o.mid, o.z0, o.s1, o.z1, -deep, uv)
        elif o.kind == "win" and o.s1 - o.s0 > 1.9 * (o.z1 - o.z0) / 1.3 and look.sash != "single":
            for k in range(2):
                a, b = (o.s0, o.mid) if k == 0 else (o.mid, o.s1)
                f.front(mat, a, o.z0, b, o.z1, -deep, cell(mat, o.column + k, sash))
        else:
            f.front(mat, o.s0, o.z0, o.s1, o.z1, -deep, uv)
        if plain or o.kind == "shop":
            return
        self._casing(o, f)

    def _room(self, o: Opening):
        """The room behind an opening, if one can walk into it there."""
        for r in self.plan.rooms:
            if r.edge is self.edge and (abs(r.door[0] - o.s0) < 1e-6 and o.kind != "win" or any(abs(p.s0 - o.s0) < 1e-6 for p in r.panes) and o.kind == "shop"):
                return r
        return None

    def _casing(self, o: Opening, f: Frame):
        look, t = self.look, self.trim
        style = look.casing if o.kind not in ("garage", "dock", "service") else "board" if self.wooden or o.kind == "garage" else "none"
        z0 = o.z0
        rich = self.rich
        if o.kind == "win":
            f.box(t, o.s0 - 0.12, z0 - 0.09, -0.12, o.s1 + 0.12, z0 + 0.01, 0.1, "flrt" if rich else "ft")
        if o.rise > 0:
            if style != "none" and o.kind == "win":
                self._archivolt(o, f)
            return
        if style in ("board", "surround"):
            w, d = (0.11, 0.035) if style == "board" else (0.15, 0.05)
            f.box(t, o.s0 - w, z0, 0, o.s0, o.z1, d, "fl" if rich else "f")
            f.box(t, o.s1, z0, 0, o.s1 + w, o.z1, d, "fr" if rich else "f")
            f.box(t, o.s0 - w - 0.03, o.z1, 0, o.s1 + w + 0.03, o.z1 + w + 0.03, d + 0.02, "fb" if rich else "f")
        elif style == "shade":                               # concrete slab against sun and monsoon
            f.box("b_t_concrete", max(0, o.s0 - 0.2), o.z1 + 0.1, 0, min(self.length, o.s1 + 0.2), o.z1 + 0.18, 0.5 if self.edge.street > 0.8 else 0.25, "flrtb" if rich else "ftb")
        elif style == "lintel":
            f.box(t, o.s0 - 0.14, o.z1, 0, o.s1 + 0.14, o.z1 + 0.22, 0.04, "fb" if rich else "f")
        if rich and look.shutters != "none" and o.kind == "win" and o.z1 - o.z0 < 1.9 and self.edge.length > 3:
            w = (o.s1 - o.s0) / 2 * 0.92
            pad = 0.0 if style in ("none", "lintel") else 0.16
            others = [q for q in self.openings if q is not o and q.z0 < o.z1 and q.z1 > o.z0]
            for a in (o.s0 - pad - w, o.s1 + pad):
                if a > 0.15 and a + w < self.length - 0.15 and not any(a < q.s1 + 0.2 and a + w > q.s0 - 0.2 for q in others):
                    f.box("b_sh_" + look.shutters, a, z0, 0, a + w, o.z1, 0.05, "lrt")
                    f.front("b_sh_" + look.shutters, a, z0, a + w, o.z1, 0.05, (0, 0, 1, 1))

    def _archivolt(self, o, f):
        line = arch(o.s0, o.z0, o.s1, o.z1, o.rise)[2:]
        cx, cz = o.mid, o.z1 - o.rise
        grow = lambda p: (cx + (p[0] - cx) * (1 + 0.16 / max(o.s1 - cx, 0.1)), cz + (p[1] - cz) * (1 + 0.16 / max(o.rise, 0.1)) if p[1] > cz + 1e-6 else cz)
        for p, q in zip(line[:-1], line[1:]):
            a, b = grow(p), grow(q)
            f.quad(self.trim, (*p, 0.05), (*a, 0.05), (*b, 0.05), (*q, 0.05))
            if self.rich:
                f.quad(self.trim, (*a, 0.05), (*a, 0.0), (*b, 0.0), (*b, 0.05))

    # ------------------------------------------------------------ corners

    def _corners(self, low, top):
        kind, f, ln = self.look.corner, self.f, self.length
        if kind == "none" or ln < 1.6:
            return
        e = self.edge
        if kind == "pilaster" and self.kind != "religious" and ln > 7 and e.street < 18 and len(self.tier.levels) > 2:
            centres, step = _split(ln, self.look.bay, 0.4)
            z0 = self.tier.levels[1] + 0.12 if self.kind == "commercial" else low
            for i in range(2, len(centres) - 1, 2):
                s = 0.4 + step * i
                if not any(o.s0 - 0.35 < s < o.s1 + 0.35 and o.z1 > z0 for o in self.openings):
                    f.box(self.wall, s - 0.2, z0, 0, s + 0.2, top - 0.05, 0.09, "flrt")
        for at_start, ok in ((True, e.convex[0]), (False, e.convex[1])):
            if not ok:
                continue
            if kind == "quoin":
                if e.street > 25:
                    continue
                z, i = low, 0
                while z < top - 0.3:
                    w = 0.52 if i % 2 else 0.34
                    a, b = (-0.045, w) if at_start else (ln - w, ln + 0.045)
                    f.box(self.quoin, a, z + 0.02, 0, b, min(z + 0.36, top), 0.045, "flrtb")
                    z, i = z + 0.38, i + 1
            else:
                w, d = (0.13, 0.03) if kind == "board" else (0.42, 0.12)
                mat = self.trim if kind == "board" else self.wall
                a, b = (-d, w) if at_start else (ln - w, ln + d)
                f.box(mat, a, low, 0, b, top, d, "fr" if at_start else "fl")


# ---------------------------------------------------------------- whole-building mouldings

def bay_texture(plan: Plan) -> str:
    """Name of the painted one-bay facade that stands in for the modelled one. Few variants, so few textures."""
    look = plan.look
    frame = "dark" if look.frame == "dark" else "white"
    if plan.kind in ("house", "shed"):
        return f"b_l_{look.wall}-white-{frame}-{0 if look.sash in ('double', 'grid') else 2}-36-30-78"
    if plan.kind == "office":
        return f"b_l_{look.wall}-grey-dark-3-70-28-84"
    if plan.kind == "industrial":
        return f"b_l_{look.wall}-grey-dark-1-50-64-90"
    sash = 0 if look.sash in ("double", "grid") else 2
    if float(look.size.split("x")[1]) >= 1.85:               # tall French windows
        return f"b_l_{look.wall}-stone-{frame}-{sash}-37-15-78"
    return f"b_l_{look.wall}-stone-{frame}-{sash}-38-28-80"


def mouldings(sink: Sink, plan: Plan, tier: Tier, last: bool, first: bool):
    """Floor bands and cornices that run around the outline, kept off party walls."""
    look, z = plan.look, plan.z
    trim = "b_t_" + look.trim
    if pattern("b_w_" + look.wall) == "curtain":
        return
    for ring, edges in zip(tier.rings, tier.edges):
        def out(depth, street_only=0.0):
            return np.array([0.0 if e.blank > tier.top - 1 else depth if not street_only or e.street < 25 or e.front else street_only for e in edges])

        def band(z0, z1, depth, faces="ftb", back=0.0):
            ring_box(sink, trim, ring, offset(ring, out(depth, back)), z + z0, z + z1, faces)

        if look.band == "yes" and len(tier.levels) > 2:
            band(tier.levels[1] - 0.12, tier.levels[1] + 0.12, 0.13)
            for level in tier.levels[2:-1]:
                if level < MODELLED and len(tier.levels) < 6:
                    band(level - 0.06, level + 0.06, 0.07)
                elif level > MODELLED and (len(tier.levels) - tier.levels.index(level)) % 5 == 0:
                    band(level - 0.12, level + 0.12, 0.14)
        elif look.base and first and len(tier.levels) > 2:
            band(tier.levels[1] - 0.08, tier.levels[1] + 0.08, 0.08)
        if plan.wings or plan.sheet or look.cornice == "none":
            continue
        top = tier.top
        if look.cornice == "plain":
            band(top - 0.22, top, 0.22, back=0.08)
            band(top - 0.34, top - 0.22, 0.10, back=0.05)
            continue
        band(top - 0.16, top + 0.04, 0.50, back=0.10)
        band(top - 0.30, top - 0.16, 0.38, back=0.08)
        band(top - 0.62, top - 0.52, 0.10, back=0.05)
        for i, e in enumerate(edges):
            if (e.street < 25 or e.front) and e.blank < top - 1 and e.length > 2:
                f = Frame(sink, e.a, e.b, z)
                for s in np.linspace(0.12, e.length - 0.12, max(2, round(e.length / 1.2))):
                    f.box(trim, s - 0.07, top - 0.54, 0, s + 0.07, top - 0.30, 0.30, "flrb")
