"""Who has to stop where: junctions of streets with the lights, stop and give-way signs of the map data.

The data knows most lights but only some of the signs. A mapped one is used where it stands. A junction without any
gets the signs that are usual in its part of the world, and `Junction.mapped` tells the two apart.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point

from .lanes import MAIN

NEAR = 45.0                  # a sign belongs to a junction at most this far ahead
ROUND = ("roundabout", "circular", "mini_roundabout")


@dataclasses.dataclass
class Arm:
    """One street leaving a junction."""
    road: object
    at: float                # station of the junction on the road
    way: int                 # +1 if the arm runs along the road's line, -1 against it
    direction: np.ndarray    # unit vector away from the junction
    free: float              # length of the road on this side
    control: str = ""        # "", "stop", "give_way" for traffic arriving here
    sign_at: float | None = None      # mapped place of its sign, metres from the junction
    inner: bool = False      # short piece between the two halves of a divided street
    gap: float = 0.0                 # and how long that piece is

    @property
    def inbound(self) -> bool:
        return not self.road.oneway or self.way < 0

    @property
    def outbound(self) -> bool:
        return not self.road.oneway or self.way > 0


@dataclasses.dataclass
class Junction:
    key: str
    point: np.ndarray
    arms: list[Arm]
    signals: bool = False
    mapped: bool = False     # its control is in the map data
    slip: bool = False       # only a turning lane leaves or joins a street that runs on
    group: int = -1          # the same number for all places that form one crossing for a driver

    @property
    def top(self) -> int:
        return max(MAIN[a.road.cls] for a in self.arms)


def _length(line):
    return np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))))


def _splits(arms) -> bool:
    """A street that only divides into its two carriageways, or a slip road joining: nobody stops there."""
    if len(arms) != 3:
        return False
    one = [a for a in arms if a.road.oneway]
    if len(one) == 2 and len({a.road.name for a in arms}) == 1 and arms[0].road.name:
        return one[0].direction @ one[1].direction > 0.5
    if any("link" == a.road.subclass for a in arms) and len(one) == 3:
        return True
    return False


def _is_slip(arms) -> bool:
    """A street that runs straight on, and a one-way link that leaves it, or the short lane past the corner of a crossing that joins it."""
    links = [a for a in arms if a.road.oneway and a.road.subclass == "link"]
    if len(arms) != 3 or len(links) != 1:
        return False
    a, b = (x for x in arms if x is not links[0])
    return a.direction @ b.direction < -0.7 and (links[0].outbound or links[0].free < 70)


def find(w) -> list[Junction]:
    """All places where at least three street ends meet, with their control. Kept on the world after the first call."""
    if getattr(w, "junctions", None) is not None:
        return w.junctions
    nodes: dict[str, list[Arm]] = {}
    for r in w.roads:
        if r.cls not in MAIN or r.tunnel or len(r.line) < 2:
            continue
        s = _length(r.line)
        for key, f in r.connectors:
            at = f * s[-1]
            p = np.array([np.interp(at, s, r.line[:, i]) for i in (0, 1)])
            for way in (1, -1):
                free = s[-1] - at if way > 0 else at
                if free < 1:
                    continue
                far = at + way * min(8.0, free)
                d = np.array([np.interp(far, s, r.line[:, i]) for i in (0, 1)]) - p
                nodes.setdefault(key, []).append(Arm(r, at, way, d / max(np.hypot(*d), 1e-6), free))
    out, w.forks = [], []
    for key, arms in nodes.items():
        if len(arms) == 3 and _splits(arms):
            if sum(a.road.oneway for a in arms) == 2:
                w.forks.append(arms)
        elif len(arms) > 2:
            a = arms[0]
            out.append(Junction(key, np.array(LineString(a.road.line).interpolate(a.at).coords[0]), arms, slip=_is_slip(arms)))
    w.junctions = out
    w.midblock = []                                          # lights away from junctions: (road, station, direction or None)
    w.exits = []                                             # signs on ways out of car parks and yards: (road, station, direction, kind)
    if out:
        whole = [j for j in out if not j.slip] or out        # the lights and signs around a turning lane belong to the crossing beside it
        _mapped(w, whole)
        _clusters(whole)
        _groups(out)
        _usual(w, out)
    return out


def forks(w) -> list[list[Arm]]:
    """The arms of every place where a street divides into its two carriageways."""
    find(w)
    return w.forks


def _mapped(w, found) -> None:
    streets = [r for r in w.roads if r.drivable and not r.tunnel and len(r.line) > 1]
    tree = shapely.STRtree([LineString(r.line) for r in streets])
    points = np.array([j.point for j in found])
    for f in w.features:
        lights = f.cls == "traffic_signals" or f.cls == "crossing" and (
            f.tags.get("crossing") == "traffic_signals" or f.tags.get("crossing:signals") == "yes")
        if not lights and f.cls not in ("stop", "give_way"):
            continue
        p = Point(f.x, f.y)
        k = tree.nearest(p)
        line = tree.geometries[k]
        if line.distance(p) > 12:
            continue
        r, at = streets[k], line.project(p)
        a, b = (np.array(line.interpolate(np.clip(at + d, 0, line.length)).coords[0]) for d in (-1, 1))
        along = (b - a) / max(np.hypot(*(b - a)), 1e-6)
        way = f.tags.get("traffic_signals:direction") or f.tags.get("direction") or ""
        travel = {"forward": along, "backward": -along}.get(way, along if r.oneway else None)
        if r.cls not in MAIN:
            if not lights:
                if travel is None:                           # towards the street it leads to
                    ends = [min((np.hypot(*(j - q)) for j in _street_points(w)), default=0.0) for q in (r.line[0], r.line[-1])]
                    travel = -along if ends[0] < ends[1] else along
                w.exits.append((r, at, travel, f.cls))
            continue
        off = points - (f.x, f.y)
        far = np.hypot(*off.T)
        near = np.argsort(far)[:6]
        if far[near[0]] < 4:                                 # on the junction itself
            j = found[near[0]]
            j.mapped = True
            if lights:
                j.signals = True
            else:
                everyone = f.tags.get("stop") in ("all", "4way") or len({MAIN[a.road.cls] for a in j.arms}) == 1
                for a in j.arms:
                    if a.inbound and (everyone or MAIN[a.road.cls] < j.top):
                        a.control = f.cls
            continue
        for i in near:
            if far[i] > (30 if f.cls == "crossing" else 65 if lights and way in ("forward", "backward") else NEAR):      # before a railroad they stand far ahead
                continue
            ahead = off[i] / far[i]
            if travel is not None and travel @ ahead < 0.7:
                continue
            arm = max((a for a in found[i].arms if a.inbound), key=lambda a: -(a.direction @ ahead), default=None)
            if arm is None or arm.direction @ ahead > -0.85:
                continue
            found[i].mapped = True
            if lights:
                found[i].signals = True
            else:
                arm.control, arm.sign_at = f.cls, float(far[i])
            break
        else:
            if lights and far[near[0]] > 30:
                w.midblock.append((r, at, travel))


def _street_points(w):
    """Places where something joins a street."""
    if getattr(w, "_joints", None) is None:
        w._joints = [np.array(LineString(r.line).interpolate(f, normalized=True).coords[0]) for r in w.roads if r.cls in MAIN and len(r.line) > 1 for _, f in r.connectors]
    return w._joints


def _halves(j, k, link, long) -> bool:
    """Whether two places that a road joins (`long` metres) lie on the two halves of one divided street, not one behind the other on the same half."""
    if long >= 50:
        return False
    ways = [[(a.road.name, a.direction * a.way) for a in q.arms if a.road.oneway and a.road is not link and a.road.name] for q in (j, k)]
    if any(n == m != link.name and u @ v < -0.7 for n, u in ways[0] for m, v in ways[1]):
        return True                                          # traffic runs the other way there, however slanted the road between them is
    if long >= 34:
        return False
    across = [{a.road.name for a in q.arms if a.road.oneway and a.road is not link and abs(a.direction @ d) < 0.8}
              for q in (j, k) for d in ((k.point - j.point) / max(np.hypot(*(k.point - j.point)), 1e-6),)]
    return bool(across[0] & across[1])


def _clusters(found) -> None:
    """The two halves of a crossing with a divided street share their lights."""
    tree = shapely.STRtree(shapely.points([j.point for j in found]))
    todo = [i for i, j in enumerate(found) if j.signals]
    while todo:
        i = todo.pop()
        for k in tree.query(tree.geometries[i], predicate="dwithin", distance=50.0):
            a, b = found[i], found[k]
            if b.signals:
                continue
            if any(x.road is y.road and x.way == -y.way and _halves(a, b, x.road, abs(x.at - y.at)) for x in a.arms for y in b.arms):
                b.signals = b.mapped = True
                todo.append(k)


def _groups(found) -> None:
    """Number the crossings: where divided streets meet, two or four places of the map are one crossing."""
    for i, j in enumerate(found):
        j.group = i
    ends: dict[int, list] = {}
    for j in found:
        for a in j.arms:
            if a.road.tags.get("junction") not in ROUND:
                ends.setdefault(id(a.road), []).append((a, j))
    for own in ends.values():
        for a, j in own:
            for b, k in own:
                if a.way > 0 > b.way and a.at < b.at and _halves(j, k, a.road, b.at - a.at) \
                        and not any(a.at < c.at < b.at for c, _ in own):
                    a.inner = b.inner = True
                    a.gap = b.gap = b.at - a.at
                    old, new = j.group, k.group
                    for q in found:
                        if q.group == old:
                            q.group = new


def _through(j, arm) -> bool:
    """Whether the street of an arm goes straight on over the junction."""
    return any(o.direction @ arm.direction < -0.8 for o in j.arms)


def middles(w) -> list:
    """The ground between the four carriageways where two divided streets cross. Nothing but asphalt lies there."""
    nexts: dict[int, list] = {}
    found = find(w)
    for i, j in enumerate(found):
        for a in j.arms:
            if a.inner and a.road.oneway and a.way > 0 and _through(j, a):
                k = min((k for k, q in enumerate(found) for b in q.arms if b.road is a.road and b.inner and b.way < 0 and b.at > a.at and _through(q, b)),
                        key=lambda k: np.hypot(*(found[k].point - j.point)), default=None)
                if k is not None:
                    nexts.setdefault(i, []).append(k)
    out = []
    for a in nexts:
        for b in nexts[a]:
            for c in nexts.get(b, ()):
                for d in nexts.get(c, ()):
                    if a < min(b, c, d) and len({a, b, c, d}) == 4 and a in nexts.get(d, ()):
                        out.append(shapely.MultiPoint([found[q].point for q in (a, b, c, d)]).convex_hull)
    return out


def _usual(w, found) -> None:
    """Signs by local habit where the data has none."""
    america = 14 < w.lat0 < 72 and -170 < w.lon0 < -52
    names: dict[str, float] = {}
    for r in w.roads:
        if r.cls in MAIN:
            names[r.name] = names.get(r.name, 0) + _length(r.line)[-1]
    for j in found:
        arms = [a for a in j.arms if a.inbound]
        circle = [a for a in j.arms if a.road.tags.get("junction") in ROUND]
        if circle:
            for a in arms:
                if a not in circle and not a.control:
                    a.control = "give_way"
            continue
        if j.slip:                                           # who drives on has the right of way
            for a in arms:
                if a.road.subclass == "link":
                    a.control = "give_way"
            continue
        if j.mapped or j.signals or j.top == MAIN["motorway"]:
            continue
        for a in arms:
            if len({o.road.name for o in j.arms}) == 1 and len(j.arms) == 3 and a.road.name:
                continue                                     # a loop at the end of a street
            minor = MAIN[a.road.cls] < j.top
            if a.inner and a.gap < 20:                       # the opening of a median: one lets the others go, without line or sign
                a.control = "wait"
            elif america:
                stem = len(j.arms) == 3 and (minor or len({MAIN[o.road.cls] for o in j.arms}) == 1) and max((-(a.direction @ o.direction) for o in j.arms if o is not a), default=0) < 0.75
                shorter = len(j.arms) > 3 and len({MAIN[o.road.cls] for o in j.arms}) == 1 and _lesser(a, j, names)
                if minor or stem or shorter:
                    a.control = "stop"
            elif minor and j.top >= 2:
                a.control = "give_way"


def _lesser(arm, j, names) -> bool:
    """At a crossing of equals the shorter street stops, and everybody where two main streets cross."""
    if j.top >= 3:
        return True
    return arm.road.name != max({a.road.name for a in j.arms}, key=lambda n: (names.get(n, 0), n))


def left_of(arm: Arm, j: Junction) -> list[Arm]:
    """The arms on the left of a one-way arm, seen in the direction of its traffic."""
    t = arm.direction * arm.way
    return [o for o in j.arms if o is not arm and t[0] * o.direction[1] - t[1] * o.direction[0] > 0.25]


def trim(arm: Arm, j: Junction, among=None) -> float:
    """Distance along an arm from the junction to where the kerbs of the crossing streets end (those `among` its arms)."""
    hw, out = arm.road.width / 2, 0.0
    for o in j.arms if among is None else among:
        cos = float(np.clip(arm.direction @ o.direction, -1, 1))
        if o is arm or cos < -0.87:
            continue
        sin = max(math.sqrt(1 - cos * cos), 0.3)
        out = max(out, o.road.width / 2 / sin + max(cos, 0) / sin * hw)
    return min(out, 26.0) + 1.0


SIDES = set("""north south east west northeast northwest southeast southwest n s e w ne nw se sw nord sud est ouest süd ost
norte sur este oeste sul leste oost zuid noord""".split())


def street(name: str) -> str:
    """The name without a direction in front or behind: "West Central Road" is Central Road. "North Avenue" keeps its only name."""
    words = name.split()
    for k in (0, -1):
        if len(words) > 2 and words[k].lower().strip(".") in SIDES:
            del words[k]
    return " ".join(words).lower()


def once(names, but: str = "") -> list[str]:
    """Names for the signs at one crossing: a street that changes only its direction word there is named once, by its plainest name,
    and the street `but` not at all."""
    out: dict[str, str] = {}
    for n in names:
        if n and (not but or street(n) != street(but)) and len(n) < len(out.get(street(n), n + " ")):
            out[street(n)] = n
    return list(out.values())
