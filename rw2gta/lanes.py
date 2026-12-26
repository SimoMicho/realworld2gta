"""How a street is divided across its width: car lanes each way, turn lanes, parking and cycle strips.

Counts come from OpenStreetMap tags (`osm.way_tags`). A stretch without them takes over the lanes of the next stretch
of the same street that has them, and only then do rules by class and region decide. `Layout` gives every offset in metres to
the left of the road's line, looking along it. Traffic keeps right everywhere, as it does in the game.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import shapely

GUTTER = 0.4                 # between the kerb and the first lane
WIDE, SLIM, LEAST = 3.7, 3.35, 2.75      # width of a lane in North America, elsewhere, and where houses leave no room
MOST = 7                     # lanes each way that the path files can hold
STRIP = {"parallel": 2.2, "diagonal": 4.6, "perpendicular": 5.2}
MAIN = {"motorway": 6, "trunk": 5, "primary": 4, "secondary": 3, "tertiary": 2, "unclassified": 1, "residential": 1, "living_street": 0}


@dataclasses.dataclass
class Layout:
    """`forward` lanes along the line, `backward` against it, `centre` is a shared left-turn lane between them."""
    forward: int
    backward: int
    centre: int = 0
    lane: float = 3.5
    side: tuple = (0.0, 0.0)             # parking and cycle strips at the (left, right) kerb
    cycle: tuple = (0.0, 0.0)            # how much of them, next to the cars, is for bicycles
    turns: tuple = ((), ())              # arrows of the (forward, backward) lanes, each from the driver's left to right
    painted: bool = True
    known: bool = False                  # counted in the map data, not guessed

    @property
    def width(self) -> float:
        return (self.forward + self.backward + self.centre) * self.lane + 2 * GUTTER + sum(self.side)

    @property
    def right(self) -> float:            # edge of the rightmost forward lane
        return -self.width / 2 + GUTTER + self.side[1]

    @property
    def divide(self) -> tuple[float, float]:
        """Where the forward lanes end and where the backward lanes begin."""
        a = self.right + self.forward * self.lane
        return a, a + self.centre * self.lane

    @property
    def axis(self) -> float:
        """The line the game counts lanes from: between the directions, or the middle of a one-way street."""
        return sum(self.divide) / 2 if self.backward else self.right + self.forward * self.lane / 2


def _int(text):
    try:
        return int(float(str(text).split(";")[0]))
    except ValueError:
        return None


def metres(text) -> float | None:
    """A width such as `7.5`, `7,5 m` or `24'`."""
    text = str(text or "").strip().replace(",", ".")
    try:
        if text.endswith(("'", "ft", '"')):
            feet, _, inches = text.replace("ft", "'").rstrip('"').partition("'")
            return (float(feet) + float(inches.strip() or 0) / 12) * 0.3048
        return float(text.removesuffix("m").strip())
    except ValueError:
        return None


def _arrows(text) -> tuple:
    return tuple(tuple(t for t in lane.split(";") if t and t != "none") for lane in text.split("|")) if text else ()


def pockets(turns) -> int:
    """Lanes that only turn off: they end at the junction and are not part of the street's usual count."""
    return sum(bool(t) and not any("through" in a or "merge" in a for a in t) for t in turns)


def _sides(tags, key):
    """Value of a tag for the (left, right) side."""
    both = tags.get(f"{key}:both")
    return tags.get(f"{key}:left", both), tags.get(f"{key}:right", both)


def from_tags(tags: dict, oneway: bool, america: bool) -> tuple | None:
    """(forward, backward, centre, turns) as far as the tags tell, else None."""
    total, f, b = (_int(tags[k]) if k in tags else None for k in ("lanes", "lanes:forward", "lanes:backward"))
    ahead, back = _arrows(tags.get("turn:lanes:forward") or (tags.get("turn:lanes") if oneway else "")), _arrows(tags.get("turn:lanes:backward"))
    if oneway:
        n = total or f or len(ahead)
        return (min(n, MOST), 0, 0, (ahead if len(ahead) == n else (), ())) if n else None
    centre = min(1, _int(tags.get("lanes:both_ways", 0)) or 0) or int("turn:lanes:both_ways" in tags)
    f, b = f or len(ahead) or None, b or len(back) or None
    if total and total >= 2:
        if f and b:
            centre = centre or int(total == f + b + 1)
        elif f or b:
            other = max(1, total - centre - (f or b))
            f, b = f or other, b or other
        else:
            if (total - centre) % 2 and america:
                centre = 1
            f = (total - centre + 1) // 2
            b = max(1, total - centre - f)
    elif total == 1:
        f = b = 1                                            # one track for both directions
    if not (f and b):
        return None
    return min(f, MOST), min(b, MOST), centre, (ahead if len(ahead) == f else (), back if len(back) == b else ())


def strips(tags: dict) -> tuple[tuple, tuple]:
    """((left, right) width of parking and cycle strips together, of the cycle part) on the carriageway."""
    side, cycle = [0.0, 0.0], [0.0, 0.0]
    old = {"parallel", "diagonal", "perpendicular"}
    for k, (kind, way) in enumerate(zip(_sides(tags, "parking"), ("left", "right"))):
        turned = tags.get(f"parking:{way}:orientation") or tags.get("parking:both:orientation")
        former = tags.get(f"parking:lane:{way}") or tags.get("parking:lane:both")
        if kind in ("lane", "street_side") or former in old:
            side[k] += STRIP.get(turned or former, STRIP["parallel"])
    ways = _sides(tags, "cycleway")
    for k, kind in enumerate(ways):
        if kind == "lane" or kind is None and tags.get("cycleway") == "lane":
            cycle[k] = 1.6
            side[k] += 1.6
    return tuple(side), tuple(cycle)


def assign(w, around=()) -> None:
    """Give every street of a world its `layout`, and its width to go with it. `around` are streets outside the map
    whose lanes may continue into it."""
    america = 14 < w.lat0 < 72 and -170 < w.lon0 < -52
    usual = WIDE if america else SLIM
    streets = [r for r in w.roads if r.cls in MAIN]
    counted = {id(r): from_tags(r.tags, r.oneway, america) for r in streets}
    base = {}                                                # lanes each way without turn lanes
    counted |= {id(r): from_tags(r.tags, r.oneway, america) for r in around}
    for r in (*streets, *around):
        c = counted[id(r)]
        if c:
            f, b = max(1, c[0] - pockets(c[3][0])), max(1, c[1] - pockets(c[3][1])) if c[1] else 0
            base[id(r)] = f, b, c[2] if not any(c[3]) else 0
    _spread([*streets, *around], base)
    widened = _across(w, streets, counted, base) if america else {}
    streets = [r for r in w.roads if r.cls in MAIN]
    walls = shapely.STRtree([b.poly for b in w.buildings if b.min_height < 4])
    for r in streets:
        c, near = widened.get(id(r)) or counted.get(id(r)), base.get(id(r))
        turns, known = ((), ()), bool(c or near)
        if c:
            f, b, centre, turns = c
        elif near:
            f, b, centre = near
        else:
            f, b, centre = _guess(r, america)
        side, cycle = strips(r.tags)
        given = r.tags.get("width") and metres(r.tags["width"])
        plan = Layout(f, b, centre, usual, side, cycle, turns, r.tags.get("lane_markings") != "no", known)
        many = f + b + centre > (1 if r.oneway else 2)
        if given and given > 2:
            plan.lane = float(np.clip((given - 2 * GUTTER - sum(side)) / (f + b + centre), LEAST, 5.5))
        elif not many and not (c and r.oneway):              # an ordinary street: its class says how wide it is
            plan.lane = max((r.width - 2 * GUTTER) / (f + b + centre), LEAST)
            if r.oneway:
                plan.lane = min(plan.lane, 4.2 if any(side) else 5.4)
        elif not many and not any(side):                     # one lane beside parked cars nobody has mapped
            plan.lane = max(min(r.width, 5.6) - 2 * GUTTER, usual)
        room = _room(r, walls)
        if plan.width > room:
            if not known and many:                           # a narrow old street has no second lane
                plan.forward, plan.backward, plan.centre = 1, min(b, 1), 0
                plan.lane = min(plan.lane, (r.width - 2 * GUTTER) / (plan.forward + plan.backward))
            n = plan.forward + plan.backward + plan.centre
            plan.lane = max(LEAST, min(plan.lane, (room - 2 * GUTTER - sum(side)) / n))
        r.layout, r.width, r.lanes = plan, plan.width, plan.forward + plan.backward + plan.centre
    _share(streets)


def _across(w, streets, counted, base, reach=90.0) -> dict:
    """Lanes of the halves of a divided street at a crossing with a main road, where nobody counted them: {id(road): lanes as in from_tags}.

    Both sides of such a crossing are built alike. Whoever drives up finds as many lanes as go on behind it, and a lane for turning left
    if those who come from the other side have one; it takes its room from the median. Behind the crossing all lanes that led there go on."""
    from .world import split_road
    starts: dict = {}
    for r in streets:
        if r.oneway and len(r.line) > 1:
            for c, f in r.connectors:
                if f < 1e-6:
                    starts.setdefault(c, []).append(r)
    long = lambda r: float(np.hypot(*np.diff(r.line, axis=0).T).sum())
    unit = lambda v: v / max(np.hypot(*v), 1e-9)
    into, out = (lambda r: unit(r.line[-1] - r.line[-2])), (lambda r: unit(r.line[1] - r.line[0]))
    last = lambda r: next((c for c, f in r.connectors if f > 1 - 1e-6), None)
    ways = [r for r in streets if r.oneway and MAIN[r.cls] >= 2 and r.subclass != "link" and len(r.line) > 1]
    through = lambda r: max(1, counted[id(r)][0] - pockets(counted[id(r)][3][0])) if counted[id(r)] else base[id(r)][0] if id(r) in base else 0

    def behind(r):
        """The road that goes straight on behind the crossing, over the short pieces between its halves."""
        d, at, gone, crossed = into(r), r, 0.0, False
        while gone < 45:
            on = starts.get(last(at), ())
            crossed |= any(abs(d @ out(o)) < 0.5 and MAIN[o.cls] >= 3 for o in on)
            o = max((o for o in on if d @ out(o) > 0.9), key=lambda o: d @ out(o), default=None)
            if o is None:
                return None
            if long(o) > 30:
                return o if crossed else None
            gone, at = gone + long(o), o
        return None

    found: dict = {}
    for q in ways:                                           # q is counted, and what lies across is not
        if not counted[id(q)]:
            continue
        o = behind(q)
        if o is not None and not counted[id(o)] and through(q) > through(o):
            found.setdefault(id(o), (o, True, through(q), False))
        if not any("left" in a and len(a) == 1 for a in counted[id(q)][3][0][:1]):
            continue
        d = into(q)
        for r in ways:
            to = r.line[-1] - q.line[-1]
            if counted[id(r)] or long(r) <= 30 or d @ into(r) > -0.95 or not 0 < d @ to < 45 or not 0 < d[0] * to[1] - d[1] * to[0] < 25:
                continue
            o = behind(r)
            if o is not None:
                found[id(r)] = r, False, max(through(r), through(o) or _guess(o, True)[0]), True
    out_ = {}
    for r, leaving, n, left in found.values():
        lanes_ = (n + left, 0, 0, ((("left",), *((),) * n) if left else (), ()))
        if long(r) > reach + 60:                             # only near the crossing
            f = reach / long(r)
            parts = split_road(r, [f if leaving else 1 - f])
            k = next(i for i, x in enumerate(w.roads) if x is r)
            w.roads[k:k + 1] = parts
            for p in parts:
                counted[id(p)] = None
                if id(r) in base:
                    base[id(p)] = base[id(r)]
            r = parts[0 if leaving else -1]
        out_[id(r)] = lanes_
    w.widened = [r for r in w.roads if id(r) in out_]        # also keeps them alive: they are known by their id
    return out_


def _share(streets) -> None:
    """The two halves of a divided street are drawn as far apart as they are: narrower lanes if they would overlap."""
    one = [r for r in streets if r.oneway and not r.bridge and len(r.line) > 1]
    lines = [shapely.linestrings(r.line) for r in one]
    tree, fit = shapely.STRtree(lines), {}
    for k, (r, line) in enumerate(zip(one, lines)):
        at = np.linspace(0.1, 0.9, 7) * line.length
        p, q = (shapely.get_coordinates(shapely.line_interpolate_point(line, at + d)) for d in (0.0, 0.5))
        gap = np.full(len(p), np.nan)
        for i in tree.query(line, predicate="dwithin", distance=r.width):
            o = lines[i]
            if i == k:
                continue
            s = shapely.line_locate_point(o, shapely.points(p))
            a, b = (shapely.get_coordinates(shapely.line_interpolate_point(o, s + d)) for d in (0.0, -0.5))
            away = np.hypot(*(a - p).T)
            facing = (((q - p) * (b - a)).sum(1) > 0.2) & (np.abs(((q - p) * (a - p)).sum(1)) < 0.2 * away + 0.1)
            share = 2 * away * r.width / (r.width + one[i].width)
            gap = np.where(facing & (away > 3), np.fmin(gap, share), gap)
        if np.isfinite(gap).sum() > 3:
            fit[k] = float(np.nanmedian(gap))
    for k, wide in fit.items():
        r, n = one[k], one[k].layout.forward
        if wide < r.width:
            r.layout.lane = max(LEAST, min(r.layout.lane, (wide - 2 * GUTTER - sum(r.layout.side)) / n))
            r.width = r.layout.width


def _guess(r, america) -> tuple[int, int, int]:
    """Lanes by class where nobody has counted them."""
    big = r.cls in ("motorway", "trunk") or r.cls == "primary" and america
    if r.subclass == "link":
        return 1, 0 if r.oneway else 1, 0
    if r.oneway:
        return {"motorway": 3, "trunk": 2, "primary": 2, "secondary": 2 if america else 1}.get(r.cls, 1), 0, 0
    return (2, 2, 0) if big else (1, 1, 0)


def _spread(streets, base) -> None:
    """Hand the lanes on along each street, nearest stretch first. A divided stretch counts one direction."""
    ends: dict = {}
    for r in streets:
        for c, _ in r.connectors:
            ends.setdefault(c, []).append(r)
    front = [r for r in streets if id(r) in base]
    while front:
        after = []
        for r in front:
            f, b, centre = base[id(r)]
            for c, _ in r.connectors:
                for o in ends[c]:
                    if id(o) in base or not o.name or o.name != r.name or "link" in (o.subclass, r.subclass):
                        continue
                    if o.oneway == r.oneway:
                        same = _along(r, o)
                        base[id(o)] = (f, b, centre) if same or r.oneway else (b, f, centre)
                    elif r.oneway:
                        base[id(o)] = f, f, 0
                    else:
                        base[id(o)] = max(f, b), 0, 0
                    after.append(o)
        front = after


def _along(a, b) -> bool:
    """Whether two stretches that meet are drawn in the same direction."""
    ends = np.array([[np.hypot(*(p - q)) for q in (b.line[0], b.line[-1])] for p in (a.line[0], a.line[-1])])
    i, j = np.unravel_index(ends.argmin(), ends.shape)
    return i != j


def _room(r, walls) -> float:
    """Width that the houses along a road leave for it, with narrow pavements."""
    if not len(walls.geometries) or r.bridge or r.tunnel:
        return np.inf
    line = shapely.segmentize(shapely.linestrings(r.line), 6.0)
    pts = shapely.points(shapely.get_coordinates(line))
    (at, _), d = walls.query_nearest(pts, max_distance=20.0, return_distance=True, all_matches=False)
    if len(at) < 0.1 * len(pts) + 1:
        return np.inf
    return 2 * max(float(np.percentile(d, 15)) - 1.2, 2.4)
