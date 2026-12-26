"""Vehicle path nodes (.ynd) from the road network.

`Graph` is the drivable network in local coordinates: nodes joined at Overture connectors,
sampled along the curves, every place reachable from every other. `build` turns it into one
file per 512 m cell. Flag meanings follow CodeWalker's YndFile and the statistics of vanilla
files (alleys are "switched off": cars drive through them but do not spawn there).
"""
from __future__ import annotations

import dataclasses

import numpy as np
import shapely
from shapely.geometry import LineString

from fivefury import Vector2, Vector3
from fivefury.ynd import YndJunction, YndLink, YndNetwork, YndNode, YndNodeSpecialType

from . import junctions, rail
from .ground import CURB

CELL, GRID_MIN, GRID_N = 512.0, -8192.0, 32
STEP = 22.0          # longest gap between nodes
MIN_GAP = 4.0        # nodes stay further apart than this
LANE, NARROW_LANE = 5.5, 4.0   # lane widths the game knows
THROUGH_CENTRE = 15  # link width code: single track, both directions use the middle
RANK = {"motorway": 6, "trunk": 5, "primary": 4, "secondary": 3, "tertiary": 2, "residential": 1,
        "unclassified": 1, "living_street": 1, "service": 0}
SPEED = {"motorway": 3, "trunk": 2, "primary": 2, "service": 0, "living_street": 0}
DENSITY = {"motorway": 12, "trunk": 12, "primary": 11, "secondary": 9, "tertiary": 7, "residential": 4,
           "unclassified": 4, "living_street": 3, "service": 1}

GROUP = 2                                   # value of nearly every vanilla node
NO_BIG_VEHICLES = 32
CLOSED = 128 | 16                           # switched off, now and by default: no car spawns there
JUNCTION, HIGHWAY, ALLEY = 4, 64, CLOSED | 1    # alley: also not for GPS
NARROW, INTO_DEAD_END, FROM_DEAD_END = 2, 4, 8


def cover(w, *names):
    """Union of the ground layers with these names, as far as they exist."""
    return shapely.union_all([w.layers[n] for n in names if n in w.layers])


@dataclasses.dataclass
class Link:
    a: int
    b: int
    road: object
    forward: int        # lanes a -> b
    backward: int       # lanes b -> a
    narrow: bool
    width: int


@dataclasses.dataclass
class Arm:
    """One street at a junction."""
    direction: np.ndarray   # unit vector away from the junction
    width: float
    rank: int
    next: int               # neighbouring node
    inbound: bool           # traffic may drive towards the junction
    outbound: bool


def lanes(road) -> tuple[int, int, bool, int]:
    """Lanes forward and backward, narrow flag and width code that fit the carriageway."""
    if road.layout:
        p = road.layout
        if p.backward and p.forward + p.backward == 2 and p.lane < 2.8:
            return 1, 1, True, THROUGH_CENTRE
        return p.forward, p.backward, p.lane < LANE - 0.3, round(p.centre * p.lane)       # the width code is the gap between the directions
    side = road.width if road.oneway else road.width / 2
    if not road.oneway and side < 3.2:
        return 1, 1, True, THROUGH_CENTRE
    n = min(4, max(1, int((side + 0.4) / NARROW_LANE)))
    return n, 0 if road.oneway else n, side / n < LANE - 0.3, 0


class Graph:
    def __init__(self, w):
        self.xy: list[tuple[float, float]] = []
        self.links: list[Link] = []
        decks = {id(d.road): d for d in getattr(getattr(w, "strata", None), "decks", None) or getattr(w, "decks", ())}    # bridges that get built
        roads = [r for r in w.roads if r.drivable and not r.tunnel and len(r.line) > 1 and (not r.bridge or id(r) in decks)
                 and not (r.subclass == "driveway" and LineString(r.line).length < 120)]      # each drive of a house would be a crossing where cars brake
        self.deck: dict[int, object] = {}       # nodes on a bridge
        # connectors used by several roads, or in the middle of one, become shared nodes
        uses: dict[str, int] = {}
        for r in roads:
            for key, _ in r.connectors:
                uses[key] = uses.get(key, 0) + 1
        main: dict[str, float] = {}      # half width of the widest street at each real junction
        arms: dict[str, int] = {}
        for r in roads:
            if r.cls != "service":
                for key, at in r.connectors:
                    arms[key] = arms.get(key, 0) + (1 if at < 1e-6 or at > 1 - 1e-6 else 2)
                    main[key] = max(main.get(key, 0.0), r.width / 2)
        area = w.extent.buffer(-2.0).difference(w.water)
        area = area.difference(shapely.union_all([b.poly for b in w.buildings if b.min_height < 4.0]).buffer(0.8, quad_segs=2))       # half a car
        above = w.extent.buffer(-2.0)
        shapely.prepare(above)
        shapely.prepare(area)
        ids: dict[object, int] = {}
        tracks, self.slow = rail.spans(w), set()
        for k, r in enumerate(roads):
            line = LineString(r.line)
            if line.length < 1.0:
                continue
            stops = {0.0: (k, 0), line.length: (k, 1)}
            for key, at in r.connectors:
                if uses[key] > 1:
                    s = float(np.clip(at, 0, 1)) * line.length
                    s = 0.0 if s < 0.5 else line.length if s > line.length - 0.5 else s
                    stops[s] = key
            s = sorted(stops)
            clear = [main.get(stops[x], 0.0) + 7.0 if arms.get(stops[x], 0) > 2 else 0.0 for x in s]
            dist, key = [s[0]], [stops[s[0]]]
            for i in range(1, len(s)):
                inner = self._sample(line, s[i - 1], s[i], clear[i - 1], clear[i])
                dist += [*inner, s[i]]
                key += [(k, float(x)) for x in inner] + [stops[s[i]]]
            if id(r) in tracks:
                dist, key = self._off_tracks(k, line.length, dist, key, tracks[id(r)], [x for x, c in zip(s, clear) if c])
            pts = shapely.get_coordinates(shapely.line_interpolate_point(line, dist))[:, :2]
            shift = r.layout.axis if r.layout else 0.0
            if abs(shift) > 0.3 and len(pts) > 2:            # the game counts lanes from the line between the directions
                t = np.gradient(pts, axis=0)
                t /= np.maximum(np.hypot(*t.T), 1e-6)[:, None]
                own = np.array([isinstance(q, tuple) for q in key])[:, None]
                pts = pts + own * shift * np.column_stack((-t[:, 1], t[:, 0]))
            deck = decks.get(id(r))
            room = above if deck else area
            inside = shapely.contains_xy(room, pts[:, 0], pts[:, 1])
            free = shapely.covers(room, shapely.linestrings(np.stack((pts[:-1], pts[1:]), 1)))
            f, b, narrow, width = lanes(r)
            for i in range(len(pts)):
                if inside[i] and key[i] not in ids:
                    ids[key[i]] = len(self.xy)
                    self.xy.append(tuple(pts[i]))
                if inside[i] and any(a - 6 < dist[i] < b + 6 for a, b in tracks.get(id(r), ())):
                    self.slow.add(ids[key[i]])
                if inside[i] and deck:
                    self.deck[ids[key[i]]] = deck
                if i and inside[i] and inside[i - 1] and free[i - 1]:
                    self._link(ids[key[i - 1]], ids[key[i]], r, f, b, narrow, width)
        self._connect()
        self._describe(w)

    @staticmethod
    def _off_tracks(k, length, dist, key, tracks, junctions):
        """Cars wait at nodes, so none lies on a track or between it and a crossing close by; one lies where the stop line is."""
        got = {x: q for x, q in zip(dist, key)}
        own = lambda q: isinstance(q, tuple) and q[1] not in (0, 1)
        for a, b in tracks:
            lo, hi = a - rail.STOP, b + rail.STOP
            for x in junctions:
                if b < x < b + 24:
                    hi = x
                elif a - 24 < x < a:
                    lo = x
            got = {x: q for x, q in got.items() if not (own(q) and lo - MIN_GAP < x < hi + MIN_GAP)}
            for x in (lo, hi):
                if 0 < x < length and min(abs(x - o) for o in got) > MIN_GAP:
                    got[x] = (k, float(x))
        dist = sorted(got)
        return dist, [got[x] for x in dist]

    @staticmethod
    def _sample(line, s0, s1, clear0, clear1):
        """Distances of the nodes between two stops: near junctions, at bends, and at most STEP apart."""
        need = [s0]
        gap = s1 - s0
        if clear0 and gap > clear0 * 1.5:
            need.append(s0 + clear0)
        if clear1 and gap > (clear0 + clear1) * 1.4:
            need.append(s1 - clear1)
        need.append(s1)
        c = np.asarray(line.simplify(0.4).coords)[1:-1, :2]
        bends = shapely.line_locate_point(line, shapely.points(c)) if len(c) else []
        for b in np.sort(bends):
            if s0 < b < s1 and min(abs(b - x) for x in need) > MIN_GAP:
                need.append(float(b))
        need.sort()
        out = []
        for a, b in zip(need, need[1:]):
            n = max(1, int(np.ceil((b - a) / STEP)))
            out += [a + (b - a) * i / n for i in range(0 if a > s0 else 1, n)]
        return out

    def _link(self, a, b, road, f, bk, narrow, width):
        if a == b or any({l.a, l.b} == {a, b} for l in self.links[-40:]):
            return
        self.links.append(Link(a, b, road, f, bk, narrow, width))

    def _connect(self):
        """Drop parallel links and scraps; open one-way streets that would trap cars at the map edge."""
        seen, links = set(), []
        for l in self.links:
            k = (min(l.a, l.b), max(l.a, l.b))
            if k not in seen:
                seen.add(k)
                links.append(l)
        n = len(self.xy)
        parts = components(n, [(l.a, l.b) for l in links] + [(l.b, l.a) for l in links])
        size = np.bincount(parts, minlength=n)
        links = [l for l in links if size[parts[l.a]] >= 6]
        self._turn_back(links)
        def loops():
            way = [(l.a, l.b) if l.forward else (l.b, l.a) for l in links]
            return components(n, way + [(l.b, l.a) for l in links if l.forward and l.backward])
        strong = loops()                                     # no way back: a main road or a ramp stays empty rather than getting traffic against its direction
        links = [l for l in links if strong[l.a] == strong[l.b] or RANK[l.road.cls] < 3 and l.road.subclass != "link"]
        strong = loops()
        for l in links:
            if strong[l.a] != strong[l.b]:
                l.forward, l.backward = max(1, l.forward), max(1, l.backward)
        parts = components(n, [(l.a, l.b) for l in links] + [(l.b, l.a) for l in links])
        size = np.bincount(parts, minlength=n)
        links = [l for l in links if size[parts[l.a]] >= 6] or links
        # Dead ends get one lane each way, as in all of the game's own files: uneven lanes there hang the game.
        degree = np.bincount([i for l in links for i in (l.a, l.b)], minlength=n)
        for l in links:
            if 1 in (degree[l.a], degree[l.b]):
                l.forward = l.backward = 1
        keep = sorted({i for l in links for i in (l.a, l.b)})
        new = {old: i for i, old in enumerate(keep)}
        self.xy = np.array([self.xy[i] for i in keep]).reshape(-1, 2)
        for l in links:
            l.a, l.b = new[l.a], new[l.b]
        self.links = links
        self.deck = {new[i]: d for i, d in self.deck.items() if i in new}

    def _turn_back(self, links, reach=45.0, wide=170.0):
        """Where the map edge cuts a divided road, lead its outgoing carriageway into the incoming one."""
        ends: dict[int, list[Link]] = {}
        for l in links:
            ends.setdefault(l.a, []).append(l)
            ends.setdefault(l.b, []).append(l)
        out, into = [], []
        for i, (l, *more) in ends.items():
            if not more and l.road.cls != "service" and not (l.forward and l.backward):
                (out if (l.b == i) == bool(l.forward) else into).append(i)
        gaps = sorted((float(np.hypot(*np.subtract(self.xy[a], self.xy[b]))), a, b) for a in out for b in into)
        used = set()
        for gap, a, b in gaps:
            one, two = ends[a][0], ends[b][0]
            far = RANK[one.road.cls] >= 4 and one.road.cls == two.road.cls and "link" not in (one.road.subclass, two.road.subclass)      # wide medians
            if gap < (wide if far else reach) and not used & {a, b}:
                used |= {a, b}
                links.append(Link(a, b, ends[a][0].road, 1, 0, True, 0))

    def _describe(self, w):
        n = len(self.xy)
        self.near: list[list[tuple[Link, int]]] = [[] for _ in range(n)]
        for l in self.links:
            self.near[l.a].append((l, l.b))
            self.near[l.b].append((l, l.a))
        self.road = [max((l.road for l, _ in x), key=lambda r: RANK[r.cls]) for x in self.near]
        self.dead = self._dead_ends()
        for l in self.links:                                 # nor are there several lanes on the way into a dead end
            if self.dead[l.a] and self.dead[l.b] and l.forward and l.backward:
                l.forward = l.backward = 1
        streets = [sum(l.road.cls != "service" for l, _ in x) for x in self.near]
        self.junction = {i: self._arms(i) for i in range(n) if streets[i] >= 3}
        self.signals: set[int] = set()
        self.stops: set[int] = set()        # approach nodes that have to give way
        found = junctions.find(w)
        if not self.junction or not found:
            return
        nodes = list(self.junction)
        tree = shapely.STRtree(shapely.points(self.xy[nodes]))
        for j in found:
            hit, d = tree.query_nearest(shapely.Point(j.point), return_distance=True, all_matches=False)
            if not len(hit) or d[0] > 1.5:
                continue
            i = nodes[hit[0]]
            if j.signals:
                self.signals.add(i)
                continue
            for a in self.junction[i]:
                sign = max(j.arms, key=lambda o: o.direction @ a.direction)
                if sign.control and a.inbound and len(self.near[a.next]) == 2 and sign.direction @ a.direction > 0.8:
                    self.stops.add(a.next)

    def _arms(self, i):
        out = []
        for l, j in self.near[i]:
            d = self.xy[j] - self.xy[i]
            inbound = l.backward if l.a == i else l.forward
            outbound = l.forward if l.a == i else l.backward
            if l.road.cls != "service":
                out.append(Arm(d / max(np.hypot(*d), 1e-6), l.road.width, RANK[l.road.cls], j, inbound > 0, outbound > 0))
        return out

    def _dead_ends(self):
        """Order in which cul-de-sacs peel off when loose ends are removed one by one (0 = through road)."""
        degree = [len(x) for x in self.near]
        order = [0] * len(self.near)
        queue = [i for i, d in enumerate(degree) if d == 1]
        for turn, i in enumerate(queue, 1):
            order[i] = turn
            for _, j in self.near[i]:
                degree[j] -= 1
                if degree[j] == 1 and not order[j]:
                    queue.append(j)
        return order if len(queue) < 0.6 * len(self.near) else [0] * len(self.near)


def components(n: int, edges) -> np.ndarray:
    """Strongly connected component of every node (Tarjan, iterative)."""
    out: list[list[int]] = [[] for _ in range(n)]
    for a, b in edges:
        out[a].append(b)
    index, low, comp = [-1] * n, [0] * n, np.full(n, -1)
    stack, count, found = [], 0, 0
    for root in range(n):
        if index[root] >= 0:
            continue
        work = [(root, -1)]
        while work:
            v, k = work.pop()
            if k < 0:
                index[v] = low[v] = count
                count += 1
                stack.append(v)
            for k in range(max(k, 0), len(out[v])):
                u = out[v][k]
                if index[u] < 0:
                    work += [(v, k), (u, -1)]
                    break
                if comp[u] < 0:
                    low[v] = min(low[v], low[u])
            else:
                if low[v] == index[v]:
                    while True:
                        u = stack.pop()
                        comp[u] = found
                        if u == v:
                            break
                    found += 1
    return comp


def _heightmap(w, surface, origin, centre, half):
    """2 m height grid of a junction, which the game uses as road surface for distant cars."""
    lo = np.floor((centre + origin[:2] - half) * 4) / 4
    n = int(np.ceil(2 * half / 2)) + 1
    gx, gy = np.meshgrid(lo[0] + 2.0 * np.arange(n), lo[1] + 2.0 * np.arange(n))
    z = surface(gx.ravel() - origin[0], gy.ravel() - origin[1]) + origin[2]
    lo_z = np.floor(z.min() * 32) / 32
    hi_z = max(np.ceil(z.max() * 32) / 32, lo_z + 1 / 32)
    data = np.clip(np.round((z - lo_z) / (hi_z - lo_z) * 255), 0, 255).astype(np.uint8)
    return YndJunction(position=Vector2(float(lo[0]), float(lo[1])), min_z=float(lo_z), max_z=float(hi_z),
                       heightmap_dim_x=n, heightmap_dim_y=n, heightmap=data.tobytes())


def _crossings(g, w):
    """Pairs of points on both sides of a street where pedestrians cross, one pair per junction arm.

    Cars stop for whoever crosses there. On the street with the right of way that looks as if they stopped for nothing, so there is
    one only with lights or where a crossing is mapped.
    """
    from . import roads
    main = [k for k, r in enumerate(w.roads) if r.cls in roads.RANK and not r.tunnel and len(r.line) > 1]
    lines = {k: LineString(w.roads[k].line) for k in main}
    known = roads._crossings(w, main, lines, shapely.STRtree([lines[k] for k in main]))[0]
    known = shapely.STRtree([lines[k].interpolate(at) for k, spots in known.items() for at, style in spots if style])
    walks = cover(w, "sidewalk", "drive")
    shapely.prepare(walks)
    out = []
    for i, arms in g.junction.items():
        reach, top = max(a.width for a in arms) / 2, max(a.rank for a in arms)
        for a in arms:
            if i not in g.signals and a.rank == top and top > 1 and not len(known.query(shapely.Point(g.xy[i] + a.direction * (reach + 4)), predicate="dwithin", distance=7.0)):
                continue
            side = np.array((-a.direction[1], a.direction[0])) * (a.width / 2 + 1.1)
            for back in (2.0, 4.0, 6.0, 8.0):       # behind the rounding of the corner
                mid = g.xy[i] + a.direction * (reach + back)
                p = np.array((mid + side, mid - side))
                if shapely.contains_xy(walks, p[:, 0], p[:, 1]).all():
                    out.append(p)
                    break
    return out


def _tight(w, g: Graph) -> np.ndarray:
    """Nodes that lorries avoid: alleys, and narrow streets between houses, where one turning lorry blocks everybody for good."""
    small = [RANK[r.cls] == 0 or r.cls == "living_street" for r in g.road]
    narrow = [r.width < (5.0 if r.oneway else 8.0) for r in g.road]
    homes = shapely.STRtree([b.poly for b in w.buildings])
    houses = np.zeros(len(g.xy), bool)
    houses[homes.query(shapely.points(g.xy), predicate="dwithin", distance=12.0)[0]] = True
    return np.array(small) | np.array(narrow) & houses


def build(w, g: Graph, surface, origin) -> dict[str, bytes]:
    """All .ynd files. `surface(x, y)` gives the ground height in local coordinates."""
    if not len(g.xy):
        return {}
    origin = np.asarray(origin, float)

    def place(xy):
        """Stored precision is 1/4 m; keep clear of cell borders so that the cell is never ambiguous."""
        p = np.round((xy + origin[:2]) * 4) / 4
        p[np.mod(p - GRID_MIN, CELL) == 0] += 0.25
        z = np.round((surface(xy[:, 0], xy[:, 1]) + origin[2]) * 32) / 32
        return np.column_stack((p, z))

    def on_deck(deck):
        return lambda x, y: deck.z(x, y) - CURB

    pos = place(g.xy)
    for i, d in g.deck.items():
        pos[i, 2] = np.round((on_deck(d)(*g.xy[i]) + origin[2]) * 32) / 32
    approach = {a.next for i in g.signals for a in g.junction[i] if a.inbound and len(g.near[a.next]) == 2}
    special = YndNodeSpecialType
    nodes = []
    run = {0: 0}                        # distance walked so far, a spreading value vanilla files carry too
    for i in range(len(pos)):
        for l, j in g.near[i]:
            run.setdefault(j, (run.get(i, 0) + int(np.hypot(*(pos[i] - pos[j])[:2]))) & 127)
    tight = _tight(w, g)
    for i, near in enumerate(g.near):
        road = g.road[i]
        alley = road.cls == "service"
        state = ALLEY if alley else CLOSED if len(near) == 1 else 0
        if len(near) > 2:
            state |= JUNCTION
        if road.cls == "motorway" or (road.cls == "trunk" and road.oneway):
            state |= HIGHWAY
        kind = special.NONE
        if len(near) > 2 and i not in g.junction:
            kind = special.FALSE_JUNCTION
        elif i in approach:
            kind = special.TRAFFIC_LIGHT
        elif i in g.stops:
            kind = special.GIVE_WAY
        links = []
        for l, j in near:
            out = l.a == i
            shape = NARROW if l.narrow else 0
            if g.dead[j] and (not g.dead[i] or g.dead[j] < g.dead[i]):
                shape |= INTO_DEAD_END
            elif g.dead[i]:
                shape |= FROM_DEAD_END
            links.append(YndLink(target_key=j, shape_flags=shape, width=l.width,
                                 lanes_to_other_node=l.forward if out else l.backward,
                                 lanes_from_other_node=l.backward if out else l.forward,
                                 distance=max(1, min(255, int(np.linalg.norm(pos[i] - pos[j]))))))
        nodes.append(YndNode(
            node_id=i, key=i, position=Vector3(*map(float, pos[i])), group=GROUP,
            movement_flags=NO_BIG_VEHICLES if tight[i] else 0,
            state_flags=state, special=kind, speed=0 if i in g.slow else SPEED.get(road.cls, 1), distance_hash=run.get(i, 0),
            density=DENSITY[road.cls], dead_endness=7 if g.dead[i] else 0, links=links,
            junction=_heightmap(w, on_deck(g.deck[i]) if i in g.deck else surface, origin, g.xy[i], max(a.width for a in g.junction[i]) / 2 + 5.0)
            if i in g.junction else None))
    for p in _crossings(g, w):
        q = place(p)
        ids = len(nodes), len(nodes) + 1
        for k in (0, 1):
            nodes.append(YndNode(
                node_id=ids[k], key=ids[k], position=Vector3(*map(float, q[k])), special=special.PED_CROSSING,
                speed=1, density=8, dead_endness=7, links=[YndLink(
                    target_key=ids[1 - k], lanes_to_other_node=1, lanes_from_other_node=1,
                    distance=max(1, int(np.linalg.norm(q[0] - q[1]))))]))
    return {f"nodes{y.area_id}.ynd": y.to_bytes() for y in YndNetwork.from_nodes(nodes).build_ynds()}
