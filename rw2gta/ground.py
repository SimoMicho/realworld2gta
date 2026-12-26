"""Ground surface: one gapless mesh of streets, yards, car parks, shores and beds.

The plane is partitioned into patches (paint, road, sidewalk, land cover, water). All patch
borders plus a regular grid are noded together and polygonised, so neighbouring triangles
always share their vertices. Where two patches differ in height, such as kerbs, quays and
bridge abutments, the shared edge gets a vertical face.

Water: z = 0 is the game's own ocean, so the sea is just ground below zero. Lakes and rivers
above it get a flat textured sheet without collision over a shallow bed; it only looks like
water, nobody can swim in it. Tunnels are left out.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from . import bridges, climate, gardens, look, nature, rail, roads, sports, terrain
from .mesh import MeshBuilder
from .world import STREETS, World

CURB = 0.14
CELL = 12.5
SNAP = 0.02                  # noding precision; borders closer than this merge
SHIFT = (0.0, 0.0)           # where the grid of SNAP begins; blocks.build moves it when an outline cannot be snapped
RIBBON = 0.7                 # ground between two pieces of asphalt narrower than this becomes asphalt
RAMP = 1.3                   # length of the dropped kerb in front of a driveway
LAND, ROAD, BED, APRON, PLATFORM = range(5)

# land_use / land classes by ground cover; earlier covers win
COVER = [
    ("snow", {"glacier", "snow"}), ("sand", {"beach", "sand", "bunker"}), ("gravel", {"riverbed", "shingle", "scree", "quarry"}),
    ("rock", {"bare_rock", "rock", "cliff"}), ("field", {"farmland"}), ("marsh", {"wetland"}), ("scrub", {"scrub", "shrub", "heath"}),
    ("paving", {"pedestrian", "plaza", "platform"}), ("concrete", {"pier"}),
    ("grass", {"park", "grass", "garden", "grave_yard", "cemetery", "golf_course", "recreation_ground", "pitch",
               "playground", "village_green", "flowerbed", "fairway", "green", "tee", "rough"}),
    ("forest", {"forest", "wood", "orchard"}), ("meadow", {"meadow", "grassland"}),
    ("dirt", {"brownfield", "construction", "landfill", "farmyard", "allotments"}),
]
BUSINESS = {"retail", "commercial", "industrial", "military"}
# material: (metres per texture repeat, collision)
MATERIAL = {
    "road": (8.0, "TARMAC"), "lot": (8.0, "TARMAC"), "parking": (2 * roads.AISLE, "TARMAC"), "sidewalk": (4.5, "CONCRETE_PAVEMENT"),
    "mark_white": (2.0, "TARMAC"), "mark_yellow": (2.0, "TARMAC"), "zebra": (1.2, "TARMAC"), "drive": (4.0, "CONCRETE"),
    "cobble": (4.0, "COBBLESTONE"), "paving": (4.0, "PAVING_SLAB"), "concrete": (6.0, "CONCRETE"), "grass": (8.0, "GRASS"), "forest": (7.0, "SOIL"),
    "dirt": (7.0, "DIRT_TRACK"), "sand": (7.0, "SAND_LOOSE"), "gravel": (5.0, "GRAVEL_SMALL"), "rock": (9.0, "ROCK"),
    "snow": (12.0, "SNOW_LOOSE"), "meadow": (9.0, "GRASS_LONG"), "scrub": (9.0, "GRASS_SHORT"), "field": (9.0, "MUD_HARD"), "planks": (2.4, "WOOD_SOLID_MEDIUM"), "marsh": (9.0, "MARSH"),
    "moss": (9.0, "ROCK_MOSSY"), "desert": (11.0, "SAND_COMPACT"),
    "seabed": (10.0, "SAND_UNDERWATER"), "pool": (4.0, "CONCRETE"),
    "rail": (2.0, "METAL_SOLID_MEDIUM"),
    "chalk": (2.0, "GRASS"), "bark": (4.0, "SAND_LOOSE"), "court_blue": (6.0, "TARMAC"), "court_green": (6.0, "TARMAC"), "track_red": (6.0, "TARMAC"), "track_blue": (6.0, "TARMAC"), "track_grey": (6.0, "TARMAC"),
    "turf": (6.0, "GRASS"), "turf_dark": (6.0, "GRASS"), "chalk_yellow": (2.0, "GRASS"),
}


@dataclasses.dataclass
class Patch:
    geom: Polygon
    material: str
    kind: int = LAND
    origin: tuple = (0.0, 0.0)
    angle: float | None = 0.0   # texture direction; None follows the nearest street
    lake: bool = False


class Strata:
    """The partition of the plane: which patch covers a point, and how high it lies."""

    def __init__(self, w: World, patches: list[Patch], roadway, decks):
        self.w, self.patches, self.decks = w, patches, decks
        self.tree = shapely.STRtree([p.geom for p in patches])
        edges = [_edges(p.geom) for p in patches]
        self.edges = np.array([e for v in edges for e in v], object)
        self.owner = np.repeat(np.arange(len(patches)), [len(v) for v in edges])
        self.edge_tree = shapely.STRtree(self.edges)
        for g in (roadway, *(p.geom for p in patches), *(d.outline for d in decks)):
            shapely.prepare(g)
        self.roadway, self.rail = roadway, None
        self.kinds = np.array([p.kind for p in patches])

    def label(self, x, y):
        """Patch index per point; slivers between patches take the nearest one."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        out = np.full(x.shape, -1)
        if not x.size:
            return out
        for i in np.sort(self.tree.query(box(x.min(), y.min(), x.max(), y.max()))):
            todo = np.nonzero(out < 0)[0]
            if not len(todo):
                break
            out[todo[shapely.contains_xy(self.patches[i].geom, x[todo], y[todo])]] = i
        todo = np.nonzero(out < 0)[0]
        if len(todo):
            p, g = self.edge_tree.query_nearest(shapely.points(x[todo], y[todo]), all_matches=False)
            out[todo[p]] = self.owner[g]
        return out

    def under(self, x, y):
        """Index of the bridge above each point, or -1."""
        out = np.full(np.shape(x), -1)
        for i, d in enumerate(self.decks):
            out[shapely.contains_xy(d.outline, x, y)] = i
        return out

    def level(self, kind, x, y):
        """Height of a point on a patch of the given kind."""
        if kind == BED:
            return self.w.sample(self.w.bed, x, y)
        z = self.w.sample(self.w.land, x, y)
        if kind == ROAD:
            return z - CURB
        if kind == APRON:
            far = shapely.distance(self.roadway, shapely.points(x, y))
            return z - CURB * (1 - np.clip(far / RAMP, 0, 1))
        if kind == PLATFORM:
            return z + self.rail.rise(np.asarray(x), np.asarray(y))
        return z

    def below(self, deck, z, x, y):
        """Lower the ground under a deck, leaving an abutment at its ends."""
        d = self.decks[deck]
        return np.minimum(z, d.z(x, y) - d.depth - 0.1)

    def z(self, x, y):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        fx, fy = x.ravel(), y.ravel()
        kind, deck, out = self.kinds[self.label(fx, fy)], self.under(fx, fy), np.zeros(fx.shape)
        for k in np.unique(kind):
            m = kind == k
            out[m] = self.level(k, fx[m], fy[m])
        for k in np.unique(deck[deck >= 0]):
            m = deck == k
            out[m] = self.below(k, out[m], fx[m], fy[m])
        return out.reshape(x.shape)


def _clean(g):
    """Polygonal part of a geometry or array of geometries, snapped to a fine grid."""
    if any(SHIFT):
        g = shapely.set_precision(shapely.transform(g, lambda p: p + SHIFT), SNAP)
        g = shapely.transform(g, lambda p: p - SHIFT)
    else:
        g = shapely.set_precision(g, SNAP)
    parts = shapely.get_parts(shapely.get_parts(g))
    return shapely.multipolygons(parts[(shapely.get_type_id(parts) == 3) & (shapely.area(parts) > 0.02)])


def _split(geom, tiles):
    """Clip a map-wide geometry to every tile, halving it recursively because each cut costs its full size."""
    out = np.full(len(tiles), Polygon(), object)
    bounds = shapely.bounds(np.array(tiles, object))

    def cut(g, idx):
        if g.is_empty:
            return
        if len(idx) == 1:
            out[idx[0]] = g
            return
        b = bounds[idx]
        axis = int(np.ptp(b[:, 1]) > np.ptp(b[:, 0]))
        order = idx[np.argsort(b[:, axis], kind="stable")]
        lines = np.unique(b[:, axis])
        at = lines[len(lines) // 2]
        for half in (order[bounds[order, axis] < at], order[bounds[order, axis] >= at]):
            h = bounds[half]
            piece = shapely.intersection(g, box(h[:, 0].min(), h[:, 1].min(), h[:, 2].max(), h[:, 3].max()))
            cut(_areas(piece), half)

    cut(_areas(geom), np.arange(len(tiles)))
    return out


def _areas(g):
    if g.geom_type != "GeometryCollection":
        return g
    parts = shapely.get_parts(shapely.get_parts(g))
    return shapely.multipolygons(parts[shapely.get_type_id(parts) == 3])


def _each(op, a, b):
    """Overlay arrays of geometries, dropping the lines and points left where borders touch."""
    return np.array([_areas(g) for g in op(a, b)], object)


def _ribbons(left, low, wide=RIBBON):
    """Strips of free ground with asphalt on both sides that are too narrow for anything: in the game only their two kerbs would stand there, like a loose wall."""
    out, near = [], low.buffer(0.03)
    shapely.prepare(near)
    for g in left:
        if g.is_empty or not near.intersects(g):
            continue
        for p in shapely.get_parts(g.difference(g.buffer(-wide / 2, join_style="mitre").buffer(wide / 2 + 0.02, join_style="mitre"))):
            if p.geom_type != "Polygon" or p.length < 0.5:
                continue
            at = shapely.line_interpolate_point(p.exterior, np.arange(0.05, p.length, 0.15))
            if shapely.contains(near, at).mean() > 0.7:
                out.append(p)
    return unary_union(out) if out else None


def plan(w: World, tiles: list[Polygon]) -> Strata:
    """Decide the ground cover of the whole map. Tiles keep the geometry operations small."""
    decks = bridges.decks(w)
    land = w.extent.difference(w.water)
    feet = unary_union([b.poly for b in w.buildings if b.special != "canopy"]).buffer(0) if w.buildings else Polygon()
    roadway = _clean(roads.carriageways(w).intersection(land))
    holes = [Polygon(r) for p in shapely.get_parts(roadway) if p.geom_type == "Polygon" for r in p.interiors]
    holes = [h for h in holes if h.area < 45]                # scraps between turning lanes: a slab there only stops cars
    if holes:
        roadway = _clean(unary_union([roadway, *holes]).intersection(land).difference(feet))
    shopping = _aprons(w).difference(roadway)
    drives, paths = roads.drives(w, roadway, feet)
    apron = drives.intersection(roadway.buffer(RAMP))
    walks = roads.sidewalks(w, roadway, decks).difference(roadway)
    over, dropped = roads.walkovers(w).intersection(roadway), roads.ramps(w, roadway)
    walks = unary_union([walks, roadway]).buffer(0.7, quad_segs=2).buffer(-0.7, quad_segs=2).simplify(0.12)  # no slits along kerbs
    rings = [r for p in shapely.get_parts(unary_union([walks, roadway])) if p.geom_type == "Polygon" for r in p.interiors]
    walks = unary_union([walks, *(Polygon(r) for r in rings if Polygon(r).area < 30)]).difference(roadway)      # nor scraps of lawn between them
    walks = walks.buffer(-0.2, join_style="mitre").buffer(0.2, join_style="mitre")      # no kerbs as thin as a finger along car parks
    track = rail.Plan(w, roadway, unary_union([walks, drives]), feet, land)
    lots, bays, islands = roads.parking(w, roadway, unary_union([feet, shopping, track.bed]) if track else unary_union([feet, shopping]), walks)
    lots = _clean([p for p in shapely.get_parts(lots.difference(walks)) if p.area > 45])
    paint, crossings = roads.markings(w, roadway)
    lined = {name: [] for name, _ in COVER}
    for a in w.areas:
        for name, classes in COVER:
            if a.cls in classes:
                lined[name].append(a.poly)

    patches, left, layers = [], _each(shapely.intersection, np.array(tiles, object), land), {}

    def claim(geom, material, kind=LAND, **kw):
        nonlocal left
        if geom is None or geom.is_empty:
            return
        got = _each(shapely.intersection, left, _split(geom, tiles))
        shape = _clean(got)
        if not shape.is_empty:
            patches.append(Patch(shape, material, kind, **kw))
            left = _each(shapely.difference, left, got)

    # small textured pieces first; they are cut from `roadway` and `lots` below
    inner = [Patch(_clean(g), "rail", {"road": ROAD, "apron": APRON, "land": LAND}[kind]) for g, kind in track.strips if not g.is_empty]
    inner += [Patch(_clean(g), "lot", {"road": ROAD, "apron": APRON}[kind]) for g, kind in track.seals if not g.is_empty]
    if not track.panel.is_empty:
        inner.append(Patch(_clean(track.panel), "concrete", ROAD, angle=None))
    for g, angle in crossings:
        inner.append(Patch(_clean(g), "zebra", ROAD, tuple(shapely.get_coordinates(g)[0]) if not g.is_empty else (0, 0), angle))
    inner += [Patch(_clean(g.intersection(lots)), "parking", ROAD, tuple(o), a) for g, o, a in bays]
    inner = [p for p in inner if not p.geom.is_empty]
    for name in ("mark_white", "mark_yellow"):
        if name in paint and not paint[name].is_empty:
            inner.append(Patch(_clean(paint[name]), name, ROAD))
    patches += inner
    cut = unary_union([p.geom for p in inner]) if inner else Polygon()
    left = _each(shapely.difference, left, cut)
    stone, loose, stone_walks, stony = roads.by_surface(w)
    foot = feet.buffer(0.45, join_style="mitre").difference(feet).intersection(roadway)
    claim(foot.buffer(-0.08).buffer(0.08, join_style="mitre"), "paving" if stony else "concrete", ROAD)      # no wall stands straight in the street
    stone = stone.intersection(roadway).buffer(-0.8, quad_segs=3).buffer(1.6, quad_segs=3).buffer(-0.8, quad_segs=3).simplify(0.1).intersection(roadway)
    for square, turn, corner in _squares(stone, 8.0):
        claim(square, "cobble", ROAD, origin=corner, angle=turn)
    claim(stone, "cobble", ROAD, angle=None)
    claim(over.difference(stone).difference(loose), "sidewalk", ROAD, angle=None)
    claim(loose.intersection(roadway), "gravel", ROAD)
    claim(roadway, "road", ROAD)
    layers["road"] = roadway
    claim(feet, "concrete")
    if track:
        line = track.lines()
        for area, kind in ((track.ramps(), PLATFORM), (unary_union([p for p, _ in track.platforms]), PLATFORM)):      # cut where the ramp ends
            claim(area.intersection(line), "mark_yellow", kind)
            claim(area, "paving" if stony else "sidewalk", kind, angle=None)
        claim(track.walk, "concrete", APRON, angle=None)
        claim(track.bed, "gravel", APRON)
        claim(track.links, "sidewalk", APRON, angle=None)
        layers["rail"] = track.bed
    claim(unary_union(islands).intersection(lots) if islands else None, "grass")
    w.planters = [p.centroid.coords[0] for p in islands]
    claim(lots, "lot", ROAD)
    layers["parking"] = lots
    if getattr(w, "forecourts", None):                       # gas stations
        yard = unary_union(w.forecourts).difference(unary_union([feet, walks]))
        claim(yard, "lot", ROAD)
        layers["parking"] = unary_union([lots, yard])
    asphalt = unary_union([roadway, layers["parking"]])
    claim(_ribbons(left, asphalt), "lot", ROAD)
    claim(apron, "drive", APRON)
    claim(drives, "drive")
    layers["sidewalk"] = walks.intersection(land).difference(unary_union([feet, lots, drives, roadway]))      # people appear here
    claim(walks.intersection(dropped), "paving" if stony else "sidewalk", APRON, angle=None)
    if stony:
        for square, turn, corner in _squares(walks):
            claim(square, "paving", origin=corner, angle=turn)
    claim(walks if stony else walks.intersection(stone_walks), "paving", angle=None)
    claim(walks, "sidewalk", angle=None)
    claim(paths, "drive")
    claim(track.tram.intersection(dense) if track and not (dense := _dense(w)).is_empty else None, "paving" if stony else "sidewalk", angle=None)
    claim(track.tram, "gravel")
    claim(track.yard, "gravel")
    claim(_ribbons(left, asphalt), "lot", ROAD)              # and what the walks left over
    if w.pools:
        claim(unary_union(w.pools).buffer(1.2, join_style="mitre"), "concrete")
    fields = sports.plan(w)
    for name, geom in fields.items():
        claim(geom, name)
    claim(roads.trails(w), "gravel")
    seen = nature.wild(w)
    bare = unary_union([seen[k] for k in ("snow", "rock", "desert", "gravel", "scrub") if k in seen])
    for name, _ in COVER:
        area = unary_union(lined[name]) if lined[name] else None
        if name in ("grass", "forest", "meadow") and area is not None and not bare.is_empty:      # a park in the desert is no lawn
            area = area.difference(bare) if name != "grass" else area.difference(bare.difference(_managed(w)))
        if name == "field" and area is not None:             # rows run along each field
            for p in shapely.get_parts(area):
                claim(p, "field", angle=_long_side(p))
        claim(area, name)
    narrow = _narrow(w, left, stony)
    claim(narrow, "paving" if stony else "sidewalk", angle=None)
    dense = _dense(w)
    if not dense.is_empty:                                   # city blocks: unmapped ground is paved, not lawn
        for square, turn, corner in _squares(_areas(dense.intersection(unary_union([p for p in left if not p.is_empty])))):
            claim(square, "paving" if stony else "sidewalk", origin=corner, angle=turn)
        claim(dense, "paving" if stony else "sidewalk", angle=None)
    yards, courts, business = _fill(w, left)
    claim(courts, "paving" if stony else "concrete")
    if business is not None:                                 # no car park where no car gets to: mountain villages, islands
        ways = [shapely.LineString(r.line) for r in w.roads if r.drivable and not r.tunnel and not r.bridge and len(r.line) > 1]
        business = _areas(business.intersection(unary_union(ways).buffer(70, quad_segs=2))) if ways else None
        business = None if business is None or business.is_empty else business
    if business is not None:                                 # forecourts: a walk along the shops, a green edge, marked bays
        claim(shopping.intersection(business), "sidewalk", angle=None)
        layers["sidewalk"] = unary_union([layers["sidewalk"], shopping.intersection(business)])
        field = business.difference(shopping).difference(walks.difference(roadway).buffer(-0.4).buffer(1.8)).buffer(-1.5).buffer(1.5, join_style="mitre").intersection(business)
        bays, islands = roads.stalls(field, unary_union([field, roadway, lots]).buffer(0.05))
        for g, o, a in bays:
            claim(g, "parking", ROAD, origin=tuple(o), angle=a)
        claim(unary_union(islands) if islands else None, "grass")
        w.planters += [p.centroid.coords[0] for p in islands]
        claim(field.difference(shopping), "lot", ROAD)
    mown, arid = _mown(w), climate.of(w).group in nature.ARID
    for name, area in seen.items():
        if name == "field":
            for p in shapely.get_parts(area):
                claim(p, "field", angle=_long_side(p))
        if name in ("meadow", "scrub") and not arid:         # nobody lets the lawn of a school grow into a meadow
            area = _areas(area.difference(mown))
        claim(area, name)
    hard = unary_union([g for g in (roadway, walks, lots, drives, paths, track.bed, track.links, *(p for p, _ in track.platforms), *(v.outline.buffer(4) for v in getattr(w, "venues", ()))) if g is not None])
    if track.platforms:                                      # passengers wait there
        layers["sidewalk"] = unary_union([layers["sidewalk"], track.links, *(p for p, _ in track.platforms)])
    for material, shapes in gardens.plan(w, yards, hard, unary_union([walks, roadway])).items():
        for shape, turn in shapes:
            claim(shape.intersection(yards), material, angle=turn)
    claim(yards, nature.floor_of_yards(w))
    patches.append(Patch(_clean(left), nature.floor_of_yards(w)))
    w.ground = {name: shapely.union_all([q for p in patches if p.material == name for q in shapely.get_parts(p.geom)])
                for name in {p.material for p in patches}}        # what lies where, by material alone
    for name in set(w.ground) - set(layers):
        layers[name] = w.ground[name]
    lakes = unary_union([p for p, _ in w.lakes]) if w.lakes else Polygon()
    pools = unary_union(w.pools).intersection(lakes) if w.pools else Polygon()
    for g, lake, bed in ((pools, True, "pool"), (lakes.difference(pools), True, "seabed"), (w.extent.intersection(w.water).difference(lakes), False, "seabed")):
        g = _clean(g)
        if not g.is_empty:
            patches.append(Patch(g, bed, BED, lake=lake))
    layers["water"] = w.water
    w.layers = layers
    strata = Strata(w, patches, roadway, decks)
    strata.rail = track
    return strata


def _managed(w: World):
    """Green that people water and mow, whatever the climate."""
    own = [a.poly for a in w.areas if a.cls in nature.MANAGED]
    return unary_union(own) if own else Polygon()


def _mown(w: World):
    """Grounds that are kept as lawn between their buildings."""
    own = [a.poly for a in w.areas if a.cls in nature.KEPT]
    return unary_union(own) if own else Polygon()


def _long_side(p) -> float:
    c = shapely.get_coordinates(shapely.minimum_rotated_rectangle(p))
    if len(c) < 4:
        return 0.0
    d = max((c[1] - c[0], c[2] - c[1]), key=lambda v: np.hypot(*v))
    return float(np.arctan2(d[1], d[0]))


def _squares(area, reach=5.0):
    """Open places inside a paved area, which get one direction of their own: [(shape, angle, corner)]."""
    wide = area.buffer(-reach, quad_segs=2)
    out = []
    for p in shapely.get_parts(wide):
        if p.geom_type != "Polygon" or p.area < 60:
            continue
        c = np.asarray(shapely.minimum_rotated_rectangle(p).exterior.coords)
        side = max((c[1] - c[0], c[2] - c[1]), key=lambda v: np.hypot(*v))
        out.append((p.buffer(reach, join_style="mitre", mitre_limit=2.0).simplify(0.3).intersection(area),
                    float(np.arctan2(side[1], side[0]) % np.pi), tuple(c[0])))
    return out


def _narrow(w: World, rest, everywhere):
    """Strips under two metres wide along city buildings, where grass would look odd."""
    rest = unary_union(rest)
    thin = rest.difference(rest.buffer(-1.0, quad_segs=2).buffer(1.1, quad_segs=2))
    walls = shapely.STRtree([b.poly for b in w.buildings if everywhere or b.kind not in ("house", "shed")])
    parts = [p for p in shapely.get_parts(thin) if p.geom_type == "Polygon" and p.area > 0.3]
    return unary_union([p for p in parts if len(walls.query(p, predicate="dwithin", distance=0.5))])


def _aprons(w: World, wide=1.7):
    """Walks along the walls of shops and offices, claimed only where cars would otherwise reach the wall."""
    shops = [b.poly for b in w.buildings if b.kind in ("commercial", "office", "civic", "industrial") and b.min_height < 2]
    return unary_union(shops).buffer(wide, join_style="mitre").difference(unary_union(shops)) if shops else Polygon()


def _dense(w: World, cell=10.0, reach=60.0, share=0.38):
    """Where buildings other than houses cover more than `share` of the ground."""
    built = [b.poly for b in w.buildings if b.kind not in ("house", "shed") or b.floors > 3]
    if not built:
        return Polygon()
    xs, ys = np.arange(w.x0 + cell / 2, w.x1, cell), np.arange(w.y0 + cell / 2, w.y1, cell)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    grid = np.zeros(gx.size)
    grid[np.unique(shapely.STRtree(built).query(shapely.points(gx.ravel(), gy.ravel()), predicate="within")[0])] = 1
    k = int(reach / cell)
    total = np.pad(grid.reshape(gx.shape), ((k + 1, k), (k + 1, k))).cumsum(0).cumsum(1)
    count = np.pad(np.ones(gx.shape), ((k + 1, k), (k + 1, k))).cumsum(0).cumsum(1)
    n = 2 * k + 1
    window = lambda t: t[n:, n:] - t[:-n, n:] - t[n:, :-n] + t[:-n, :-n]
    hot = window(total) > share * window(count)
    h = cell / 2
    return unary_union(shapely.box(gx[hot] - h, gy[hot] - h, gx[hot] + h, gy[hot] + h)) if hot.any() else Polygon()


def _forecourts(w: World, reach=16.0):
    """Ground between a shop and the service road that leads to it, inside a mapped shopping or business area."""
    zones = [a.poly for a in w.areas if a.cls in ("retail", "commercial")]
    shops = [b.poly for b in w.buildings if b.kind in ("commercial", "office", "industrial") and b.poly.area > 100]
    ways = [LineString(r.line) for r in w.roads if r.cls == "service" and r.subclass != "driveway" and not r.tunnel and not r.bridge and len(r.line) > 1]
    if not zones or not shops or not ways:
        return Polygon()
    near = unary_union([q.buffer(reach, quad_segs=2) for q in ways]).intersection(unary_union([b.buffer(reach, join_style="mitre") for b in shops]))
    near = near.intersection(unary_union(zones))
    homes = [b.poly.buffer(6) for b in w.buildings if b.kind in ("house", "shed")]
    streets = [LineString(r.line).buffer(r.width / 2 + 5) for r in w.roads if r.cls in STREETS and not r.tunnel and len(r.line) > 1]
    return _areas(near.difference(unary_union([*homes, *streets]))).buffer(-1.5).buffer(1.5, join_style="mitre")


def _fill(w: World, rest):
    """Split unmapped ground into yards, paved courts of dense blocks and business forecourts."""
    zones = [a.poly for a in w.areas if a.cls in BUSINESS]
    homes = [a.poly for a in w.areas if a.cls == "residential"]
    business = unary_union(zones) if zones else Polygon()
    houses = shapely.STRtree([b.poly for b in w.buildings])
    yards, courts, shops = [], [], []
    # nobody parks beside a motorway or between its ramps, whatever the zone around it is called, nor where the photo shows lawn
    fast = [shapely.LineString(r.line).buffer(r.width / 2 + 16, quad_segs=2) for r in w.roads if r.cls in ("motorway", "trunk") and not r.tunnel and len(r.line) > 1]
    verge = unary_union([*fast, *w.lawns])
    verge = verge.buffer(12, quad_segs=2).buffer(-12, quad_segs=2) if fast else verge
    front = _forecourts(w).difference(verge)                 # ground that runs on into the yards next door would count as theirs
    pieces = unary_union(rest)
    if not front.is_empty:
        shops += [q for q in shapely.get_parts(pieces.intersection(front)) if q.geom_type == "Polygon" and q.area > 60]
        pieces = pieces.difference(unary_union(shops)) if shops else pieces
    for p in shapely.get_parts(pieces):
        if p.geom_type != "Polygon" or p.area < 0.5:
            continue
        hull = Polygon(p.exterior)
        built = [w.buildings[i] for i in houses.query(hull, predicate="intersects")]
        inside = shapely.area(shapely.intersection([b.poly for b in built], hull)).sum() if built else 0
        share = inside / hull.area
        homely = sum(b.kind == "house" for b in built) > 0.6 * len(built)
        if share > (0.6 if homely else 0.42) or (p.area < 60 and share == 0 and not homes):
            courts.append(p)
        elif built and not homely and shapely.area(p.intersection(business)) > 0.4 * p.area:
            open_ = p.intersection(business.buffer(6)).difference(verge)
            shops.append(open_)
            yards.append(p.difference(open_))
        else:
            yards.append(p)
    return tuple(unary_union(v) if v else None for v in (yards, courts, shops))


# ---------------------------------------------------------------- mesh

def _edges(geom):
    """Borders as short polylines, which are fast to clip to a tile."""
    out = []
    for ring in shapely.get_parts(shapely.get_rings(shapely.get_parts(geom))):
        c = shapely.get_coordinates(ring)
        out += [c[k:k + 13] for k in range(0, len(c) - 1, 12)]
    return [LineString(c) for c in out if len(c) > 1]


def _faces(tile, near, cell):
    x0, y0, x1, y1 = tile.bounds
    nx, ny = max(1, round((x1 - x0) / cell)), max(1, round((y1 - y0) / cell))
    grid = [LineString(((x, y0), (x, y1))) for x in np.linspace(x0, x1, nx + 1)[1:-1]]
    grid += [LineString(((x0, y), (x1, y))) for y in np.linspace(y0, y1, ny + 1)[1:-1]]
    if cell <= CELL:                                         # neighbouring tiles may have finer grids, so all share the finest border
        fx, fy = np.linspace(x0, x1, 2 * max(1, round((x1 - x0) / CELL)) + 1), np.linspace(y0, y1, 2 * max(1, round((y1 - y0) / CELL)) + 1)
        grid += [LineString(np.column_stack((fx, np.full(len(fx), y)))) for y in (y0, y1)] + [LineString(np.column_stack((np.full(len(fy), x), fy))) for x in (x0, x1)]
    else:
        grid.append(box(x0, y0, x1, y1).boundary)
    cut = shapely.intersection(near, tile) if len(near) else []
    parts = [p for p in shapely.get_parts(cut) if p.geom_type == "LineString"]
    net = shapely.union_all(np.array(grid + parts, object), grid_size=SNAP)
    return shapely.get_parts(shapely.polygonize([net]))


def _triangles(faces):
    """(xy, triangles, face of each triangle), ccw, with vertices shared between all faces."""
    parts, face = shapely.get_parts(shapely.constrained_delaunay_triangles(faces), return_index=True)
    c = shapely.get_coordinates(parts).reshape(-1, 4, 2)[:, :3]
    xy, inv = np.unique(np.round(c.reshape(-1, 2), 3), axis=0, return_inverse=True)
    tri = inv.reshape(-1, 3)
    p = xy[tri]
    area = np.cross(np.column_stack((p[:, 1] - p[:, 0], np.zeros(len(p)))), np.column_stack((p[:, 2] - p[:, 0], np.zeros(len(p)))))[:, 2]
    tri[area < 0] = tri[area < 0][:, ::-1]
    ok = np.abs(area) > 1e-9
    return xy, tri[ok], face[ok]


def _normals(w, grid, x, y, e=1.5):
    dx, dy = (w.sample(grid, x + a, y + b) - w.sample(grid, x - a, y - b) for a, b in ((e, 0), (0, e)))
    return np.column_stack((-dx, -dy, np.full(len(x), 2 * e)))


def build(w: World, tiles: list[Polygon], progress=lambda *_: None, rim=()) -> list[MeshBuilder]:
    """One mesh per tile in local metres. `rim`: tiles around them that are planned but not built. Also sets `w.layers` and `w.strata` (used by `w.surface`)."""
    progress("Planning streets", 0.0)
    terrain.grade(w)
    w.strata = s = plan(w, [*tiles, *rim])
    lines = np.concatenate((s.edges, np.array([e for d in s.decks for e in _edges(d.outline)], object)))
    feet = look.foot_lines(w)
    if feet is not None:
        lines = np.concatenate((lines, np.array(_edges(feet), object)))
    tree = shapely.STRtree(lines)
    heading = _Heading(w)
    out = []
    for i, tile in enumerate(tiles):
        progress("Building ground", i / len(tiles))
        mb = MeshBuilder()
        _tile(w, s, tile, lines[tree.query(tile, predicate="intersects")], heading, mb)
        out.append(mb)
    bridges.build(w, s, tiles, out)
    rail.build(w, s, tiles, out)
    sports.build(w, tiles, out)
    gardens.build(w, tiles, out)
    return out


class _Heading:
    """Lays stones along the streets: u runs with the nearest street, v away from it, so that courses follow its bends."""

    def __init__(self, w, extend=40.0):
        groups: dict[str, list] = {}
        for k, r in enumerate(w.roads):
            if r.drivable and not r.tunnel and len(r.line) > 1:
                groups.setdefault(r.name or str(k), []).append(r.line)
        lines = [p for g in groups.values() for p in shapely.get_parts(shapely.line_merge(shapely.MultiLineString([c[:, :2] for c in g])))]
        self.lines = []
        for p in lines:
            c = shapely.get_coordinates(p.simplify(0.25))
            a, b = c[0] - c[1], c[-1] - c[-2]
            self.lines.append(np.vstack((c[0] + a / max(np.hypot(*a), 1e-6) * extend, c, c[-1] + b / max(np.hypot(*b), 1e-6) * extend)))
        self.tree = shapely.STRtree(lines)
        self.whole = np.array([LineString(c) for c in self.lines], object)
        for g in self.whole:
            shapely.prepare(g)

    def street(self, pts):
        """Index of the nearest street for each point, -1 without any."""
        out = np.full(len(pts), -1)
        if len(self.lines) and len(pts):
            p, g = self.tree.query_nearest(pts, all_matches=False)
            out[p] = g
        return out

    def along(self, street, xy):
        """(metres along, metres to the left, direction) of points beside one street."""
        c = self.lines[street]
        d = np.diff(c, axis=0)
        ln = np.maximum(np.hypot(*d.T), 1e-9)
        start = np.concatenate(([0.0], np.cumsum(ln)))
        s = shapely.line_locate_point(self.whole[street], shapely.points(xy))
        k = np.clip(np.searchsorted(start, s, side="right") - 1, 0, len(d) - 1)
        t = d[k] / ln[k][:, None]
        foot = c[k] + t * (s - start[k])[:, None]
        off = xy - foot
        side = np.sign(t[:, 0] * off[:, 1] - t[:, 1] * off[:, 0])
        return s, side * np.hypot(*off.T), np.arctan2(t[:, 1], t[:, 0])


def _laid(heading, street, corners):
    """Texture position in metres of triangle corners (n, 3, 2) that follow a street each.

    Where a triangle lies on the inside of a sharp bend this would smear the stones; such triangles are laid straight.
    """
    out = np.zeros(corners.shape)
    for k in np.unique(street):
        m = street == k
        xy = corners[m]
        if k < 0:
            out[m] = xy
            continue
        s, v, turn = heading.along(k, xy.reshape(-1, 2))
        uv = np.dstack((s.reshape(-1, 3), v.reshape(-1, 3)))
        true, laid = (np.hypot(*np.moveaxis(p - np.roll(p, 1, axis=1), 2, 0)) for p in (xy, uv))
        bad = (np.abs(laid - true) > 0.06 + 0.3 * true).any(1)
        if bad.any():
            a = np.round(np.degrees(turn.reshape(-1, 3)[bad, 0])) * np.pi / 180
            x, y = xy[bad, :, 0], xy[bad, :, 1]
            uv[bad] = np.dstack((x * np.cos(a)[:, None] + y * np.sin(a)[:, None], y * np.cos(a)[:, None] - x * np.sin(a)[:, None]))
        out[m] = uv
    return out


def _tile(w, s: Strata, tile, near, heading, mb):
    grid = w.sample(w.dem, *shapely.get_coordinates(tile.segmentize(CELL)).T)
    deep = tile.within(w.water) and np.ptp(grid) < 0.01         # open sea with a level bed
    x0, y0, x1, y1 = tile.bounds
    dots = w.sample(w.land, *np.meshgrid(np.linspace(x0, x1, 2 * max(1, round((x1 - x0) / CELL)) + 1), np.linspace(y0, y1, 2 * max(1, round((y1 - y0) / CELL)) + 1)))
    bend = np.concatenate([np.abs(d[1:-1] - (d[:-2] + d[2:]) / 2).ravel() for d in (dots, dots.T)])
    faces = _faces(tile, near, CELL * (4 if deep else 0.5 if np.percentile(bend, 95) > 0.06 else 1))      # mountains need more points
    rep = shapely.point_on_surface(faces)
    rx, ry = shapely.get_x(rep), shapely.get_y(rep)
    label, deck = s.label(rx, ry), s.under(rx, ry)
    xy, tri, face = _triangles(faces)
    label, deck = label[face], deck[face]
    kind = s.kinds[label]
    z = _heights(s, kind, deck, xy[tri])

    mats = np.array([p.material for p in s.patches], object)[label]
    p = np.dstack((xy[tri], z))
    fn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    steep = np.hypot(fn[:, 0], fn[:, 1]) > 0.95 * fn[:, 2]
    mats[steep & np.isin(mats, climate.WILD) & (np.abs(fn[:, 2]) > 0.5)] = "rock"
    angle = np.array([np.nan if q.angle is None else q.angle for q in s.patches])[label]
    free = np.isnan(angle)
    laid = np.zeros((len(tri), 3, 2))
    if free.any():
        f = np.unique(face[free])
        street = np.zeros(len(faces), int)
        street[f] = heading.street(rep[f])
        laid[free] = _laid(heading, street[face[free]], xy[tri[free]])
    origin = np.array([q.origin for q in s.patches])[label]

    snowy = climate.of(w).winter
    for m in np.unique(mats):
        k = mats == m
        size, col = MATERIAL[m]
        if snowy and m in climate.WILD:                      # the game grows green plants on grass
            col = "SNOW_LOOSE"
        place, o = xy[tri[k]].reshape(-1, 2), np.repeat(origin[k], 3, axis=0)
        a, d = np.repeat(np.where(free[k], 0.0, angle[k]), 3), place - o
        uv = np.column_stack((d[:, 0] * np.cos(a) + d[:, 1] * np.sin(a), d[:, 1] * np.cos(a) - d[:, 0] * np.sin(a)))
        uv = np.where(np.repeat(free[k], 3)[:, None], laid[k].reshape(-1, 2), uv)
        corner = np.column_stack((tri[k].ravel(), np.repeat(kind[k], 3), np.repeat(deck[k], 3), np.repeat(label[k], 3),
                                  np.round(uv * 100).astype(int)))
        _, first, inv = np.unique(corner, axis=0, return_index=True, return_inverse=True)
        pos = np.dstack((xy[tri[k]], z[k])).reshape(-1, 3)[first]
        uv = uv[first] / size
        if m in ("parking",):
            uv[:, 1] += 0.5
        grid = w.bed if m in ("seabed", "pool") else w.land
        mb.add(m, pos, uv, inv.reshape(-1, 3), normals=_normals(w, grid, pos[:, 0], pos[:, 1]), collide=col)

    lake = np.array([q.lake for q in s.patches])[label]
    if lake.any():
        idx, inv = np.unique(tri[lake], return_inverse=True)
        pos = np.column_stack((xy[idx], w.sample(w.water_z, *xy[idx].T)))
        mb.add("water", pos, xy[idx] / 8.0, inv.reshape(-1, 3), normals=np.tile((0.0, 0, 1), (len(idx), 1)), collide=None)
    _walls(w, s, tile, xy, tri, z, kind, deck, mb)


def _heights(s: Strata, kind, deck, corners):
    """Height of each triangle corner; `corners` is (n, 3, 2)."""
    z = np.zeros(corners.shape[:2])
    for k in np.unique(kind):
        m = kind == k
        c = corners[m].reshape(-1, 2)
        z[m] = s.level(k, c[:, 0], c[:, 1]).reshape(-1, corners.shape[1])
    for k in np.unique(deck[deck >= 0]):
        m = deck == k
        c = corners[m].reshape(-1, 2)
        z[m] = s.below(k, z[m].ravel(), c[:, 0], c[:, 1]).reshape(-1, corners.shape[1])
    return z


def _walls(w, s, tile, xy, tri, z, kind, deck, mb):
    """Vertical faces along edges whose two sides differ in height, and the skirt at the map edge."""
    a, b = tri[:, [0, 1, 2]].ravel(), tri[:, [1, 2, 0]].ravel()
    za, zb = z[:, [0, 1, 2]].ravel(), z[:, [1, 2, 0]].ravel()
    key = np.minimum(a, b) * len(xy) + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    same = key[order][1:] == key[order][:-1]
    i, j = order[:-1][same], order[1:][same]                   # j runs opposite to i
    single = np.ones(len(a), bool)
    single[i] = single[j] = False
    i, j = np.concatenate((i, j)), np.concatenate((j, i))      # look from each side, keep the lower one
    _faces_up(mb, xy[a[i]], xy[b[i]], za[i], zb[i], zb[j], za[j])

    e = np.nonzero(single)[0]
    p, q = xy[a[e]], xy[b[e]]
    mid, d = (p + q) / 2, q - p
    length = np.maximum(np.hypot(*d.T), 1e-9)
    beyond = mid + np.column_stack((d[:, 1], -d[:, 0])) / length[:, None] * 0.02
    x0, y0, x1, y1 = w.extent.bounds
    inside = (beyond[:, 0] > x0) & (beyond[:, 0] < x1) & (beyond[:, 1] > y0) & (beyond[:, 1] < y1)
    n = np.nonzero(inside)[0]
    if len(n):
        label = s.label(beyond[n, 0], beyond[n, 1])
        other = _heights(s, s.kinds[label], s.under(*beyond[n].T), np.stack((p[n], q[n]), 1))
        _faces_up(mb, p[n], q[n], za[e[n]], zb[e[n]], other[:, 0], other[:, 1])
    n = np.nonzero(~inside)[0]
    if len(n):
        _skirt(w, mb, p[n], q[n], za[e[n]], zb[e[n]])


def _faces_up(mb, p, q, zp, zq, top_p, top_q):
    """Faces from a lower edge p-q (its triangle on the left) up to a higher neighbour."""
    keep = (top_p + top_q - zp - zq > 0.008) & (np.hypot(*(q - p).T) > 0.01)
    if not keep.any():
        return
    p, q, zp, zq = p[keep], q[keep], zp[keep], zq[keep]
    top_p, top_q = np.maximum(top_p[keep], zp), np.maximum(top_q[keep], zq)
    d = q - p
    ln = np.hypot(*d.T)
    nrm = np.column_stack((-d[:, 1], d[:, 0])) / ln[:, None]
    u = np.stack(((q * d).sum(1) / ln, (p * d).sum(1) / ln), 1)
    high = np.maximum(top_p - zp, top_q - zq) > 0.4
    for m, k, size, tilt in (("curb", ~high, 2.0, 0.3), ("wall", high, 4.0, 0.0)):
        n = int(k.sum())
        if not n:
            continue
        pos = np.stack([np.column_stack(v) for v in ((q[k], zq[k]), (p[k], zp[k]), (p[k], top_p[k]), (q[k], top_q[k]))], 1)
        uk = u[k] - np.floor(u[k][:, 1:] / size) * size
        if m == "curb":
            v = np.tile((0.0, 0, 1, 1), (n, 1))
        else:
            v = -pos[:, :, 2] / size
        uv = np.dstack((uk[:, [0, 1, 1, 0]] / size, v))
        base = np.arange(n)[:, None] * 4
        mb.add(m, pos.reshape(-1, 3), uv.reshape(-1, 2), np.concatenate((base + (0, 1, 2), base + (0, 2, 3))),
               normals=np.repeat(np.column_stack((nrm[k], np.full(n, tilt))), 4, axis=0), collide="CONCRETE")


def _skirt(w, mb, p, q, zp, zq):
    """Slope from the map edge down to the sea floor."""
    n = len(p)
    xy, inv = np.unique(np.concatenate((p, q)), axis=0, return_inverse=True)
    x0, y0, x1, y1 = w.extent.bounds
    out = np.column_stack(((xy[:, 0] > x1 - 0.01) * 1.0 - (xy[:, 0] < x0 + 0.01),
                           (xy[:, 1] > y1 - 0.01) * 1.0 - (xy[:, 1] < y0 + 0.01)))
    top = w.height(*xy.T) - CURB
    width = 25 + np.clip(top, 0, 90) * 1.6 + np.clip(top - 90, 0, 500) * 0.8
    wobble = 1 + 0.1 * np.sin(xy.sum(1) / 70.0) + 0.05 * np.sin(xy @ (0.031, -0.023))
    rings = [(xy, np.zeros(len(xy)))]
    for f in (0.04, 0.15, 0.4, 0.7, 1.0):
        rings.append((xy + out * (width * f * (wobble if f > 0.04 else 1))[:, None],
                      top + (-16 - top) * f * f * (3 - 2 * f)))
    m = len(xy)
    pos = np.concatenate([np.column_stack(r) for r in rings])
    ia, ib = inv.ravel()[:n], inv.ravel()[n:]
    for r in range(len(rings) - 1):
        a, b, c, d = ia + r * m, ib + r * m, ib + (r + 1) * m, ia + (r + 1) * m
        quads = pos
        if r == 0:                                             # the innermost ring starts at the real edge heights
            quads = np.concatenate((pos, np.column_stack((p, zp)), np.column_stack((q, zq))))
            a, b = len(pos) + np.arange(n), len(pos) + n + np.arange(n)
        tris = np.concatenate((np.column_stack((a, d, c)), np.column_stack((a, c, b))))
        mean = np.tile(quads[tris][:, :, 2].mean(1).reshape(2, n).mean(0), 2)       # both halves of a square alike, or the shore gets teeth
        for mat, k in ((nature.floor_of_yards(w), mean > 0.6), ("sand" if climate.of(w).group in ("desert", "jungle", "savanna", "dry") else "gravel", (mean <= 0.6) & (mean > -1.5)), ("seabed", mean <= -1.5)):
            if k.any():
                idx, t = np.unique(tris[k], return_inverse=True)
                size, col = MATERIAL[mat]
                mb.add(mat, quads[idx], quads[idx, :2] / size, t.reshape(-1, 3), collide=col)
