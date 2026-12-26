"""Climate of a place: what grows there, what the bare ground looks like, how the light and weather are.

The zone comes from the Koeppen-Geiger map of Rubel et al. (2017), shipped as a picture with one pixel per 100 seconds of arc
(`assets/climate.png`, taken from the package kgcpy). Mountains change within one pixel, so the height above sea moves the
tree and snow lines, and the satellite land cover (`raster.cover`) has the last word on bare rock, snow and crops.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
from PIL import Image

from . import textures

ZONES = ("", "Af", "Am", "As", "Aw", "BSh", "BSk", "BWh", "BWk", "Cfa", "Cfb", "Cfc", "Csa", "Csb", "Csc", "Cwa", "Cwb", "Cwc", "Dfa", "Dfb",
         "Dfc", "Dfd", "Dsa", "Dsb", "Dsc", "Dsd", "Dwa", "Dwb", "Dwc", "Dwd", "EF", "ET", "Ocean")
GROUPS = {"jungle": "Af Am", "savanna": "As Aw", "steppe": "BSh", "prairie": "BSk", "desert": "BWh", "colddesert": "BWk",
          "warm": "Cfa Cwa", "mild": "Cfb Cfc Cwb Cwc", "dry": "Csa Csb Csc Dsa Dsb", "cold": "Dfa Dfb Dwa Dwb",
          "taiga": "Dfc Dfd Dsc Dsd Dwc Dwd", "tundra": "ET", "ice": "EF"}
OF = {z: g for g, zs in GROUPS.items() for z in zs.split()}

# group: (lawn colour, forest floor colour, wild meadow colour, soil colour, share of lawn that real yards have)
LOOKS = {
    "jungle": ((66, 92, 40), (74, 62, 38), (84, 98, 46), (134, 86, 58), 0.9),
    "savanna": ((98, 100, 52), (112, 92, 58), (146, 128, 74), (150, 98, 66), 0.7),
    "steppe": ((106, 104, 58), (124, 106, 72), (156, 138, 90), (160, 130, 94), 0.35),
    "prairie": ((96, 100, 56), (108, 98, 66), (146, 134, 84), (142, 120, 90), 0.6),
    "desert": ((92, 104, 54), (150, 128, 92), (170, 146, 104), (192, 160, 116), 0.08),
    "colddesert": ((98, 100, 60), (136, 120, 92), (150, 134, 100), (164, 144, 114), 0.2),
    "warm": ((78, 96, 48), (82, 76, 46), (98, 103, 54), (138, 96, 68), 0.95),
    "mild": ((80, 92, 50), (80, 78, 48), (90, 97, 50), (112, 94, 70), 1.0),
    "dry": ((94, 100, 56), (108, 94, 62), (150, 134, 84), (150, 122, 88), 0.55),
    "cold": ((80, 92, 50), (80, 78, 48), (92, 98, 52), (112, 94, 70), 1.0),
    "taiga": ((88, 94, 54), (78, 76, 52), (108, 104, 62), (106, 92, 74), 0.9),
    "tundra": ((98, 98, 62), (92, 86, 62), (112, 104, 68), (118, 108, 94), 0.3),
    "ice": ((104, 102, 74), (110, 104, 88), (126, 118, 92), (124, 118, 108), 0.0),
}
# only where one kind of weather rules; everywhere else the game's own changing weather stays
WEATHER = {"desert": "EXTRASUNNY", "colddesert": "EXTRASUNNY", "tundra": "CLOUDS", "ice": "SNOWLIGHT"}
WILD = ("grass", "forest", "dirt", "sand", "gravel", "rock", "snow", "meadow", "scrub", "field", "marsh", "moss", "desert")   # natural ground


@dataclasses.dataclass(frozen=True)
class Climate:
    zone: str = "Cfb"
    group: str = "mild"
    lat: float = 48.0
    altitude: float = 0.0       # metres above the sea of z = 0 on the map
    winter: bool = False        # snow lies everywhere
    lon: float = 0.0
    tones: tuple = ()           # (name, colour) of the open ground as measured by `satellite.tones`

    @property
    def tree_line(self) -> float:
        """Height above sea where trees end, roughly."""
        return float(np.interp(abs(self.lat), (0, 30, 45, 55, 62, 70, 75), (3900, 3900, 2200, 1500, 950, 250, 0)))

    @property
    def look(self):
        return LOOKS[self.group]

    @property
    def weather(self) -> str | None:
        return "XMAS" if self.winter else WEATHER.get(self.group)

    @property
    def treeless(self) -> bool:
        return self.altitude + 5.0 > 1.15 * self.tree_line


def zone_at(lat: float, lon: float) -> str:
    """Koeppen-Geiger class; at sea and on small islands the nearest land within about 60 km."""
    Image.MAX_IMAGE_PIXELS = None
    a = np.asarray(Image.open(Path(__file__).with_name("assets") / "climate.png"))
    h, w = a.shape
    y, x = int(np.clip((90 - lat) / 180 * h, 0, h - 1)), int((lon + 180) / 360 * w) % w
    for r in (0, 2, 6, 20):
        i, j = np.mgrid[max(y - r, 0):min(y + r + 1, h), x - r:x + r + 1]
        v = a[i, j % w]
        land = (v > 0) & (v < 32)
        if land.any():
            d = np.where(land, (i - y) ** 2 + (j - x) ** 2, 1 << 30)
            return ZONES[int(v.ravel()[d.argmin()])]
    return "Cfb" if 35 < abs(lat) < 62 else "ET" if abs(lat) >= 62 else "Aw"


def at(lat: float, lon: float, altitude: float = 0.0, season: str = "auto") -> Climate:
    zone = zone_at(lat, lon)
    group = OF[zone]
    if zone == "ET" and abs(lat) < 60 and altitude < 0.85 * Climate(lat=lat).tree_line:
        group = "taiga"                                      # a valley between high mountains
    return Climate(zone, group, lat, altitude, group == "ice" or season == "winter" and (zone[0] in "DE" or group in ("colddesert", "prairie") or abs(lat) > 47
                                                                                       or altitude > 900 and abs(lat) > 30), lon)


def of(w) -> Climate:
    """The climate of a map, found once."""
    if getattr(w, "climate", None) is None:
        w.climate = at(w.lat0, w.lon0, -w.z_shift, getattr(w.options, "season", "auto"))
        w.climate = dataclasses.replace(w.climate, tones=tuple(getattr(w, "tones", {}).items()))
    return w.climate


# ---------------------------------------------------------------- trees

OAKS = ["prop_tree_eng_oak_01", "prop_tree_oak_01"]
LEAFY = OAKS + ["prop_tree_maple_02", "prop_tree_maple_03", "prop_tree_birch_04"]
BIRCH = ["prop_tree_birch_01", "prop_tree_birch_02", "prop_tree_birch_03", "prop_tree_birch_03b", "prop_tree_birch_04"]
FIR = ["prop_tree_cedar_02", "prop_tree_cedar_03", "prop_tree_cedar_04", "prop_w_r_cedar_01", "prop_tree_cedar_s_01", "prop_tree_cedar_s_04",
       "prop_tree_cedar_s_05", "prop_tree_cedar_s_06"]
PINE = ["prop_tree_pine_01", "prop_tree_pine_02"]
FICUS = ["prop_tree_lficus_02", "prop_tree_lficus_03", "prop_tree_lficus_05", "prop_tree_lficus_06"]
PALM = ["prop_palm_fan_03_b", "prop_palm_fan_03_c", "prop_palm_fan_03_d", "prop_palm_med_01b", "prop_palm_sm_01a", "prop_palm_sm_01f"]
MILD = ["prop_tree_olive_01", "prop_tree_jacada_01", "prop_tree_eucalip_01"]
SOFT = ["prop_bush_med_01", "prop_bush_med_02", "prop_bush_med_03", "prop_bush_med_05", "prop_bush_med_06"]
NEAT = ["prop_bush_neat_05", "prop_bush_neat_06", "prop_bush_neat_08", "prop_bush_med_03"]
FERN = ["prop_plant_fern_01b", "prop_plant_fern_02b", "prop_bush_lrg_01b", "prop_bush_lrg_02b"]
CACTUS = ["prop_cactus_01a", "prop_cactus_01b", "prop_cactus_01c", "prop_cactus_01d", "prop_cactus_01e"]
JOSHUA = ["prop_joshua_tree_01a", "prop_joshua_tree_01c", "prop_joshua_tree_01d", "prop_joshua_tree_02b", "prop_joshua_tree_02d"]
SNOWBUSH = ["prop_snow_bush_01_a", "prop_snow_bush_03", "prop_snow_bush_04"]
# botanical names of single mapped trees
GENUS = {"quercus": OAKS, "platanus": ["prop_tree_oak_01", "prop_tree_maple_02"], "acer": ["prop_tree_maple_02", "prop_tree_maple_03"], "betula": BIRCH,
         "pinus": PINE, "picea": FIR, "abies": FIR, "larix": FIR, "pseudotsuga": FIR, "cedrus": FIR[:4], "thuja": FIR[4:], "taxus": FIR[4:],
         "cupressus": ["prop_tree_cypress_01"], "olea": ["prop_tree_olive_01"], "jacaranda": ["prop_tree_jacada_01"], "eucalyptus": ["prop_tree_eucalip_01"],
         "ficus": FICUS, "phoenix": PALM[3:], "washingtonia": PALM[:3], "trachycarpus": PALM[3:], "roystonea": PALM[:3], "cocos": PALM[:3], "prosopis": ["prop_tree_mquite_01"]}


def palette(c: Climate, height: float = 0.0) -> dict[str, list[str]]:
    """Models by use. A model that is named more often is used more often. `height` is above the sea."""
    g = c.group
    if g == "jungle":
        p = dict(street=FICUS + PALM[:4], yard=FICUS + PALM, park=FICUS * 2 + PALM, forest=FICUS * 3 + ["prop_tree_eucalip_01", "prop_tree_oak_01", "prop_palm_med_01b"],
                 bush=NEAT + ["prop_plant_palm_01a"] * 2, under=FERN + ["prop_plant_palm_01a"] * 2)
    elif g == "savanna":
        p = dict(street=FICUS + PALM[:3], yard=FICUS + PALM + MILD, park=FICUS * 2 + PALM[:4] + MILD, forest=FICUS + ["prop_tree_mquite_01", "prop_tree_olive_01", "prop_tree_eucalip_01"],
                 bush=NEAT + ["prop_agave_01", "prop_plant_palm_01a"], under=SOFT + ["prop_agave_01"])
    elif g in ("desert", "steppe"):
        p = dict(street=PALM[:3] + PALM[3:] * 2 + ["prop_tree_mquite_01"], yard=PALM[3:] + ["prop_tree_mquite_01", "prop_tree_olive_01"] * 2, park=PALM + ["prop_tree_mquite_01", "prop_tree_olive_01"] * 2,
                 forest=["prop_tree_mquite_01", "prop_tree_olive_01"], bush=["prop_agave_01", "prop_bush_med_05", "prop_bush_med_06"], under=["prop_agave_01", "prop_bush_med_05"])
    elif g == "dry":
        p = dict(street=MILD + ["prop_tree_lficus_03", "prop_palm_fan_03_c", "prop_tree_cypress_01"], yard=MILD * 2 + ["prop_tree_cypress_01", "prop_tree_oak_01", "prop_palm_sm_01a"],
                 park=MILD + PINE * 2 + ["prop_tree_cypress_01"] + OAKS, forest=PINE * 2 + ["prop_tree_oak_01", "prop_tree_olive_01", "prop_tree_mquite_01"],
                 bush=NEAT + ["prop_agave_01"], under=SOFT)
        if abs(c.lat) > 42:                                  # Oregon rather than Sicily
            p.update(street=LEAFY[2:], yard=LEAFY + FIR[4:] + ["prop_w_r_cedar_01"], park=LEAFY + FIR[:4], forest=FIR * 2 + LEAFY[:2], bush=NEAT + SOFT, under=FERN + SOFT)
    elif g == "warm":
        p = dict(street=OAKS + ["prop_tree_maple_02", "prop_tree_maple_03"], yard=LEAFY + ["prop_tree_pine_01", "prop_tree_lficus_03"], park=LEAFY * 2 + PINE,
                 forest=LEAFY[:3] * 2 + PINE * 2, bush=NEAT + SOFT, under=FERN + SOFT)
        if abs(c.lat) < 31:                                  # Florida, Taiwan, southern Brazil
            p.update(street=OAKS + PALM[:3], yard=OAKS + PALM + FICUS, park=OAKS * 2 + PALM[:3] + FICUS)
    elif g in ("taiga", "tundra", "ice"):
        p = dict(street=BIRCH + FIR[4:], yard=BIRCH + FIR[4:], park=BIRCH + FIR, forest=FIR * 2 + BIRCH[1:4] + PINE, bush=SOFT, under=SOFT)
    elif g in ("prairie", "colddesert"):
        p = dict(street=LEAFY[2:], yard=LEAFY[1:] + FIR[4:6], park=LEAFY + PINE, forest=PINE * 2 + FIR[:3] + ["prop_tree_oak_01"], bush=SOFT + NEAT, under=SOFT)
    else:                                                    # mild and cold: central Europe, New England, Japan's north
        p = dict(street=["prop_tree_maple_02", "prop_tree_maple_03", "prop_tree_birch_04", "prop_tree_oak_01"], yard=LEAFY + BIRCH[2:4] + FIR[4:5],
                 park=LEAFY * 2 + BIRCH[2:] + FIR[3:4], forest=LEAFY[:3] * 2 + BIRCH[4:] + FIR[:2] + PINE[:1], bush=NEAT + SOFT, under=FERN + SOFT)
    america = c.lon < -30
    if g == "savanna" and -20 < c.lon < 52:                  # Africa: acacias first, a palm here and there
        acacia = ["prop_tree_mquite_01"] * 6 + FICUS + ["prop_tree_olive_01"]
        p.update(yard=acacia + PALM[4:5], park=acacia + PALM[4:5], forest=acacia)
    if g in ("desert", "steppe", "colddesert") and america:
        dry = ["prop_tree_mquite_01", "prop_desert_iron_01"]
        tall = ["prop_tree_eucalip_01", "prop_tree_lficus_02", "prop_tree_lficus_06", "prop_tree_olive_01"]              # planted shade; palms are the exception
        if g != "colddesert":
            p.update(street=dry * 3 + tall + PALM[2:4], yard=dry * 3 + tall + PALM[4:], park=dry * 2 + tall * 2 + PALM[2:4])
        p.update(forest=dry + (JOSHUA if 33 < c.lat < 38.5 and -119 < c.lon < -112 else []), yard=p["yard"] + dry, under=CACTUS + ["prop_bush_dead_02", "prop_agave_01"])
    elif g == "desert" and c.lat < -10:                      # Australia, the Kalahari and the Karoo: gums or acacias, no date palms
        tree = ["prop_tree_eucalip_01"] * (4 if c.lon > 110 else 1) + ["prop_tree_mquite_01"] * 4
        p.update(under=["prop_bush_dead_02", "prop_bush_med_05"], forest=tree, yard=tree + FICUS[:2], park=tree + FICUS[:2], street=tree + FICUS[:2] + PALM[3:4])
    elif g == "desert":                                      # where trees grow in the Sahara or Arabia, people planted date palms
        p.update(under=["prop_bush_dead_02", "prop_bush_med_05"], forest=PALM[3:5] * 3 + ["prop_tree_mquite_01", "prop_tree_olive_01"])
    elif g == "colddesert":
        p.update(under=["prop_bush_dead_02", "prop_bush_med_05"])
    if g in ("steppe", "savanna") and 61 < c.lon < 110:      # India and its neighbours: neem, fig and mango, palms are rare
        shade = FICUS * 4 + ["prop_tree_eng_oak_01", "prop_tree_eucalip_01", "prop_tree_mquite_01"]
        p.update(street=shade, yard=shade + ["prop_palm_med_01b"], park=shade * 2 + PALM[3:5], forest=shade)
    elif g == "steppe" and not america:                      # Africa, the Near East, inland Spain: acacias, olives, some palms
        p.update(street=FICUS + ["prop_tree_mquite_01", "prop_tree_olive_01"] * 2 + PALM[3:5], yard=["prop_tree_mquite_01", "prop_tree_olive_01"] * 3 + PALM[3:5])
    if height > 0.55 * c.tree_line and abs(c.lat) > 25:      # mountain forest
        p.update(forest=FIR * 3 + PINE + (BIRCH[1:3] if height < 0.8 * c.tree_line else []), yard=FIR[4:] + BIRCH[1:3], park=FIR + BIRCH)
    if c.winter:                                             # leaves have fallen: snowy firs and bare trunks
        snowy = ["prop_snow_tree_03_e", "prop_snow_tree_03_h", "prop_snow_tree_03_i"]
        p = {k: snowy * 4 + ["prop_s_pine_dead_01"] for k in p}
        p.update(bush=SNOWBUSH, under=SNOWBUSH)
    return p


def species(tags: dict) -> list[str] | None:
    """Models for a mapped tree whose kind is known."""
    name = " ".join(str(tags.get(k, "")) for k in ("genus", "species", "taxon")).lower().split()
    for n in name:
        if n in GENUS:
            return GENUS[n]
    return {"needleleaved": FIR + PINE, "palm": PALM}.get(tags.get("leaf_type"))


# ---------------------------------------------------------------- colours

SOILS = {"grass": 0, "forest": 1, "meadow": 2, "scrub": 2, "dirt": 3, "desert": 3}
BASE = {"grass": (80, 92, 50), "forest": (80, 78, 48), "meadow": (92, 98, 52), "scrub": (138, 124, 82), "dirt": (122, 102, 76), "desert": (184, 156, 116)}
ROCK = {"desert": (166, 128, 94), "colddesert": (158, 126, 98), "steppe": (148, 126, 100), "dry": (142, 124, 102), "savanna": (138, 110, 88)}      # elsewhere grey
SNOWED = {"track": 0.45, "track_wood": 0.45, **dict.fromkeys(WILD, 0.95), "road": 0.10, "lot": 0.3, "parking": 0.22, "cobble": 0.3, "sidewalk": 0.35, "paving": 0.35, "drive": 0.35, "concrete": 0.45,
          "chalk": 0.95, "bark": 0.8, "court_blue": 0.8, "court_green": 0.8, "track_red": 0.8, "track_blue": 0.8, "track_grey": 0.8, "turf": 0.9, "turf_dark": 0.9, "chalk_yellow": 0.95, "curb": 0.2, "planks": 0.5, "wall": 0.12, "y_hedge": 0.45, "zebra": 0.1}


def dress(name: str, img: np.ndarray, c: Climate) -> np.ndarray:
    """A ground or roof picture in the colours of the climate, with snow on it in winter."""
    img = np.asarray(img)
    if name in SOILS and (c.group != "mild" or name not in ("grass", "forest")):
        f = np.asarray(c.look[SOILS[name]], float) / BASE[name]
        img = np.clip(img[..., :3] * f, 0, 255).astype(np.uint8)
    measured = dict(c.tones)
    tone = measured.get({"desert": "bare", "dirt": "bare", "gravel": "bare", "sand": "bare", "scrub": "low", "meadow": "low", "forest": "low", "grass": "low"}.get(name))
    if name == "scrub" and tone is None:
        tone = measured.get("bare")
    if tone:
        mean = img[..., :3].mean((0, 1))
        much = {"gravel": 0.6, "sand": 0.6, "meadow": 0.6, "forest": 0.6, "grass": 0.3}.get(name, 1.0)
        img = np.clip(img[..., :3] * (1 + much * (np.asarray(tone, float) / mean - 1)), 0, 255).astype(np.uint8)
    if name == "rock":
        red = 31 < c.lat < 40 and -115 < c.lon < -103        # Colorado plateau
        tone = np.multiply(measured["bare"], 0.86) if "bare" in measured else (160, 116, 88) if red else ROCK.get(c.group)
        if tone is not None:
            img = np.clip(img[..., :3] * (np.asarray(tone, float) / img[..., :3].mean((0, 1))), 0, 255).astype(np.uint8)
    if not c.winter:
        return img
    share = 0.85 if name.startswith("b_r_") else SNOWED.get(name, 0.0)
    if not share or img.shape[0] != img.shape[1]:
        return img
    rng, n = textures.rng_for("snow " + name), img.shape[0]
    broad, fine = textures.band(rng, n, 6, 20), textures.band(rng, n, n / 10, n / 3)
    if share > 0.6:                                          # a closed cover, a little ground showing through where it is thin
        k = np.clip(0.95 + 0.025 * broad - 0.16 * np.clip(fine - 1.9, 0, 1), 0.7, 0.985)
    else:                                                    # trodden, driven on and salted: a soft veil without sharp spots
        k = np.clip(share * (1 + 0.14 * broad + 0.14 * fine), 0, 0.75)
    white = np.asarray((212, 218, 227), float) * (1 + 0.012 * broad + 0.012 * fine)[..., None]
    out = img[..., :3] * (1 - k[..., None]) + white * k[..., None]
    out = np.clip(out, 0, 255).astype(np.uint8)
    return np.dstack((out, img[..., 3])) if img.shape[2] == 4 else out
