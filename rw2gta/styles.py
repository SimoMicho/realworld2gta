"""What buildings look like, by region and kind.

Every table entry maps a `Look` field to its options. A string of options is split on spaces and
one is drawn per building, so repeating an option makes it likelier. A region overrides only the
fields it names; everything else comes from GENERIC. To add a region: add its test to `region()`
and a table to REGIONS.
"""
from __future__ import annotations

import dataclasses
import re
import zlib

import numpy as np

from . import aerial, panorama
from .facades import ROOFS, WALLS
from .world import Building, World


@dataclasses.dataclass
class Look:
    wall: str = "stucco_cream"
    base: str = ""              # ground floor wall, "" for the same as above
    gable: str = ""             # gable wall, "" for the same
    trim: str = "white"         # cornices, casings, fascias
    frame: str = "white"        # window sashes: white | dark | wood
    sash: str = "double"        # window atlas row
    roof: str = "flat"          # gable | hip | halfhip | gambrel | mansard | shed | flat
    skin: str = "shingle_grey"  # pitched roof material
    deck: str = "flat_grey"     # flat roof material
    pitch: float = 0.6
    over: float = 0.4           # eave overhang
    bay: float = 3.2            # window spacing
    size: str = "1.1x1.5"       # window width x height
    sill: float = 0.9
    arch: str = "flat"          # flat | round | segment
    casing: str = "board"       # board | lintel | surround | none
    cornice: str = "none"       # none | plain | bracket
    band: str = "no"            # floor band
    corner: str = "none"        # none | board | quoin | pilaster
    shutters: str = "none"      # none or a trim colour
    porch: str = "none"         # none | stoop | hood | porch | veranda
    garage: str = "no"
    balcony: str = "no"
    awning: str = "none"
    dormers: str = "no"
    chimney: str = "no"
    bayw: str = "no"            # bay window
    tower: str = "plain"        # massing when tall: plain | podium | stepped
    foot: str = "stucco_grey"  # plinth


BRICKS = "brick_red brick_dark brick_brown brick_orange brick_buff"
SIDINGS = "siding_white siding_white siding_cream siding_grey siding_blue siding_navy siding_sage siding_yellow siding_red siding_tan"
RENDER = "stucco_white stucco_white stucco_cream stucco_cream stucco_ochre stucco_pink stucco_grey stucco_green stucco_blue stucco_tan"
SHINGLES = "shingle_charcoal shingle_brown shingle_grey shingle_green shingle_charcoal"
FLATS = "flat_light flat_grey flat_gravel"

GENERIC = {
    "house": dict(wall=RENDER, trim="white cream", frame="white dark", sash="double casement", roof="gable gable hip", skin="tile_brown tile_red slate",
                  porch="stoop hood", garage="no no yes", chimney="yes no", casing="surround none", size="1.1x1.4 1.3x1.4 1.0x1.5"),
    "apartments": dict(wall=RENDER + " brick_red brick_buff concrete_light", trim="white stone grey", frame="white dark", sash="casement single", deck=FLATS,
                       balcony="yes yes no", band="yes no", cornice="none plain", casing="none surround", bay="3.2 3.6", size="1.5x1.5 1.3x1.5", porch="hood",
                       tower="plain podium"),
    "commercial": dict(wall=BRICKS + " stucco_cream stucco_grey stone_lime", base="", trim="stone cream dark", frame="dark white", sash="double single", deck=FLATS,
                       cornice="plain bracket", band="yes", casing="lintel surround", awning="red green blue black tan none", corner="none pilaster", bay="3.0 3.4",
                       size="1.2x1.7 1.4x1.6", tower="podium plain"),
    "office": dict(wall="glass_blue glass_green glass_grey glass_bronze concrete_light concrete_dark stone_lime", trim="dark steel grey", frame="dark", sash="single",
                   deck=FLATS, casing="none", band="yes no", size="2.2x1.8 1.6x1.8", bay="3.0", sill="0.8", tower="podium plain stepped"),
    "industrial": dict(wall="metal_white metal_grey metal_blue metal_green metal_tan brick_brown concrete_light", trim="grey dark steel", frame="dark", sash="grid",
                       roof="gable gable shed flat", skin="seam_grey", pitch="0.18 0.24", over="0.15", casing="none", bay="5.5", size="3.0x1.1", sill="2.9", foot="concrete_dark"),
    "civic": dict(wall="brick_red brick_buff stone_lime stone_sand stone_grey stucco_cream", trim="stone white", frame="white dark", sash="grid double", deck=FLATS,
                  cornice="plain bracket", band="yes", corner="quoin pilaster", casing="surround lintel", size="1.4x2.1", bay="3.4", porch="portico"),
    "religious": dict(wall="stone_lime stone_grey rubble_grey brick_red stucco_white", trim="stone", frame="dark", sash="grid", roof="gable", skin="slate tile_red",
                      pitch="1.0 1.2", size="1.2x3.4", bay="4.0", sill="1.6", arch="round", casing="surround", corner="pilaster", over="0.25"),
    "shed": dict(wall="siding_white siding_tan batten_white shake_brown stucco_grey metal_grey", trim="white grey", frame="white", roof="gable gable shed", skin="shingle_grey seam_grey",
                 pitch="0.45 0.35", over="0.2", casing="board", garage="yes", size="0.8x0.8", sill="1.1"),
}
US_HOUSE = dict(wall=SIDINGS + " shake_brown shake_grey batten_white batten_green brick_red", gable="shake_grey shake_brown same same same same", trim="white white cream",
                frame="white white dark", sash="double double grid", roof="gable gable gable hip gambrel", skin=SHINGLES, pitch="0.55 0.7 0.85", over="0.4 0.5",
                casing="board", corner="board", porch="porch porch veranda hood stoop", garage="yes no no", chimney="yes no", dormers="yes no no",
                bayw="yes no no", shutters="none none none dark green blue", bay="3.4 3.0", size="1.0x1.5 0.9x1.5 1.2x1.5", foot="stucco_grey rubble_grey")
SW_HOUSE = dict(US_HOUSE, wall="stucco_cream stucco_tan stucco_white stucco_pink stucco_terracotta", gable="same", roof="hip gable gable flat", skin="tile_orange tile_red tile_brown",
                pitch="0.35 0.42", corner="none", casing="none surround", garage="yes yes no", dormers="no", foot="stucco_tan")
MAIN_STREET = dict(wall=BRICKS + " brick_red brick_white stucco_cream stucco_tan stone_sand", cornice="bracket bracket plain", arch="flat flat flat segment round", tower="podium stepped plain",
                   casing="lintel surround", sash="double", corner="none pilaster pilaster")
EU_HOUSE = dict(wall=RENDER, base="same same same rubble_grey stone_sand", trim="white stone cream", frame="white white dark", sash="casement casement grid",
                roof="gable gable gable halfhip hip", skin="tile_red tile_red tile_orange tile_brown", pitch="0.95 1.1 0.85", over="0.3 0.35", casing="surround surround none",
                corner="none none quoin", porch="stoop hood", chimney="yes", dormers="yes yes no", shutters="none none green darkwood blue", garage="no no yes",
                bay="2.8 3.1", size="1.1x1.5 1.2x1.4", foot="stone_grey stone_sand")
MED = dict(wall="stucco_ochre stucco_pink stucco_cream stucco_terracotta stucco_white stucco_tan", skin="tile_orange tile_red", pitch="0.32 0.4", roof="gable hip hip",
           shutters="green darkwood blue none", dormers="no", sash="casement", porch="stoop hood", chimney="yes no")
UK = dict(wall="brick_red brick_red brick_brown brick_buff brick_orange stucco_white", base="same", trim="white stone", sash="double double casement", skin="slate slate_dark tile_brown",
          pitch="0.75 0.85", dormers="no no yes", bayw="yes yes no", shutters="none", casing="lintel", corner="none", porch="hood stoop", over="0.2")
PARIS = dict(wall="stone_lime stone_lime stone_lime stone_lime stucco_cream stucco_white", base="same", trim="stone stone cream", frame="white", sash="casement", cornice="plain bracket",
             band="yes", casing="surround", corner="none none quoin", balcony="yes no no", tower="plain", roof="mansard mansard mansard mansard flat", skin="seam_grey seam_grey slate",
             size="1.1x2.1 1.0x1.9", bay="2.8 3.1", sill="0.45", shutters="none none none grey", porch="none")
NORDIC = dict(wall="siding_red siding_red siding_yellow siding_white batten_white siding_grey", skin="tile_red tile_dark seam_grey", corner="board", casing="board", trim="white", shutters="none")
ASIA = dict(wall="stucco_white stucco_grey stucco_tan siding_tan metal_white concrete_light", skin="tile_dark slate_dark", roof="hip gable gable flat", pitch="0.42 0.5", frame="dark",
            sash="casement single", dormers="no", chimney="no", casing="none", porch="hood")
FLAT = dict(wall=RENDER + " stucco_terracotta stucco_terracotta concrete_light", roof="flat flat flat gable", skin="tile_orange seam_grey", pitch="0.35", porch="stoop hood", chimney="no", dormers="no")

MIDWEST = dict(US_HOUSE, wall="brick_red brick_red brick_brown brick_buff brick_orange siding_white siding_cream siding_grey siding_tan siding_sage", gable="siding_white siding_cream same same",
               roof="gable hip hip", skin="shingle_charcoal shingle_brown shingle_grey shingle_brown shingle_grey", pitch="0.4 0.5 0.6", porch="stoop hood porch", dormers="no no no yes",
               casing="board lintel", garage="yes yes no", shutters="none none dark green white")
MOUNTAIN = dict(US_HOUSE, wall="siding_wood siding_wood siding_brown siding_tan siding_grey shake_brown batten_green", base="same same rubble_grey", gable="same", trim="darkwood dark wood",
                frame="dark wood", roof="gable gable gable shed", skin="seam_grey seam_green shingle_charcoal shingle_brown", pitch="0.45 0.6 0.75", over="0.6 0.75", porch="porch veranda hood",
                corner="none board", shutters="none", foot="rubble_grey")
ALPS = dict(EU_HOUSE, wall="siding_wood siding_wood siding_brown stucco_white stucco_cream stucco_white", base="stucco_white stucco_white stucco_cream rubble_grey", trim="wood darkwood white",
            roof="gable gable gable halfhip", skin="tile_brown tile_dark slate tile_brown tile_red", pitch="0.42 0.5 0.6 0.9", over="0.8 1.0", casing="surround none", corner="none", porch="stoop hood",
            shutters="green darkwood darkwood none", balcony="yes yes no", dormers="no no yes", foot="rubble_grey stone_grey")
BALKAN = dict(EU_HOUSE, pitch="0.42 0.5 0.6", skin="tile_red tile_orange tile_brown", roof="gable hip hip", shutters="none", dormers="no no yes", garage="no yes", wall=RENDER + " brick_orange")
DESERT = dict(FLAT, wall="stucco_tan stucco_tan stucco_cream stucco_cream stucco_white stone_sand", roof="flat", porch="hood stoop", casing="none surround", shutters="none", garage="no no yes")
TROPIC = dict(FLAT, wall="stucco_cream stucco_white stucco_ochre stucco_blue stucco_green stucco_pink concrete_light brick_orange", roof="hip gable gable shed", skin="seam_grey seam_red seam_grey seam_green tile_orange",
              pitch="0.35 0.45", over="0.5 0.6", porch="veranda porch hood", garage="no")
# flat concrete roofs people live on, sun shades over the windows, faded bright paint
SOUTH_ASIA = dict(FLAT, wall="stucco_cream stucco_white stucco_pink stucco_ochre stucco_green stucco_blue stucco_tan stucco_grey concrete_light", roof="flat", casing="shade", frame="dark wood",
                  sash="casement grid", balcony="yes no", cornice="none", garage="no", porch="hood porch", shutters="none", size="1.1x1.3 1.3x1.3", bay="3.0 3.4", foot="concrete_dark")
LATIN = dict(FLAT, wall="stucco_white stucco_cream stucco_ochre stucco_terracotta stucco_pink stucco_blue stucco_tan stucco_grey brick_orange", roof="flat flat hip gable", skin="tile_orange tile_red tile_brown",
             pitch="0.35 0.42", casing="none none surround", garage="yes no no", shutters="none", frame="dark white", sash="casement single")
CHINA = dict(ASIA, wall="stucco_white stucco_white stucco_grey stucco_cream brick_grey", skin="tile_dark slate_dark tile_red", roof="gable gable flat hip", garage="no", frame="dark white")
RUSSIA = dict(EU_HOUSE, wall="siding_wood siding_brown siding_sage siding_blue siding_yellow brick_red brick_buff stucco_white", base="same", trim="white white wood",
              skin="seam_grey seam_green seam_red tile_brown", pitch="0.7 0.85 1.0", roof="gable gable halfhip hip", corner="board", casing="board", shutters="none white blue", dormers="no no yes", foot="stucco_grey")
LOWLANDS = dict(EU_HOUSE, wall="brick_red brick_red brick_brown brick_dark brick_orange brick_buff stucco_white", base="same", skin="tile_dark tile_red tile_orange tile_dark", roof="gable gable gable halfhip",
                sash="single casement double", casing="lintel none", corner="none", shutters="none", trim="white white cream", bayw="yes no no", porch="stoop hood", dormers="yes no no")
OCEANIA = dict(US_HOUSE, wall="brick_brown brick_red brick_buff brick_orange siding_white siding_cream siding_grey stucco_cream", gable="same", roof="hip hip gable", skin="tile_brown tile_dark tile_red seam_grey seam_green",
               pitch="0.4 0.45 0.5", over="0.5 0.6", porch="veranda porch hood", dormers="no", bayw="no no yes", shutters="none", chimney="no no yes", casing="none lintel", garage="yes yes no")
CAPE = dict(OCEANIA, wall="stucco_cream stucco_tan stucco_white stucco_ochre brick_brown brick_orange", skin="tile_brown tile_red tile_dark seam_grey", porch="stoop hood porch", sash="casement single")
MANSION = dict(wall=FLAT["wall"], balcony="yes yes no", awning="none", cornice="none plain")

# slabs and towers of the last seventy years look much the same everywhere
MODERN = dict(wall="concrete_light concrete_light glass_grey glass_blue metal_white metal_grey stone_lime", base="", trim="steel grey dark", frame="dark white", sash="single", roof="flat",
              cornice="none", band="yes no", casing="none", corner="none pilaster", arch="flat", size="2.0x1.6 1.6x1.7", bay="2.6 3.0", sill="0.85", shutters="none", balcony="no",
              dormers="no", chimney="no", bayw="no", tower="plain", porch="hood", awning="none")

REGIONS = {
    "us": dict(house=US_HOUSE, commercial=MAIN_STREET, shed=dict(skin=SHINGLES),
               apartments=dict(wall=BRICKS + " siding_cream siding_grey siding_tan siding_white", sash="double", casing="lintel board", cornice="plain bracket", tower="plain stepped"),
               religious=dict(wall="siding_white siding_white brick_red stone_grey", skin="shingle_charcoal slate"), office=dict(tower="podium stepped plain")),
    "us_sw": dict(house=SW_HOUSE, commercial=dict(MAIN_STREET, wall="stucco_cream stucco_tan stucco_white stucco_terracotta brick_red brick_buff"),
                  religious=dict(wall="stucco_white stucco_cream", skin="tile_red"), shed=dict(wall="stucco_tan stucco_cream", skin="tile_orange")),
    "uk": dict(house=dict(EU_HOUSE, **UK), commercial=dict(wall="brick_red brick_brown brick_buff stucco_white stone_lime", sash="double"),
               apartments=dict(wall="brick_red brick_buff brick_brown stucco_white", trim="white"), religious=dict(wall="rubble_grey stone_lime")),
    "nordic": dict(house=dict(EU_HOUSE, **NORDIC), shed=dict(wall="siding_red siding_grey", skin="seam_grey tile_red"), religious=dict(wall="stucco_white stone_grey")),
    "med": dict(house=dict(EU_HOUSE, **MED), apartments=dict(wall=MED["wall"], shutters="green darkwood none", balcony="yes", sash="casement"),
                commercial=dict(wall=MED["wall"], sash="casement"), religious=dict(wall="stone_sand stone_lime stucco_cream", skin="tile_orange", pitch="0.5"), shed=dict(skin="tile_orange")),
    "europe": dict(house=EU_HOUSE, apartments=dict(wall=RENDER, sash="casement"), commercial=dict(wall=RENDER + " stone_sand", sash="casement grid", casing="surround", cornice="plain", corner="none quoin"),
                   religious=dict(wall="stone_sand stone_grey stucco_cream", skin="tile_red slate"), shed=dict(skin="tile_red tile_brown", wall="stucco_cream stucco_grey batten_white shake_brown")),
    "france": dict(house=dict(EU_HOUSE, wall="stucco_cream stucco_white stone_sand stone_lime stucco_tan", skin="slate tile_brown tile_red", shutters="white grey blue none"),
                   apartments=PARIS, commercial=dict(PARIS, awning="red green blue black tan none"), civic=dict(PARIS, balcony="no", size="1.4x2.4", bay="3.4", porch="portico"),
                   religious=dict(wall="stone_lime", skin="slate"), shed=dict(skin="tile_brown slate", wall="stucco_cream stucco_grey")),
    "alps": dict(house=ALPS, apartments={**ALPS, "size": "1.3x1.4"}, commercial=dict(ALPS, awning="red green tan none", bay="3.2"), civic=dict(wall="stucco_white stucco_cream", roof="gable hip", skin="tile_dark tile_brown", pitch="0.7", over="0.5"),
                 religious=dict(wall="stucco_white", skin="slate_dark shake", pitch="1.3"), shed=dict(wall="siding_wood siding_brown", skin="tile_brown shake", over="0.5")),
    "balkan": dict(house=BALKAN, apartments=dict(wall=RENDER + " concrete_light", sash="casement"), commercial=dict(wall=RENDER, sash="casement", cornice="plain"),
                   religious=dict(wall="stucco_cream stone_sand stucco_white", skin="tile_red seam_grey"), shed=dict(skin="tile_red seam_grey", wall="stucco_grey siding_brown")),
    "desert": dict(house=DESERT, apartments=dict(wall=DESERT["wall"], roof="flat", balcony="yes no", sash="single casement"), commercial=dict(wall=DESERT["wall"], cornice="none plain"),
                   civic=dict(wall="stone_sand stone_lime stucco_cream", arch="round segment"), religious=dict(wall="stucco_white stone_sand stucco_cream", roof="flat"), shed=dict(roof="flat shed", wall="stucco_tan metal_grey")),
    "tropic": dict(house=TROPIC, apartments=MANSION, commercial=dict(wall=FLAT["wall"], cornice="none plain"), religious=dict(wall="stucco_white stucco_cream", skin="seam_red seam_grey", pitch="0.6"),
                   shed=dict(roof="shed gable", wall="metal_grey stucco_grey siding_brown", skin="seam_grey")),
    "asia": dict(house=ASIA, apartments=dict(wall="stucco_white stucco_tan concrete_light stucco_grey brick_white", balcony="yes")),
    "south_asia": dict(house=SOUTH_ASIA, apartments=dict(wall=SOUTH_ASIA["wall"], casing="shade", balcony="yes yes no", sash="casement single", frame="dark wood", cornice="none", band="yes"),
                       commercial=dict(wall=SOUTH_ASIA["wall"], casing="shade none", cornice="none", corner="none", sash="casement single", awning="none tan blue green", band="yes"),
                       civic=dict(wall="stucco_cream stucco_white stone_sand stucco_tan stucco_terracotta", arch="flat flat round", casing="shade surround", sash="casement"),
                       office=dict(wall="glass_blue glass_grey concrete_light stucco_white concrete_light"), religious=dict(wall="stucco_white stone_sand stucco_cream", roof="flat", arch="round"),
                       shed=dict(roof="flat shed", wall="stucco_grey metal_grey stucco_blue", skin="seam_grey")),
    "latin": dict(house=LATIN, apartments=dict(wall=LATIN["wall"] + " concrete_light", balcony="yes yes no", cornice="none", sash="casement single"),
                  commercial=dict(wall=LATIN["wall"], cornice="none none plain", corner="none", sash="casement single"), civic=dict(wall="stucco_white stucco_cream stucco_ochre stone_sand", sash="casement"),
                  religious=dict(wall="stucco_white stucco_white stucco_ochre stone_sand", skin="tile_orange", pitch="0.5"), shed=dict(roof="shed flat", wall="stucco_grey brick_orange metal_grey", skin="seam_grey")),
    "china": dict(house=CHINA, apartments=dict(wall="stucco_cream stucco_tan stucco_white stucco_grey concrete_light brick_white", balcony="yes", casing="none", cornice="none", sash="single casement"),
                  commercial=dict(wall="stucco_white stucco_grey concrete_light brick_grey stucco_cream", cornice="none", corner="none", casing="none", sash="single"),
                  civic=dict(wall="stucco_white stone_grey concrete_light stone_lime", casing="none", porch="hood"), religious=dict(wall="stucco_terracotta stucco_white brick_grey", skin="tile_dark", roof="hip", pitch="0.75", over="1.0", arch="flat"),
                  shed=dict(roof="gable flat", wall="brick_grey stucco_grey", skin="tile_dark seam_grey")),
    "russia": dict(house=RUSSIA, apartments=dict(wall="brick_white brick_buff concrete_light concrete_light stucco_cream stucco_grey", casing="none", cornice="none", sash="casement single", balcony="yes", tower="plain"),
                   commercial=dict(wall="stucco_cream stucco_ochre stucco_white brick_buff concrete_light", cornice="plain none", sash="casement"), civic=dict(wall="stucco_ochre stucco_cream stone_lime brick_buff", sash="casement"),
                   religious=dict(wall="stucco_white brick_red stucco_ochre", skin="seam_green seam_grey"), shed=dict(wall="siding_wood siding_brown metal_grey", skin="seam_grey")),
    "lowlands": dict(house=LOWLANDS, apartments=dict(wall="brick_red brick_brown brick_buff brick_orange stucco_white", sash="single casement", casing="lintel none"),
                     commercial=dict(wall="brick_red brick_brown brick_dark brick_buff stucco_white stucco_cream", sash="double single"), religious=dict(wall="brick_red brick_brown", skin="slate"),
                     shed=dict(wall="brick_red brick_brown siding_brown", skin="tile_dark tile_red")),
    "oceania": dict(house=OCEANIA, apartments=dict(wall="brick_brown brick_buff stucco_white stucco_grey concrete_light", balcony="yes"), commercial=dict(wall="brick_red brick_buff stucco_cream stucco_white", awning="tan green none", cornice="plain"),
                    religious=dict(wall="brick_red stone_sand siding_white", skin="slate seam_grey"), shed=dict(wall="metal_grey metal_tan metal_green", skin="seam_grey seam_green")),
    "cape": dict(house=CAPE, apartments=dict(wall="brick_brown brick_orange stucco_cream stucco_white concrete_light", balcony="yes"), commercial=dict(wall="stucco_cream stucco_white brick_brown stucco_tan", cornice="none plain"),
                 civic=dict(wall="brick_brown stone_sand stucco_cream"), religious=dict(wall="stucco_white brick_brown", skin="tile_brown seam_grey"), shed=dict(wall="stucco_cream metal_grey", skin="seam_grey tile_brown")),
    "levant": dict(house=dict(DESERT, wall="stone_lime stone_lime stone_lime stone_sand"), apartments=dict(wall="stone_lime stone_lime stone_sand", roof="flat", balcony="yes", casing="none", cornice="none"),
                   commercial=dict(wall="stone_lime stone_lime stucco_cream", cornice="none"), civic=dict(wall="stone_lime", arch="round flat"), religious=dict(wall="stone_lime", roof="flat"), shed=dict(roof="flat", wall="stone_lime stucco_grey")),
    "flat": dict(house=FLAT, shed=dict(roof="flat shed", wall="stucco_grey stucco_tan")),
}

for _place in ("desert", "tropic", "asia", "flat"):          # red brick and columns belong to other parts of the world
    REGIONS[_place].setdefault("civic", dict(wall="stucco_white stucco_cream concrete_light stone_lime", porch="hood"))
    REGIONS[_place].setdefault("commercial", dict(wall="stucco_white stucco_cream stucco_tan stucco_grey concrete_light brick_white", cornice="none plain", corner="none"))

# where the country says more than the place on the globe; all others go by `_region`
COUNTRIES = {"south_asia": "IN PK BD LK NP BT", "latin": "MX GT SV HN NI CR PA CO VE EC PE BO PY UY BR AR CL CU DO", "china": "CN MN HK MO", "russia": "RU BY KZ KG TJ UZ TM",
             "lowlands": "NL DK", "oceania": "AU NZ", "cape": "ZA NA BW LS SZ ZW", "levant": "IL JO PS LB", "med": "TR GR CY", "balkan": "GE AM AZ MD", "tropic": "TH VN KH LA MM MY SG ID PH TL PG PR HT JM TT",
             "desert": "SY IQ IR AF SA YE OM AE QA KW BH EG LY DZ TN MA SD MR"}
_BY_COUNTRY = {c: k for k, v in COUNTRIES.items() for c in v.split()}

US_PARTS = {"us_midwest": dict(house=MIDWEST), "us_mountain": dict(house=MOUNTAIN, commercial=dict(MAIN_STREET, wall="brick_red brick_dark brick_brown stone_sand siding_wood stucco_tan"),
                                                                   apartments=dict(wall="siding_wood siding_brown stucco_tan brick_brown", roof="gable flat", skin="seam_grey", pitch="0.4", over="0.6", balcony="yes"))}


def rules_of(where: str) -> dict:
    """The rules of a region; parts of the USA only list what differs from the rest."""
    return {**REGIONS["us"], **US_PARTS[where]} if where in US_PARTS else REGIONS[where]


def region(lat: float, lon: float, w: World | None = None) -> str:
    """The table for a place. With a world, mountain styles need real height above the sea."""
    where = _BY_COUNTRY.get(getattr(w, "country", "")) or _region(lat, lon)
    if w is not None and where in ("us_mountain", "alps") and hasattr(w, "z_shift"):
        high = float(np.median(w.dem)) - w.z_shift
        if high < (1900 if where == "us_mountain" else 430):
            return "us_midwest" if where == "us_mountain" else "europe"
    return where


def faith(b: Building, where: str) -> str:
    """church | mosque | temple (a tower over the shrine, as in India) | hall (as in the Far East). Without a word in the data the region decides."""
    if b.cls in ("mosque", "church", "cathedral", "chapel", "monastery"):
        return "mosque" if b.cls == "mosque" else "church"
    south = where == "south_asia"
    if b.cls in ("temple", "shrine"):
        return "temple" if south else "hall"
    return {"desert": "mosque", "levant": "hall", "south_asia": "temple", "asia": "hall", "china": "hall"}.get(where, "hall" if b.cls == "synagogue" else "church")


def _region(lat: float, lon: float) -> str:
    if -170 < lon < -50 and lat > 24.5:
        if (lat < 38 and lon < -103) or lat < 30.5:
            return "us_sw" if lat > 31.5 or lon > -97 else "flat"
        return "us_mountain" if 36 < lat < 52 and -117 < lon < -104.9 else "us_midwest" if 36.5 < lat < 50 and -104.9 <= lon < -80.5 else "us"
    if (5.8 < lon < 7.9 and 44.8 < lat < 46.4) or (7.9 <= lon < 15.2 and 46.0 < lat < 47.75):
        return "alps"
    if -11 < lon < 1.9 and 50 < lat < 61:
        return "uk"
    if 3 < lon < 7.3 and 51 < lat < 54 or 7.3 <= lon < 12.8 and 52.6 < lat < 58:        # brick country along the North Sea
        return "lowlands"
    if 27.5 < lon < 180 and lat > 50 or 42 <= lon < 88 and lat > 38.5 and (lon > 50 or lat > 43.6):
        return "russia"
    if -25 < lon < 42 and lat > 55:
        return "nordic"
    if -10 < lon < 36 and 34.5 < lat < 44.6:
        return "med"
    if -5 < lon < 6 and 46 <= lat < 50.2:
        return "france"
    if 16 < lon < 42 and 44.6 <= lat < 55:
        return "balkan"
    if -10 < lon < 42 and lat >= 44.6:
        return "europe"
    if 61 < lon < 92.5 and 5 < lat < 36 and not (lon < 66 and lat > 29) and not (lon > 80 and lat > 30.5):
        return "south_asia"
    if 73 < lon < 122 and lat > 21.5 or 122 <= lon < 135 and lat > 42.5:
        return "china"
    if 120 < lon < 150 and lat > 20:
        return "asia"
    if 112 < lon < 180 and lat < -10.5:
        return "oceania"
    if 34.2 < lon < 36.6 and 29.4 < lat < 34.7:
        return "levant"
    if 11 < lon < 33 and lat < -22:
        return "cape"
    if 36 <= lon < 45 and 36.8 < lat < 43.6:
        return "med"
    if -118 < lon < -34 and lat < 24.5:
        return "tropic" if -86 < lon < -59 and 10 < lat < 24.5 else "latin"
    if -18 < lon < 63 and 12 < lat < 38:
        return "desert"
    if -18 < lon < 180 and -30 < lat < 20 and not 68 < lon < 90:
        return "tropic"
    return "flat"


_CSS = {"white": (235, 235, 230), "grey": (140, 140, 140), "gray": (140, 140, 140), "black": (50, 50, 50), "red": (150, 60, 50), "brown": (120, 82, 60),
        "yellow": (210, 180, 105), "beige": (205, 190, 155), "blue": (100, 130, 155), "green": (130, 150, 120), "orange": (180, 105, 65), "pink": (205, 160, 142)}
_MATERIAL = {"brick": "brick", "stone": "ashlar", "sandstone": "ashlar", "limestone": "ashlar", "marble": "ashlar", "granite": "ashlar", "wood": "siding", "timber_framing": "stucco",
             "plaster": "stucco", "concrete": "panel", "cement_block": "panel", "glass": "curtain", "metal": "ribbed", "roof_tiles": "tile", "slate": "slate"}
_SHAPE = {"gabled": "gable", "hipped": "hip", "half_hipped": "halfhip", "gambrel": "gambrel", "mansard": "mansard", "skillion": "shed", "flat": "flat", "pyramidal": "hip",
          "saltbox": "gable", "round": "gambrel", "dome": "hip", "onion": "hip"}


def rgb(text: str):
    if re.fullmatch(r"#[0-9a-fA-F]{6}", text or ""):
        return tuple(int(text[i:i + 2], 16) for i in (1, 3, 5))
    return _CSS.get(text)


def _nearest(table, color, pattern=None):
    keys = [k for k, v in table.items() if pattern is None or v[0] == pattern]
    return min(keys, key=lambda k: sum((a - b) ** 2 for a, b in zip(table[k][1], color)))


# what a neighbourhood of a time has in common, on top of the region (see `streets.era`)
ERAS = {
    "us": {
        "old": dict(porch="veranda porch porch hood", garage="no", pitch="0.7 0.85 0.95", dormers="yes no no", bayw="yes no no", size="0.9x1.6 1.0x1.6", chimney="yes"),
        "postwar": dict(porch="stoop stoop hood", garage="no", pitch="0.42 0.5 0.55", dormers="no", bayw="no no no yes", size="1.2x1.3 1.0x1.3", roof="gable gable hip", shutters="none dark white green"),
        "ranch": dict(porch="stoop hood porch", garage="yes yes no", pitch="0.3 0.35 0.42", over="0.6 0.7", dormers="no", bayw="yes no no", size="1.8x1.3 1.5x1.3", roof="hip hip gable", bay="3.8 4.2"),
        "estate": dict(porch="porch stoop hood", garage="yes", pitch="0.6 0.7", dormers="no no yes", bayw="no yes", size="1.1x1.6 1.3x1.6", roof="hip gable gable", bay="3.4", shutters="none none dark"),
    },
    "europe": {
        "postwar": dict(size="1.4x1.3 1.2x1.3", bay="3.4 3.8", dormers="no no yes", shutters="none none green", corner="none", base="same"),
        "ranch": dict(size="1.8x1.3 1.5x1.4", bay="3.8 4.2", dormers="no", shutters="none", corner="none", base="same", pitch="0.45 0.6 0.75", garage="yes no", over="0.4 0.5"),
        "estate": dict(size="1.2x2.0 1.6x1.4", bay="3.6 4.0", dormers="no no yes", shutters="none", corner="none", base="same", pitch="0.65 0.75", garage="yes", frame="dark dark white", wall="stucco_white stucco_white stucco_cream stucco_grey"),
    },
}
COLOURS = {"wall", "base", "gable", "trim", "skin", "shutters", "deck", "frame"}


def _draw(options: list[str], own: np.random.Generator, street: np.random.Generator):
    """One of the options. Two of three houses take one of the three that are common in their street."""
    common = [options[street.integers(len(options))] for _ in range(3)]
    return common[own.integers(3)] if own.random() < 0.67 else options[own.integers(len(options))]


def seed(b: Building) -> np.random.Generator:
    if b.parent or b.family:                                  # all parts of a building look alike
        return np.random.default_rng(zlib.crc32((b.parent or b.family).encode()))
    p = b.poly.representative_point()
    return np.random.default_rng(zlib.crc32(f"{p.x:.0f},{p.y:.0f},{b.poly.area:.0f}".encode()))


def style(w: World, b: Building, rng: np.random.Generator, terraced=False) -> Look:
    """Draw the look of a building: region and kind first, then what the map data says about it."""
    lat, lon = w.lat0, w.lon0
    where = region(lat, lon, w)
    rules = rules_of(where)
    table = {**GENERIC[b.kind], **rules.get(b.kind, {})}
    low = b.floors <= 4 and b.poly.area < 420 or where == "alps" and b.floors <= 6 and b.poly.area < 1300
    if where in ("europe", "france", "uk", "med", "nordic", "alps", "balkan") and low and b.kind in ("apartments", "commercial", "civic"):
        homes = rules["house"]                       # old towns: the same steep roofs over every use
        table |= {k: homes[k] for k in ("roof", "skin", "pitch", "over", "dormers", "chimney", "shutters", "wall", "size", "bay") if k in homes}
        table["cornice"] = "none"
    if where in ("us", "us_midwest") and b.kind == "house" and terraced and b.floors >= 3:       # brownstones and row houses
        table |= dict(wall="brick_red brick_dark stone_brown stone_brown brick_brown stone_lime", roof="flat", cornice="bracket", corner="none", casing="lintel surround",
                      porch="stoop", garage="no", gable="", bayw="no no yes", foot="stone_brown", shutters="none")
    if not b.parent and (b.min_height > 2.2 or b.floors > 9 or b.height > 34) and b.kind in ("civic", "commercial", "office", "apartments", "industrial"):
        homes = b.kind == "apartments"                        # stands on pillars, or too tall for a traditional roof
        table |= {k: v for k, v in MODERN.items() if not (homes and k in ("wall", "balcony", "sash"))} if not where.startswith("us") or b.min_height > 2.2 else {}
    if b.era and b.kind == "house" and not terraced:
        part = "us" if where.startswith("us") else "europe" if where in ("europe", "france", "balkan") else ""
        extra = ERAS.get(part, {}).get(b.era, {})
        table |= {k: v for k, v in extra.items() if not (where in ("us_sw", "us_mountain") and k in ("roof", "pitch", "wall"))}
    look = Look()
    design = np.random.default_rng(zlib.crc32(b.model.encode())) if b.model else rng
    p = b.poly.centroid
    cell = f"{p.x // 130:.0f},{p.y // 130:.0f}"
    for f in dataclasses.fields(Look):
        options = str(table[f.name]).split() if f.name in table else []
        if options:
            street = np.random.default_rng(zlib.crc32((cell + f.name).encode()))
            v = _draw(options, rng, street) if f.name in COLOURS or not b.model else options[design.integers(len(options))]
            setattr(look, f.name, float(v) if isinstance(f.default, float) else "" if v == "same" else v)
    if b.roof_shape:
        look.roof = _SHAPE.get(b.roof_shape, look.roof)
    if b.floors > 4 and WALLS[look.wall][0] in ("siding", "shake", "batten"):
        look.wall, look.casing = str(rng.choice(BRICKS.split())), "lintel"
    if b.height > 45 and b.kind in ("commercial", "apartments") and rng.random() < (0.55 if b.kind == "commercial" else 0.25):
        look.wall, look.trim, look.balcony = str(rng.choice([k for k, v in WALLS.items() if v[0] == "curtain"])), "steel", "no"
    pattern, color = _MATERIAL.get(b.facade_material), rgb(b.facade_color)
    if pattern in {v[0] for v in WALLS.values()}:
        look.wall = _nearest(WALLS, color, pattern) if color else rng.choice([k for k, v in WALLS.items() if v[0] == pattern])
    elif color:
        look.wall = _nearest(WALLS, color, WALLS[look.wall][0] if WALLS[look.wall][0] != "curtain" else "stucco")
    elif b.wall_seen and WALLS[look.wall][0] != "curtain":
        look.wall = panorama.nearest(b.wall_seen, sorted(set(str(table["wall"]).split())) if "wall" in table else [look.wall])
        look.base = look.base if look.base == look.wall else ""
    if rgb(b.roof_color):
        if b.seen_from_above:                                 # a photo sees asphalt shingles as well as tiles
            kind = ROOFS[look.skin][0]
            look.skin = aerial.nearest(rgb(b.roof_color), kind)
            bright = sum(rgb(b.roof_color)) / 3
            look.deck = "flat_light" if bright > 150 else "flat_gravel" if bright > 112 else "flat_grey"
        else:
            look.skin = _nearest(ROOFS, rgb(b.roof_color), ROOFS[look.skin][0])
    if WALLS[look.wall][0] == "curtain":
        look.corner = look.cornice = "none"
    if b.kind == "religious" and not b.parent and not b.roof_shape and faith(b, where) in ("mosque", "temple"):
        look.roof = "flat"
    if look.frame == look.trim == "white" and look.wall.endswith("_white") and rng.random() < 0.6:
        look.trim, look.frame = ("dark", "dark") if rng.random() < 0.5 else ("grey", "white")
    look.wall = str(look.wall)
    return look


