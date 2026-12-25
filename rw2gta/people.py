"""People inside the rooms one can walk into: who works there, who visits, and what they do.

`rooms` says where somebody can stand or sit (`Spots`), `fill` decides who does. The plugin creates them near the player from the lines of
`lines` (plugin/people.h). Models and actions are names of the game; one that does not exist there does no harm.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from .styles import region

SIT, UPRIGHT, BENCH, BAR = "PROP_HUMAN_SEAT_CHAIR", "PROP_HUMAN_SEAT_CHAIR_UPRIGHT", "PROP_HUMAN_SEAT_BENCH", "PROP_HUMAN_SEAT_BAR"
WAIT, PHONE, LOOK = "WORLD_HUMAN_STAND_IMPATIENT", "WORLD_HUMAN_STAND_MOBILE", "WORLD_HUMAN_WINDOW_SHOP_BROWSE"
CUT = "misshair_shop@barbers/keeper_idle_a"                  # name from memory: the plugin falls back to WAIT if the game has no such dictionary
MOST = 9                                                     # people in one room
APART = 0.6                                                  # metres between two who stand

# use: (who works there, what they do, who visits, what they do when they stand)
CLERK = "mp_m_shopkeep_01 s_f_y_shop_low s_f_y_shop_mid s_f_y_sweatshop_01"
DOCTOR = "s_m_m_doctor_01 s_f_y_scrubs_01"
BARKEEP = "s_m_y_barman_01 s_f_y_bartender_01"
WAITER = "s_m_y_waiter_01 s_f_y_shop_mid s_m_y_barman_01 s_f_y_bartender_01"
COOK = "s_m_y_chef_01 s_m_m_linecook s_f_y_shop_low"
OFFICE = "a_m_y_business_01 a_f_y_business_01 a_f_y_business_02 a_m_m_business_01 a_f_m_business_02 a_m_y_business_02"
SMART = "s_f_y_shop_mid s_f_m_shop_high a_m_y_business_01"
HAIR = "s_m_m_hairdress_01 s_f_m_fembarber"
STAFF = {
    "police": "s_m_y_cop_01 s_f_y_cop_01", "fire": "s_m_y_fireman_01", "court": OFFICE, "post": "s_m_m_postal_01 s_m_m_postal_02", "bank": OFFICE, "hotel": OFFICE,
    "hospital": DOCTOR + " s_m_m_paramedic_01", "doctor": DOCTOR, "pharmacy": DOCTOR, "optician": SMART, "barber": HAIR, "hair": HAIR, "tattoo": "u_m_y_tattoo_01",
    "cafe": WAITER, "ice": WAITER, "bakery": COOK, "restaurant": WAITER, "pizza": COOK, "burger": COOK, "butcher": COOK, "bar": BARKEEP,
    "library": "a_f_m_business_02 a_m_y_hipster_01 a_f_y_hipster_02", "books": "a_f_m_business_02 a_m_y_hipster_01 a_f_y_hipster_02",
    "clothes": SMART, "jewelry": SMART, "gym": "a_m_y_musclbeac_01 a_f_y_fitness_01", "museum": "s_m_m_security_01", "gallery": SMART, "laundry": "",
}
HERE = frozenset(("bakery", "books", "butcher", "burger", "cafe", "clothes", "convenience", "supermarket", "electronics", "flowers", "gifts", "hardware", "ice", "library",
                  "liquor", "pets", "pizza"))                # where the staff has no uniform and looks like everybody in town
DUTY = {"police": "WORLD_HUMAN_COP_IDLES", "museum": "WORLD_HUMAN_GUARD_STAND", "hospital": "WORLD_HUMAN_CLIPBOARD", "doctor": "WORLD_HUMAN_CLIPBOARD", "barber": CUT, "hair": CUT,
        "bar": "WORLD_HUMAN_STAND_IMPATIENT", "library": "WORLD_HUMAN_CLIPBOARD"}
FULL = {"cafe": 0.55, "restaurant": 0.6, "bar": 0.5, "pizza": 0.5, "burger": 0.5, "barber": 0.6, "hair": 0.6, "bench": 0.35}          # share of the seats that are taken
STANDING = {"bar": 1, "supermarket": 4, "clothes": 3, "library": 3, "books": 3, "museum": 4, "gallery": 4, "gym": 2, "police": 1, "bank": 2, "post": 2, "barber": 0,
            "hair": 0, "tattoo": 0, "hospital": 1, "doctor": 0, "laundry": 1}

ANYBODY = ("a_m_y_genstreet_01 a_m_y_genstreet_02 a_m_o_genstreet_01 a_f_o_genstreet_01 a_m_y_hipster_01 a_m_y_hipster_02 a_f_y_hipster_01 a_f_y_hipster_02 a_f_y_hipster_04 "
           "a_m_m_bevhills_01 a_f_m_bevhills_01 a_f_y_bevhills_01 a_m_m_business_01 a_f_y_business_01 a_f_y_business_03 a_m_y_business_03 a_m_y_soucent_02 a_f_y_soucent_01 "
           "a_f_m_soucent_01 a_m_m_afriamer_01 a_m_y_latino_01 a_f_y_eastsa_01 a_m_m_eastsa_01 a_m_y_ktown_01 a_f_m_ktown_02 a_m_y_indian_01 a_f_y_indian_01 a_m_m_genfat_01")
AFRICA = "a_m_m_afriamer_01 a_m_y_soucent_01 a_m_y_soucent_02 a_m_y_soucent_03 a_m_m_soucent_01 a_m_m_soucent_03 a_m_o_soucent_02 a_f_y_soucent_01 a_f_y_soucent_02 a_f_m_soucent_01 a_f_m_soucent_02 a_f_o_soucent_01"
FAR_EAST = "a_m_y_ktown_01 a_m_y_ktown_02 a_m_m_ktown_01 a_m_o_ktown_01 a_f_m_ktown_01 a_f_m_ktown_02 a_f_o_ktown_01"
LATIN = "a_m_y_latino_01 a_m_y_stlat_01 a_m_m_stlat_02 a_m_y_eastsa_01 a_m_m_eastsa_01 a_m_m_eastsa_02 a_f_y_eastsa_01 a_f_y_eastsa_02 a_f_y_eastsa_03 a_f_m_eastsa_01 a_f_m_eastsa_02 a_m_m_fatlatin_01"
LOCALS = {"south_asia": "a_m_y_indian_01 a_m_m_indian_01 a_f_y_indian_01 a_f_o_indian_01", "asia": FAR_EAST, "china": FAR_EAST, "latin": LATIN}
SUB_SAHARA = frozenset("AO BF BI BJ BW CD CF CG CI CM ET GA GH GM GN GQ GW KE LR LS MG ML MW MZ NE NG RW SL SN SS SZ TD TG TZ UG ZM ZW".split())
SPORT = "a_m_y_musclbeac_01 a_m_y_musclbeac_02 a_f_y_fitness_01 a_f_y_fitness_02 a_f_y_yoga_01 a_m_y_yoga_01"


@dataclasses.dataclass
class Spot:
    kind: str                                                # staff | chair | bench | stool | cut | cutter | queue | browse | cell | train
    x: float                                                 # axes of `rooms.Inside`
    y: float
    z: float                                                 # floor or seat
    look: tuple[float, float]                                # where they face, same axes


@dataclasses.dataclass
class Person:
    at: tuple[float, float, float]                           # local metres of the map
    heading: float                                           # degrees, anticlockwise from north, as in the game
    staff: bool                                              # greets whoever comes near
    model: str
    action: str


def crowd(w) -> tuple[list[str], float]:
    """Who lives here, and how much of the crowd that is. The rest are visitors from everywhere."""
    where = region(w.lat0, w.lon0, w)
    if getattr(w, "country", "") in SUB_SAHARA:
        return AFRICA.split(), 0.9
    if where == "tropic" and w.lon0 > 90:
        return FAR_EAST.split(), 0.85
    return (LOCALS[where].split(), 0.85) if where in LOCALS else (ANYBODY.split(), 1.0)


def fill(use: str, spots: list[Spot], place, town, seed: int) -> list[Person]:
    """Give the spots of a room to people. `place(x, y, z, look)` turns a spot into a position on the map and a heading."""
    r = np.random.default_rng((seed, 77))
    locals_, share = town
    pick = lambda names: names[int(r.integers(len(names)))]
    anyone = lambda: pick(SPORT.split() if use == "gym" else locals_ if r.random() < share else ANYBODY.split())
    out, standing, sitting = [], STANDING.get(use, 2), 0

    def put(s, model, action, staff=False):
        at, heading = place(s.x, s.y, s.z, s.look)
        out.append(Person(at, heading, staff, model, action))

    team = STAFF.get(use, CLERK).split()
    cutters = [s for s in spots if s.kind == "cutter"]
    for i, s in enumerate(cutters[:3]):                      # a barber behind every customer; with no customer the last chair is free
        if i == 0 or r.random() < 0.6:
            put(s, pick(team), DUTY.get(use, WAIT), True)
            sitting += 1
    chairs = [s for s in spots if s.kind == "cut"][:sitting]
    for s in chairs:
        put(s, anyone(), UPRIGHT)
    if team:
        for s in [s for s in spots if s.kind == "staff"][:2 if use in ("police", "bank", "bar", "supermarket", "hotel") or r.random() < 0.35 else 1]:
            put(s, anyone() if use in HERE and share < 1 else pick(team), DUTY.get(use, WAIT), True)
    for s in (spots[i] for i in r.permutation(len(spots))):
        if len(out) >= MOST:
            break
        if s.kind == "cell":
            put(s, anyone(), BENCH)
        elif s.kind in ("chair", "bench", "stool"):
            if r.random() < FULL.get("bench" if s.kind == "bench" else use, 0.4):
                put(s, anyone(), {"chair": pick((SIT, UPRIGHT)), "bench": pick((BENCH, UPRIGHT)), "stool": BAR}[s.kind])
        elif s.kind in ("queue", "browse", "train") and standing > 0 and (s.kind != "queue" or r.random() < 0.6):
            if s.kind == "train":
                put(s, anyone(), pick(("WORLD_HUMAN_MUSCLE_FREE_WEIGHTS", "WORLD_HUMAN_YOGA")))
            else:
                put(s, anyone(), pick((WAIT, WAIT, PHONE)) if s.kind == "queue" else pick((LOOK, LOOK, PHONE, WAIT)))
            standing -= 1
    return out


def heading(dx: float, dy: float) -> float:
    return math.degrees(math.atan2(-dx, dy)) % 360


def lines(w, origin) -> list[str]:
    """What the plugin reads, see plugin/people.h."""
    return [f"person {p.at[0] + origin[0]:.2f} {p.at[1] + origin[1]:.2f} {p.at[2]:.2f} {p.heading:.0f} {int(p.staff)} {p.model} {p.action}"
            for plan in w.building_plans[1] for r in plan.rooms for p in r.people]
