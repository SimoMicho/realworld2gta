"""Real businesses and institutions (Overture places) and the buildings they are in.

Only what can be seen from the street counts: an electrician registered at home does not turn a house into a shop.
Names are never used, only the kind of place, so that no brand ends up on a sign.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import shapely
from shapely import wkb
from shapely.geometry import Point

from .world import Building, World

# use: words that a category (or one of its parents) has to contain, first match wins
USES = (
    ("fuel", ("gas_station", "fuel_station", "truck_stop")),
    ("police", ("police_station", "sheriff")),
    ("fire", ("fire_station", "fire_department")),
    ("hospital", ("hospital", "emergency_room")),
    ("school", ("elementary_school", "middle_school", "high_school", "public_school", "private_school", "preschool", "college_university", "campus_building")),
    ("library", ("library",)),
    ("post", ("post_office",)),
    ("museum", ("museum",)),
    ("court", ("courthouse", "city_hall", "town_hall", "embassy", "government_office")),
    ("station", ("train_station", "railway_station")),
    ("theatre", ("theatre_venue", "opera", "music_venue", "performing_arts")),
    ("cinema", ("movie_theater", "cinema")),
    ("hotel", ("hotel", "motel", "hostel")),
    ("barber", ("barber",)),
    ("hair", ("hair_salon", "beauty_salon", "nail_salon")),
    ("pizza", ("pizza",)),
    ("burger", ("burger", "fast_food", "hot_dog", "sandwich_shop", "chicken_restaurant", "food_stand")),
    ("bakery", ("bakery", "donut", "patisserie", "pancake", "dessert_shop")),
    ("cafe", ("coffee", "cafe", "tea_room", "bubble_tea", "smoothie")),
    ("ice", ("ice_cream", "frozen_yogurt", "gelato")),
    ("bar", ("bar", "pub", "wine_bar", "cocktail_bar", "beer_garden", "brewery", "dance_club", "lounge", "gastropub")),
    ("restaurant", ("restaurant", "diner", "bistro", "steakhouse", "delicatessen", "tapas_bar")),
    ("supermarket", ("supermarket", "grocery_store")),
    ("convenience", ("convenience_store", "newsstand", "tobacco_shop", "vape")),
    ("liquor", ("liquor_store", "wine_store")),
    ("butcher", ("butcher", "meat_market", "seafood_market")),
    ("pharmacy", ("pharmacy", "drugstore")),
    ("bank", ("bank", "credit_union", "bank_or_credit_union")),
    ("clothes", ("clothing_store", "shoe_store", "fashion", "womens_clothing", "mens_clothing", "boutique", "sporting_goods", "thrift_store", "second_hand_store")),
    ("jewelry", ("jewelry_store", "watch_store")),
    ("books", ("bookstore", "comic_books_store", "stationery")),
    ("flowers", ("florist", "flowers_and_gifts")),
    ("gifts", ("gift_shop", "souvenir_store", "toy_store", "antique_store", "arts_crafts")),
    ("hardware", ("hardware_store", "building_supply_store", "flooring_store", "paint_store", "furniture_store", "home_goods_store", "appliance_store", "home_improvement_store")),
    ("electronics", ("electronics_store", "mobile_phone_store", "computer_store")),
    ("optician", ("eyewear_store", "optometr", "optician", "vision_or_eye_care")),
    ("laundry", ("laundr", "dry_cleaning")),
    ("tattoo", ("tattoo",)),
    ("gym", ("gym", "fitness", "martial_arts", "yoga_studio", "pilates", "sports_school")),
    ("pets", ("pet_store", "pet_groomer", "veterinarian", "pet_boarding")),
    ("garage", ("automotive_repair", "tire", "auto_body", "car_wash", "oil_change", "motorcycle_repair")),
    ("dealer", ("car_dealer", "auto_dealer", "motorcycle_dealer")),
    ("doctor", ("dental_clinic", "doctors_office", "general_dentistry", "medical_center", "health_center", "family_practice", "outpatient")),
    ("gallery", ("art_gallery",)),
    ("store", ("department_store", "discount_store", "variety_store", "warehouse_club_store", "party_supply_store", "office_supply_store")),
    ("beauty", ("cosmetics", "beauty_supply_store", "hair_supply_store", "skin_care", "massage", "day_spa")),
    ("dance", ("dance_studio", "dance_school")),
    ("insurance", ("insurance_agency",)),
)
EXACT = {"bar", "pub", "gym", "bank", "cafe", "hotel", "library", "museum", "pharmacy", "diner", "hospital", "motel", "hostel", "lounge", "fitness"}
CIVIC = {"police", "fire", "hospital", "school", "library", "post", "museum", "court", "theatre", "station"}
WHOLE = CIVIC | {"fuel", "hotel", "supermarket", "cinema"}     # fill a building instead of one shop front in it
QUIET = {"doctor", "gym", "school", "court", "beauty", "insurance"}                 # upstairs as often as not: they need better evidence


@dataclasses.dataclass
class Place:
    x: float
    y: float
    use: str
    country: str = ""


def use_of(row: dict) -> str:
    tax = row.get("taxonomy") or {}
    words = [w for w in (tax.get("primary"), row.get("basic_category")) if w]
    for word in words:
        for use, keys in USES:
            if any(word == k if k in EXACT else k in word for k in keys):
                return use
    return ""


def load(w: World, rows: list[dict]) -> None:
    """Fill `w.places` and tell the buildings what is in them."""
    w.places, w.country = [], ""
    seen, countries = {}, {}
    for r in rows:
        sure = r.get("confidence") or 0
        code = next((a.get("country") for a in r.get("addresses") or [] if a and a.get("country")), "")
        countries[code] = countries.get(code, 0) + 1
        use = use_of(r)
        if not use or sure < (0.75 if use in QUIET else 0.6) or "closed" in (r.get("operating_status") or ""):
            continue
        g = w.project(wkb.loads(bytes(r["geometry"])))
        key = use, round(g.x / 12), round(g.y / 12)
        if key not in seen and w.extent.contains(g):
            seen[key] = True
            w.places.append(Place(g.x, g.y, use, code))
    countries.pop("", None)
    w.country = max(countries, key=countries.get, default="")
    settle(w)


def settle(w: World) -> None:
    """Assign every place to the building it is in, or the closest fitting one."""
    if not w.buildings or not w.places:
        return
    solid = [b for b in w.buildings if b.cls not in ("roof", "carport", "garage", "garages", "shed") and b.min_height < 2.2]
    if not solid:
        return
    polys = np.array([b.poly for b in solid], object)
    tree = shapely.STRtree(polys)
    for p in w.places:
        at = Point(p.x, p.y)
        near = tree.query(at, predicate="dwithin", distance=45.0 if p.use == "fuel" else 14.0)
        if not len(near):
            continue

        def fit(i):
            b = solid[i]
            wrong = 0.0
            if p.use == "fuel":
                wrong = 0 if b.kind == "commercial" and b.poly.area < 700 else 25
            elif b.kind in ("house", "shed"):
                wrong = 9 if b.known else 4
            elif p.use in CIVIC and b.kind not in ("civic",):
                wrong = 3
            return b.poly.distance(at) + wrong
        best = min(near, key=fit)
        b = solid[best]
        if p.use == "fuel" and (b.kind not in ("commercial", "industrial") or b.poly.area > 900):
            continue
        if b.kind in ("house", "shed") and (b.known or p.use in QUIET or b.poly.area < 60 or b.poly.distance(at) > 2):
            continue                                         # a business at a home address
        b.shops.append((p.x, p.y, p.use))
        if p.use in WHOLE and (not b.use or b.use not in CIVIC):
            b.use = p.use
        if b.known:
            continue
        if p.use in CIVIC:
            b.kind = "civic"
        elif p.use == "hotel" and b.floors > 2:
            b.kind = "apartments"
        elif b.kind in ("house", "shed") or b.kind == "industrial" and b.poly.area < 4000:
            b.kind = "commercial"
        elif b.kind == "industrial" and (p.use in ("supermarket", "cinema", "store") or len(b.shops) > 3):
            b.kind = "commercial"                            # only its size had made it a warehouse
    for b in w.buildings:
        if not b.use and b.cls in BY_CLASS:
            b.use = BY_CLASS[b.cls]
        if not b.use and len(b.shops) == 1 and b.poly.area < 500 and b.kind == "commercial":
            b.use = b.shops[0][2]


BY_CLASS = {"fire_station": "fire", "hospital": "hospital", "school": "school", "kindergarten": "school", "university": "school", "college": "school", "library": "library",
            "post_office": "post", "supermarket": "supermarket", "hotel": "hotel", "train_station": "station", "museum": "museum", "government": "court"}

# ---------------------------------------------------------------- lettering

LANGUAGE = {"FR": "fr", "BE": "fr", "LU": "fr", "MC": "fr", "SN": "fr", "CI": "fr", "DE": "de", "AT": "de", "CH": "de", "LI": "de", "ES": "es", "MX": "es", "AR": "es", "CL": "es", "CO": "es",
            "PE": "es", "VE": "es", "EC": "es", "BO": "es", "UY": "es", "PY": "es", "CR": "es", "PA": "es", "GT": "es", "CU": "es", "DO": "es", "IT": "it", "SM": "it", "PT": "pt", "BR": "pt",
            "AO": "pt", "MZ": "pt", "NL": "nl", "SR": "nl", "PL": "pl", "SE": "sv", "NO": "sv", "DK": "sv"}
_EN = dict(fuel="GAS & GO", police="POLICE", fire="FIRE STATION", hospital="HOSPITAL", school="SCHOOL", library="LIBRARY", post="POST OFFICE", museum="MUSEUM", court="CITY HALL",
           station="STATION", theatre="THEATRE", cinema="CINEMA", hotel="HOTEL", barber="BARBER SHOP", hair="HAIR & NAILS", pizza="PIZZA", burger="BURGERS", bakery="BAKERY", cafe="COFFEE", ice="ICE CREAM",
           bar="BAR", restaurant="RESTAURANT", supermarket="SUPERMARKET", convenience="MINI MART", liquor="LIQUOR", butcher="BUTCHER", pharmacy="PHARMACY", bank="BANK", clothes="CLOTHING",
           jewelry="JEWELRY", books="BOOKS", flowers="FLOWERS", gifts="GIFTS", hardware="HOME & HARDWARE", electronics="ELECTRONICS", optician="EYEWEAR", laundry="LAUNDRY", tattoo="TATTOO", gym="GYM",
           pets="PET SHOP", garage="AUTO REPAIR", dealer="AUTO SALES", doctor="DENTAL & MEDICAL", gallery="ART GALLERY", store="VARIETY STORE", beauty="BEAUTY & SPA", dance="DANCE STUDIO", insurance="INSURANCE")
WORDS = {
    "en": _EN,
    "fr": dict(fuel="STATION-SERVICE", police="POLICE", fire="POMPIERS", hospital="HÔPITAL", school="ÉCOLE", library="BIBLIOTHÈQUE", post="POSTE", museum="MUSÉE", court="MAIRIE", station="GARE", theatre="THÉÂTRE",
               cinema="CINÉMA", hotel="HÔTEL", barber="BARBIER", hair="COIFFEUR", pizza="PIZZERIA", burger="BURGERS", bakery="BOULANGERIE", cafe="CAFÉ", ice="GLACIER", bar="BAR", restaurant="RESTAURANT",
               supermarket="SUPERMARCHÉ", convenience="ÉPICERIE", liquor="CAVE À VINS", butcher="BOUCHERIE", pharmacy="PHARMACIE", bank="BANQUE", clothes="VÊTEMENTS", jewelry="BIJOUTERIE", books="LIBRAIRIE",
               flowers="FLEURISTE", gifts="CADEAUX", hardware="MAISON & BRICOLAGE", electronics="ÉLECTRONIQUE", optician="OPTICIEN", laundry="PRESSING", tattoo="TATOUAGE", gym="SALLE DE SPORT",
               pets="ANIMALERIE", garage="GARAGE", dealer="AUTOMOBILES", doctor="CABINET MÉDICAL", gallery="GALERIE D'ART", store="GRAND MAGASIN", beauty="INSTITUT DE BEAUTÉ", dance="ÉCOLE DE DANSE", insurance="ASSURANCES"),
    "de": dict(fuel="TANKSTELLE", police="POLIZEI", fire="FEUERWEHR", hospital="KRANKENHAUS", school="SCHULE", library="BIBLIOTHEK", post="POST", museum="MUSEUM", court="RATHAUS", station="BAHNHOF", theatre="THEATER",
               cinema="KINO", barber="HERRENFRISEUR", hair="FRISEUR", bakery="BÄCKEREI", cafe="CAFÉ", ice="EISCAFÉ", supermarket="SUPERMARKT", convenience="KIOSK", liquor="GETRÄNKE", butcher="METZGEREI",
               pharmacy="APOTHEKE", clothes="MODE", jewelry="JUWELIER", books="BÜCHER", flowers="BLUMEN", gifts="GESCHENKE", hardware="HAUS & GARTEN", electronics="ELEKTRONIK", optician="OPTIKER",
               laundry="REINIGUNG", gym="FITNESS", pets="TIERBEDARF", garage="KFZ-WERKSTATT", dealer="AUTOHAUS", doctor="ARZTPRAXIS", gallery="GALERIE", store="KAUFHAUS", beauty="KOSMETIK", dance="TANZSCHULE", insurance="VERSICHERUNG"),
    "es": dict(fuel="GASOLINERA", police="POLICÍA", fire="BOMBEROS", school="ESCUELA", library="BIBLIOTECA", post="CORREOS", museum="MUSEO", court="AYUNTAMIENTO", station="ESTACIÓN", theatre="TEATRO", cinema="CINE",
               barber="BARBERÍA", hair="PELUQUERÍA", pizza="PIZZERÍA", burger="HAMBURGUESAS", bakery="PANADERÍA", cafe="CAFETERÍA", ice="HELADERÍA", restaurant="RESTAURANTE", supermarket="SUPERMERCADO",
               convenience="TIENDA", liquor="LICORES", butcher="CARNICERÍA", pharmacy="FARMACIA", bank="BANCO", clothes="ROPA", jewelry="JOYERÍA", books="LIBRERÍA", flowers="FLORISTERÍA", gifts="REGALOS",
               hardware="FERRETERÍA", electronics="ELECTRÓNICA", optician="ÓPTICA", laundry="LAVANDERÍA", tattoo="TATUAJES", gym="GIMNASIO", pets="MASCOTAS", garage="TALLER MECÁNICO", dealer="AUTOMÓVILES",
               doctor="CLÍNICA", gallery="GALERÍA", store="GRANDES ALMACENES", beauty="BELLEZA Y SPA", dance="ESCUELA DE DANZA", insurance="SEGUROS"),
    "it": dict(fuel="BENZINA", police="POLIZIA", fire="VIGILI DEL FUOCO", hospital="OSPEDALE", school="SCUOLA", library="BIBLIOTECA", post="POSTE", museum="MUSEO", court="MUNICIPIO", station="STAZIONE", theatre="TEATRO",
               barber="BARBIERE", hair="PARRUCCHIERE", pizza="PIZZERIA", bakery="PANIFICIO", cafe="CAFFÈ", ice="GELATERIA", restaurant="RISTORANTE", supermarket="SUPERMERCATO", convenience="ALIMENTARI",
               liquor="ENOTECA", butcher="MACELLERIA", pharmacy="FARMACIA", bank="BANCA", clothes="ABBIGLIAMENTO", jewelry="GIOIELLERIA", books="LIBRERIA", flowers="FIORI", gifts="REGALI", hardware="FERRAMENTA",
               electronics="ELETTRONICA", optician="OTTICA", laundry="LAVANDERIA", tattoo="TATUAGGI", gym="PALESTRA", pets="ANIMALI", garage="AUTOFFICINA", dealer="AUTOSALONE", doctor="STUDIO MEDICO",
               gallery="GALLERIA", store="GRANDI MAGAZZINI", beauty="CENTRO ESTETICO", dance="SCUOLA DI DANZA", insurance="ASSICURAZIONI"),
    "pt": dict(fuel="POSTO", police="POLÍCIA", fire="BOMBEIROS", school="ESCOLA", library="BIBLIOTECA", post="CORREIOS", museum="MUSEU", court="PREFEITURA", station="ESTAÇÃO", theatre="TEATRO", barber="BARBEARIA",
               hair="CABELEIREIRO", pizza="PIZZARIA", burger="LANCHES", bakery="PADARIA", cafe="CAFÉ", ice="SORVETERIA", restaurant="RESTAURANTE", supermarket="SUPERMERCADO", convenience="MERCEARIA",
               liquor="BEBIDAS", butcher="AÇOUGUE", pharmacy="FARMÁCIA", bank="BANCO", clothes="ROUPAS", jewelry="JOALHERIA", books="LIVRARIA", flowers="FLORICULTURA", gifts="PRESENTES", hardware="FERRAGENS",
               electronics="ELETRÔNICOS", optician="ÓTICA", laundry="LAVANDERIA", tattoo="TATUAGEM", gym="ACADEMIA", garage="OFICINA", dealer="AUTOMÓVEIS", doctor="CLÍNICA", gallery="GALERIA", store="LOJA DE VARIEDADES", beauty="ESTÉTICA", dance="ESCOLA DE DANÇA", insurance="SEGUROS"),
    "nl": dict(fuel="TANKSTATION", police="POLITIE", fire="BRANDWEER", hospital="ZIEKENHUIS", library="BIBLIOTHEEK", court="STADHUIS", theatre="THEATER", cinema="BIOSCOOP", barber="BARBIER", hair="KAPPER",
               bakery="BAKKERIJ", cafe="KOFFIE", ice="IJSSALON", supermarket="SUPERMARKT", convenience="AVONDWINKEL", liquor="SLIJTERIJ", butcher="SLAGERIJ", pharmacy="APOTHEEK", clothes="KLEDING",
               jewelry="JUWELIER", books="BOEKEN", flowers="BLOEMEN", gifts="CADEAUS", hardware="BOUWMARKT", optician="OPTICIEN", laundry="STOMERIJ", gym="SPORTSCHOOL", doctor="HUISARTS", gallery="GALERIE", store="WARENHUIS", beauty="SCHOONHEIDSSALON", dance="DANSSCHOOL", insurance="VERZEKERINGEN"),
    "pl": dict(fuel="STACJA PALIW", police="POLICJA", fire="STRAŻ POŻARNA", hospital="SZPITAL", school="SZKOŁA", library="BIBLIOTEKA", post="POCZTA", museum="MUZEUM", court="URZĄD", station="DWORZEC", theatre="TEATR",
               cinema="KINO", barber="BARBER", hair="FRYZJER", bakery="PIEKARNIA", cafe="KAWIARNIA", ice="LODY", restaurant="RESTAURACJA", convenience="SKLEP", liquor="ALKOHOLE", butcher="MIĘSO", pharmacy="APTEKA",
               clothes="ODZIEŻ", jewelry="JUBILER", books="KSIĄŻKI", flowers="KWIATY", gifts="PREZENTY", optician="OPTYK", laundry="PRALNIA", gym="SIŁOWNIA", garage="WARSZTAT", doctor="PRZYCHODNIA", gallery="GALERIA", store="DOM TOWAROWY", beauty="SALON KOSMETYCZNY", dance="SZKOŁA TAŃCA", insurance="UBEZPIECZENIA"),
    "sv": dict(fuel="BENSIN", police="POLIS", hospital="SJUKHUS", school="SKOLA", library="BIBLIOTEK", station="STATION", theatre="TEATER", cinema="BIO", hotel="HOTELL", barber="BARBERARE", hair="FRISÖR", bakery="BAGERI",
               cafe="KAFÉ", ice="GLASS", restaurant="RESTAURANG", convenience="LIVS", pharmacy="APOTEK", clothes="KLÄDER", books="BÖCKER", flowers="BLOMMOR", optician="OPTIKER", laundry="KEMTVÄTT", gallery="GALLERI", store="VARUHUS", beauty="SKÖNHETSSALONG", dance="DANSSTUDIO", insurance="FÖRSÄKRING"),
}
SIGN_USES = tuple(_EN)                                       # order of the lettered signs in the sign atlases
ROWS = 8


def sign(w: World, use: str) -> tuple[str, int]:
    """(texture, row) of the lettered sign of a use, in the language of the place."""
    k = SIGN_USES.index(use)
    return f"b_sign_{LANGUAGE.get(getattr(w, 'country', ''), 'en')}{k // ROWS}", k % ROWS


def lettering(language: str, page: int, row: int) -> str:
    k = page * ROWS + row
    return "" if k >= len(SIGN_USES) else WORDS[language].get(SIGN_USES[k], _EN[SIGN_USES[k]])
