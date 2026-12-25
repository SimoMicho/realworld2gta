# RealWorld2GTA

Pick a real place, get an explorable GTA V map: real streets, terrain and building footprints, turned into clean game
models with road markings, trees, street furniture, parked cars, traffic paths and walkable ground.

![San Francisco in GTA V](docs/images/san-francisco-skyline.jpg)
![Street level](docs/images/san-francisco-street.jpg)

**For GTA V Legacy, Story Mode only.** Never go online with mods installed. Non-commercial project, not affiliated with
Rockstar Games.

## Use it (Windows 10 or 11)

1. Unpack the ZIP and start `RealWorld2GTA.exe`. Nothing else has to be installed to generate and view maps.
2. Search for a place or click the map, choose the area and quality, and press **Generate map**. **Enterable buildings**
   opens shops, cafes, barbers, police stations and more; switch it off for a lighter map. A 1.8 km area takes about
   three minutes, 3.6 km more than ten. Larger ones (experimental) take the place of Los Santos until you remove them. The 3D preview opens when it is done.
3. Press **Install in GTA V**. The game folder needs [ScriptHookV](http://www.dev-c.com/gtav/scripthookv/) and, from
   OpenIV > Tools > ASI Manager, the ASI Loader and OpenIV.ASI. The app tells you what is missing.
4. Start Story Mode and press **F9** to visit the map. F9 again takes you back.

The original game files are never changed. The app writes `mods\update\update.rpf` (a copy),
`mods\update\x64\dlcpacks\rw2gta\dlc.rpf`, `rw2gta.asi` and `rw2gta.txt`,
and for maps above 3.6 km `mods\common.rpf` (a copy). **Remove from GTA V** takes the map out again.
Generated maps are stored in `%LocalAppData%\RealWorld2GTA`.

## Develop

    pip install -r requirements.txt
    python -m rw2gta.app                                              # the app
    python devtools/generate.py 46.1885 -123.8313 1500 out            # only the pipeline
    python tests/test_ground.py                                       # also test_roads, test_buildings, test_life, test_look, test_nature, test_blocks, test_app
    python tools/build_windows.py dist                                # portable Windows app, built on Linux

| Part | Files in `rw2gta/` |
|---|---|
| Map data | `overture.py`, `osm.py`, `world.py` |
| Ground, streets, water, bridges | `terrain.py`, `ground.py`, `lanes.py`, `junctions.py`, `roads.py`, `signs.py`, `bridges.py`, `textures.py` |
| Climate, plants, yards | `raster.py` (satellite rasters), `climate.py`, `nature.py`, `drylands.py` (deserts, steppes, scrub), `satellite.py` (ground colours), `gardens.py`, `parcels.py` (property lines), `grass.py` |
| Buildings | `styles.py`, `plans.py`, `elevations.py`, `roofs.py`, `facades.py`, `buildings.py`, `supports.py` |
| Real building data | `places.py` (businesses), `special.py` (gas stations, tanks and more), `lidar.py`, `measured.py`, `openbuildings.py`, `aerial.py`, `panorama.py`, `streets.py` |
| Rooms one can enter | `rooms.py`, `people.py` |
| Living world | `props.py`, `traffic.py`, `turns.py`, `navmesh.py`, `life.py` |
| Big map with directions | `chart.py`, `routes.py`, `plugin/route.h` |
| Hiding Los Santos below the largest maps | `santos.py`, `game.py` (the sea) |
| Large maps in blocks | `blocks.py` (one block, several processes), `skyline.py` (simple models for the distance), `pipeline.py` |
| Game files | `export.py`, `rsc.py`, `rpfedit.py`, `game.py` |
| App | `app/`, `preview.py`; in-game F9 plugin and launcher in `plugin/` |

How the formats work and what was verified inside the game is written down in [research.md](research.md).

## Data and licences

Map data © OpenStreetMap contributors and Overture Maps Foundation (ODbL). Lane data: OpenStreetMap planet
file on the AWS Open Data registry, which is also the source of the single road signs. Building heights without a mapped one: GlobalBuildingAtlas
(Zhu et al. 2025) and, in Africa, South and South-East Asia and Latin America, Google's Open Buildings 2.5D Temporal Dataset (Sirko et al. 2023, CC BY 4.0;
contains modified Copernicus Sentinel data). Roofs in the USA: laser scans of the USGS 3D Elevation Program (public domain).
Roof colours are measured in open aerial photos: USDA NAIP / USGS, IGN BD ORTHO, opendata.beeldmateriaal.nl, PNOA (scne.es), swisstopo, CUZK, Digitaal
Vlaanderen, basemap.at, GSI Japan, Geoportal Berlin, Bayerische Vermessungsverwaltung, LGL Baden-Wuerttemberg, LGLN Niedersachsen. Wall colours are measured in
street photos of the Panoramax contributors (CC BY-SA 4.0 and Licence Ouverte 2.0). No photo becomes part of a map. Elevation: Terrain Tiles (Mapzen/Tilezen)
and, where those are coarse, Copernicus DEM GLO-30 (© DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by
the European Union and ESA; all rights reserved). Tree heights: Meta and World Resources Institute (CC BY 4.0). Land cover: © ESA WorldCover project 2021,
contains modified Copernicus Sentinel data (2021) processed by the ESA WorldCover consortium (CC BY 4.0). Ground colours of dry places: contains
modified Copernicus Sentinel data (2023, 2024). Climate zones: Rubel et al. 2017.
Place search: Nominatim. If you share a map, keep this attribution. Bundled software is listed in [LICENSES.md](LICENSES.md).
No Rockstar files are included or copied; trees and street furniture are placed by name and come from your own game.
