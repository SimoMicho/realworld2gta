# Start here

RealWorld2GTA is a Windows app: pick any real place, get an explorable GTA V map of it. The owner is VLAD.
README.md says what it does and which file does what, research.md how the game's formats work. This note says where
things stand and what cost time. Keep it current: change it in the same commit as the work.

## Fixed decisions

- GTA V **Legacy, story mode only**. No FiveM, never online with mods.
- The original game files stay untouched. The app only writes the `mods` folder, `rw2gta.asi` and `rw2gta.txt`.
- No Rockstar files, real brands or generated maps in this repository. Models of the game are used by name.
- VLAD does nothing by hand in Blender, CodeWalker or OpenIV. Every improvement goes into the generator, so that it
  holds for all maps, never into one map.
- Say what was tested and what was not. "Generated without errors" is not "works in the game".
- Extra Python packages in the app: `fivefury 0.5.1, szio 1.4.0, duckdb, shapely, lazrs` were agreed. Ask before adding more.

## Get going (Linux, a fresh container)

    python3.13 -m venv /tmp/venv && /tmp/venv/bin/pip install -r requirements.txt
    for t in ground roads buildings life look app nature route; do /tmp/venv/bin/python tests/test_$t.py; done       # no network needed
    /tmp/venv/bin/python devtools/generate.py 42.0623567 -87.9777002 600 /tmp/out /tmp/geo         # about 45 s

Two test places: VLAD's Chicago suburb `42.06235670106840 -87.97770023345947` (houses, parks, a pond, a school) and
Paris `48.85166309762743 2.3501408100128174` (dense blocks, river, quays, cobbles; 1000 m takes about 2.5 minutes).

To look at maps: put them into `<dir>/maps/<name>`, start `RW2GTA_DATA=<dir> RW2GTA_PORT=8124 RW2GTA_NO_WINDOW=1 python -m rw2gta.app`
and take pictures with Playwright. `Viewer.set({x, y, z, turn, tilt, distance})` moves the camera, angles are radians.
`devtools/checks/shots.sh` does that; `devtools/README.md` lists the other tools.
The preview shows neither 3D grass, relief nor shine, and trees are stand-ins.

## Ship a version

1. Raise `__version__` in `rw2gta/__init__.py`, run all tests, commit, push to `main`.
2. `python tools/build_windows.py dist` makes the portable app and its ZIP on Linux. After changes in
   `plugin/rw2gta.cpp`: `sh plugin/build.sh plugin/rw2gta.cpp rw2gta/assets/rw2gta.asi`.
3. On VLAD's PC the project folder is `Pictures\Test Folder\claude\RealWorld2GTA`. Unpack each version into a **new**
   folder `APP <version>`; an older one may be running. Files over 25 MB have to be sent in parts and joined there.
4. Run one generation there with that version's own `python\python.exe` before saying it works on Windows. Create the
   cache folder first. Blender's Python can start it if its connector is available.
5. Tell VLAD in short steps: close GTA and the app, open the new exe, generate the map **again**, install, F9.
   Old maps keep their old problems. F9 goes to the map and back, F10 shows the town map.

## Roads, signs and sidewalks (branch `claude/project-thread-1rxuye`)

How it fits together:

- `osm.py` reads the OpenStreetMap way tags that Overture leaves out (lanes, turn lanes, parking, sidewalks) straight from
  the planet file on Amazon's open data. `assets/index/planet.npz` says which bytes to fetch. It belongs to one planet
  release; `tools/index_planet.py` makes a new one (7 minutes, 4 GB). Without network the lanes are estimated.
- `lanes.py` turns tags into a `Layout` for every road, `roads.py` paints it, `traffic.py` gives it to the cars.
- `junctions.py` decides lights and stop signs: mapped ones where they are mapped, a regional habit only elsewhere.
- `signs.py` makes our own signs (speed, give way, no entry, one way, crossing, street names); they have no collision.
- `devtools/checks/plan.py` draws a plan from above in seconds. Use it on many countries before generating anything.

To check in the game, with places that show it:

| Where | What |
|---|---|
| 42.0752, -88.0055, 450 m | Kirchoff Road and Wilke Road: 2 + 2 lanes with left-turn lanes; cars keep to the lanes and turn; no hang |
| 42.0623567, -87.9777002, 1000 m | stop signs and lights at mapped spots, sidewalks running on across driveways, street names readable |
| 48.8503, 2.3556, 450 m | Pont de la Tournelle: deck and side walls reach the banks, no footbridge diving into the ground |
| 48.85166, 2.35014, 600 m | lights on the near side of the junction, as in Europe; drivers stop for them |
| 34.0301, -118.2290, 600 m | freeway on bridges, ramps, one-way signs |

Assumed, not compared with the game's files: the width code of a path link is the width of the shared turn lane in metres.
Look at it first if cars drive on the wrong side of a turn lane (`devtools/vanilla/path_lanes`).
Signs that people mapped one by one (`traffic_sign` points: speed, no entry, parking and so on) ship with the app in
`assets/index/signs.npz`: half a million worldwide in 2 MB, read by `osm.signs` without network. The public Overpass servers
were tried first and hardly ever answered. `tools/index_signs.py` makes a new file (15 minutes, 65 GB of download) and prints
what it left out; add catalogue numbers to `osm.CODES`. Coverage is uneven: hundreds in central Helsinki, none at Kirchoff Road
or in the Chicago suburb, where all signs come from Overture or from the rules.

## State

Version 0.6.6 (25 December 2026) on `claude/project-thread-pnsap4`: all branches combined, not on `main` yet (VLAD has to agree).

**Seen in the game** (pictures in `/mnt/project-files/shots/0.6`), always at 60 frames per second and without a crash: Kirchoff/Wilke 450 m, Chicago suburb
600 m (summer, winter, night), Paris `48.8500 2.3535` 800 m, the Marais with 106 rooms, Zermatt, the Los Angeles freeway, Old Delhi `28.6560 77.2300` (before
the new heights), Merzouga in the Sahara `31.0990 -4.0117`, Rio `-22.9840 -43.2030`, Ubud on Bali `-8.5069 115.2625`, Hong Kong `22.2830 114.1560` 700 m,
Tucson `32.2900 -111.0300` and Uluru `-25.24 130.98` with their desert plants, Jussieu's courtyard, bars and barbers with people in them (Paris `48.8580 2.3580` 350 m). That covers lanes, turn arrows, stop signs, lights with queues, people, grass, Jussieu on its pillars, rooms by day and night, lit
windows, shops and signs, the F10 map with waypoint, route, directions, a new way after a wrong turn and the arrival.

**Not seen in the game yet:** extra street lamps in narrow streets, date palms of oases, mapped signs in Helsinki, arctic, Shanghai,
Istanbul, deep forests (Hallstatt `47.562 13.649`), mosques and temples, sports fields and pools close up.

**Room to turn (`turns.py`, built after 0.6.6, not seen in the game):** a car turning right on Bali hit a house corner at the kerb and blocked the crossing for good.
Now houses lose the corner (at most 3 m deep, 30 m2, a quarter of the house) or a strip that stands in the curve or in the lane, fences and props stay out of the curves
(`w.turns`), and traffic leaves streets where it cannot fit (`Graph`, 0.8 m around houses). `turns.LEG` is how early a car starts to turn: estimated from that one accident, so raise it if
cars still hit corners. Turns blocked in the calculation before and after: Bali 41 and 9, Old Delhi 41 and 4, Marais 7 and 0, Hong Kong 11 and 7; the Chicago suburb changes nothing.
What is left would cost too much of a house. `ground.plan` was not touched. Look first at game position 6135 -1427 of `-8.5069 115.2625` 600 m, then drive around Old Delhi `28.6560 77.2300`.
Known weak spots: turns that stay too tight, see above.
Boulders stay pale on red ground (Uluru).

**What limits the size of a map** (measured 25 December, suburb of Chicago): the app allows 400 to 3000 m (`app/server.py`, `web/index.html`).
Up to 1000 m were seen in the game. `ground.plan` is the bottleneck: 27 s for 1000 m (791 buildings), more than 80 s for 1500 m (1775), not done
after 20 minutes for 3000 m on VLAD's PC. Every shape is subtracted from one growing outline (`claim`), and it runs on one core. Hong Kong with 600 m already has 1.26 million
triangles and 161 MB, and everything stays loaded and drawn at any distance, near buildings in full and the rest as one simpler model (`export.make_drawable`). The directions hold 60,000 nodes, 90,000 edges and
400,000 points (`plugin/route.h`), people 3000 (`plugin/people.h`). No simpler models for whole blocks exist yet. The sea east of Los Santos has room for about 5 km.

**Light at night (`night.py`):** lit windows, shop windows, signs and offices are pictures 3 cm before the dark ones with the shader
`emissivenight_geomnightonly`, which exists only at night. Rooms use `emissivenight`, and the plugin puts a real lamp into the rooms near the player (`room` lines).
Shop glass has to be `alpha.sps`: a decal swallows the light behind it. `rw2gta/__init__.py` makes shapely try again on a grid when GEOS gives up on
a bad pair of outlines (Merzouga). F9 ends the scripts of the story and the phone; restarting the game brings them back.

**Buildings from data (branch `claude/project-thread-2h7y9q`):**
- `supports.py`: buildings that begin above the ground (`min_height`) get pillars and stair cores. This was the cause of the
  hanging buildings in Paris, look at Jussieu `48.8475 2.3552`.
- `places.py`: real businesses from Overture, signs in the language of the country. `special.py`: gas stations, tanks, silos,
  greenhouses, car parks, stadiums, masts. `measured.py`: heights where the map has none.
- `measured.py` and `openbuildings.py`: heights nobody mapped (since 0.6.5, seen in the game in Rio and Hong Kong). The worldwide atlas reads
  dense towns far too low (Old Delhi 4 m, Tokyo 3.4 m, Paris a third too low). Now Google's Open Buildings comes first in Africa, South and South-East
  Asia and Latin America; elsewhere the atlas is corrected by mapped neighbours and a curve. Low filler values of imports (3.76 m for half of Ipanema)
  are replaced. Medians now: Delhi 7.3 m (90 % below 12), Ipanema 15.8, Istanbul 14.3, Tokyo 6.4. Single buildings are still 30 to 40 % off in either
  direction, and low houses beside towers come out too high. Cairo has a few empty spots. `tools/index_openbuildings.py` renews the index.
- `lidar.py`: roof shape, pitch, eaves and height from US laser scans (needs `lazrs`, agreed by VLAD
  on 24 December). `devtools/lidar_index.py` renews its index. Elsewhere `styles.py` guesses by region.
- `streets.py`: age of a street from the plan, rows built as one, repeated models. `aerial.py`: roof colours from open aerial photos in
  ten countries (Poland and North Rhine-Westphalia reset connections, Portugal refuses the coordinates). `panorama.py`: wall
  colours from Panoramax street photos. The container may not reach `nl.panoramax.xyz` and the OVH storage of the French photos,
  so Amsterdam was never tested; a PC should reach them. KartaView was empty in eight cities, Mapillary needs a key, Google forbids it.
- `rooms.py`: places one can walk into (checkbox in the app, `Options.rooms` is how many at most). The far version is also the collision,
  so walls with a doorway get theirs from `solid_wall` (material `x_solid`, never drawn). Check first in the game: walking
  through a door, how bright rooms are by day and night (`rooms.SKY`, `INDOOR`), whether shop glass (`d_glass`, decal shader) looks
  right, frames per second downtown. No navmesh; door leaves are only a picture.
- `people.py` and `plugin/people.h`: people in those rooms (built after 0.6.6, not seen in the game yet). `rooms` marks spots (`n.spot`, `n.stand`),
  `people.fill` gives them to staff and visitors that suit the place and the country, `people.lines` writes `person ...` into `rw2gta.txt`, and the plugin
  creates at most 16 of them within 45 m. They do not walk about. Staff greet, everybody cowers when the player shoots. All native hashes and model names were
  looked up; names of scenarios and the barber's animation (`people.CUT`) come from memory, and the plugin copes with wrong ones. Check in the game: height
  and direction of those who sit (`z` in `n.spot`, `people.BENCH` and others), the barber's hands, people pushed into furniture. `tests/test_people.py` runs the plugin's part.
- `styles.py` picks a look by country (`COUNTRIES`), else by place on the globe (`_region`). `faith` decides church, mosque, Indian temple or
  hall; without a word in the data it guesses from the region. `streets.small_homes`: tiny buildings are homes where the map is full of them.
- Still open here: roof colours outside the ten countries (idea: Sentinel-2, 10 m pixels), Flanders' photo terms were not read (the page did not load).

## Lessons that cost time

- **Compare with the game's own files before guessing.** Nearly every big fix came from reading vanilla files with
  fivefury (on VLAD's PC, read only): page flags, shader registers, path nodes, ped density, grass, vertex colours.
- A crash while loading was a texture crossing a memory page; `rsc.ytd` writes texture dictionaries for that reason.
- Shader constants need their register numbers (`rsc.fix_registers`). Most count up from 160, `water_poolenv` does not.
- The game hangs or crashes when a dead end has uneven lane counts in the path nodes.
- Packs must be enabled in `GROUP_UPDATE_STREAMING`, or models load but placements and collision never appear.
- Vertex colours are light, not paint: red sky light, green **indoor** light (about 0.06). All at 1 made maps look flat.
- People appear only where navmesh polygons carry density: 1 in suburbs, 3 downtown, none on roads. Check that the
  `sidewalk` layer never contains roads (it once did, and people walked all over the streets).
- z = 0 is the game's ocean. Other water is a sheet with pool shader over a shallow bed; nobody can swim in it.
- Coarse elevation (`eudem`, `srtm`) contains roofs, so dense cities get levelled ground (`world._level_city`), and towers become dunes,
  which `world._without_towers` removes. A tile that also names a fine survey is fine (`world.is_coarse`): Manhattan was once taken for coarse.
- Overture has no lane counts (`osm.py` reads them elsewhere), few surfaces and few building styles; those are guessed by rules.
- fivefury reads grass instances wrongly (they sit in the graphics segment) but writes them correctly.
- The game gives faces that look straight down almost no light. The underside of bridges (`bridges._loft`, `below`) has normals that
  lean to the side, full sky light and some indoor light (`look.UNDER`). Lower `UNDER` if decks glow at night.
- Car parks tagged `underground` or `rooftop`, or below level 0, are left out: courtyards and parks lie on top of them (Jussieu).
- The sandbox cannot run GTA. Only VLAD can confirm things in the game, unless they allow using their screen.

## Land and nature (branch `claude/project-thread-dkri4c`)

Rules for every place, nothing drawn by hand:

- `raster.py` reads three free satellite rasters by range request: tree heights (Meta/WRI, 1 m), land cover (ESA WorldCover, 10 m), elevation
  (Copernicus, 30 m). `nature.py` turns them into real trees (`crowns`, `plant`), wild ground (`wild`), rocks and cacti (`litter`) and simple
  shapes for forests beyond 215 m (`far_trees`), where the game stops drawing its own.
- `climate.py` knows the Koeppen zone of any place: plants, colours of soil and rock, tree line, snow, weather. Weather is only forced in deserts,
  tundra, ice and winter. `Options.season = "winter"` (checkbox "Winter" in the app) lays snow where the place has real winters.
- `gardens.py` gives each house its plot (Voronoi cells), with the fences, hedges or walls usual in the region, patios and beds.
- `props.TRUNK` lists thick trunks, estimated from pictures; they keep 0.5 m off pavements, drives and walls. Slim trees may stand in pavements.
- Places without streets, houses or trees work. Business areas out of reach of cars get no car park (Namche Bazaar once was one).

Seen in the game: the Chicago suburb (summer and winter), Zermatt, Delhi, Merzouga, Ubud, Tucson. Not yet: arctic.

**Dry places (`drylands.py`, `satellite.py`; Tucson and Uluru seen in the game):** sixteen plant communities from Sonora to the Gobi, chosen by climate and place
(`community`). Each lists big plants one by one and small ones for the grass batches, in plants per hectare of closed scrub. The land cover thins them: `life` is the
share of green around, so dunes stay empty. The numbers come from general descriptions of these landscapes, not from counts. `satellite.tones` measures the colour of
open ground in one clear Sentinel-2 day (red at Uluru, white pans in Botswana) and `climate.dress` applies it; without network the climate's colours stay. In savannas only
bare soil is measured, because grass is green, golden or burnt there. Checked in the preview: Tucson `32.29 -111.03`, Mojave `35.01 -115.47`, Nevada, Marfa, Atacama, Merzouga,
Uluru `-25.24 130.98`, Alice Springs, Kalahari `-26.8 20.7`, Gobi, Niamey, Serengeti, Almeria. Grass batches and the far shapes (`nature.SHAPES`: lumpy crowns, palms, shrubs,
cacti) do not show in the preview, so look at them in the game first, with frames per second at Uluru (93,000 tufts on 600 m).
`world._without_towers` finds the ground under downtowns: a stiff sheet over the map and 1200 m around it that holds on to open land and to rises
which the buildings cannot explain. Compared with laser ground, using only the coarse survey: nine US downtowns 24 m off before, 2 m after (the Loop of
Chicago 61 m, now 2 m); six cities it was not tuned on 4 m before, 2 m after. Scatter 3 to 4 m, single spots up to 20 m. Montmartre, Nob Hill and the
slopes of Hong Kong stay. Hong Kong `22.2830 114.1560` and Shanghai `31.2380 121.5000` were looked at in the preview, not in the game.
Licence wording of Copernicus and WorldCover comes from memory: compare it with their pages before publishing the app.
Tropical houses look North American.

## Big map and directions

`routes.py` writes the street network into `streets.txt`, `game.plugin_text` appends it to `rw2gta.txt`, `plugin/route.h` finds the way and
`plugin/rw2gta.cpp` draws it. `tests/test_route.py` runs route.h outside the game. Optional lines before the network: `miles`, `weather NAME`, `room X Y Z REACH`.
A text of the game holds 99 letters at most.

## Where materials meet

`ground.plan` smooths stone outlines and gives walls in the street 0.45 m of paving, `_Heading` turns the texture with the street,
`decals._borders_between` lays setts, dust or a thin joint on the border. A joint has to be straight: a wavy one looks like a crack.

## Reaching VLAD's PC, Blender and GTA

The container has no Windows and no game. What was used, all through the Claude desktop app on the PC, which must be open:

- **Files:** the device tools on the project folder. Its shell is a Linux VM, so it cannot start Windows programs.
  Deleting is off until allowed.
- **Windows programs:** Blender open with its MCP extension; `execute_blender_code` runs Python on the PC, and
  `subprocess.Popen([r"<app>\python\python.exe", "-B", script, ...], creationflags=0x08004000)` starts a program without
  a window. Write its output to a file and read that; long calls time out.
- **The game's files:** `D:\SteamLibrary\steamapps\common\Grand Theft Auto V`, read only, with `devtools/vanilla`.
- **The running game:** computer use can start GTA, load story mode and take screenshots. `rw2gta_dev.asi`
  (`devtools/console`) takes commands from a file: move, look, read positions. Quit without saving.
- CodeWalker opens only as administrator, and Windows security prompts cannot be clicked: both need VLAD.

- **A quick test without the app:** `TEST BUILD` in the project folder has `run.py NAME LAT LON SIZE` (start it through Blender's Python) and
  `install.sh NAME` (device shell, game closed). `devtools/cam.sh x y z pitch heading` points a camera, `go.sh x y z heading` moves the
  player, `drive.sh x y z heading seconds` drives around and prints frame times. Game coordinates are local metres + (6300, -1500).
- **The shared folder runs programs with low rights:** an app started from the project folder cannot write to `%LOCALAPPDATA%` or the game. VLAD
  has to copy the app folder elsewhere (the desktop) before starting it. Do not remove that protection.
- GTA starts with `os.startfile("steam://rungameid/271590")` through Blender, then Play with the Legacy entry, then STORY MODE; keys need
  to be held for 0.2 s.

**A new thread has to ask VLAD again for:** the connection to the PC and its project folder, the Blender tools, screen
access for GTA, deleting files there if needed, and the GitHub repository if it is not attached. VLAD has said that Claude
may test the game itself. Still ask before taking the mouse or screen, since VLAD may be using the PC.

On the PC: the game folder holds the `mods` folder with the last installed map, `rw2gta.asi`, `rw2gta.txt`,
`rw2gta_dev.asi` and `rw2gta_dev`. The project folder holds `APP 0.2` to `APP 0.5` and `APP 0.6.4`, `APP 0.6.5`, `APP 0.6.6` (current); `NEW APP`, `app`,
`RealWorld2GTA.zip` and `preview` are old leftovers. Maps and caches are in `%LOCALAPPDATA%\RealWorld2GTA`.

## Other open feedback and next steps

1. Ask VLAD about the unconfirmed list above, people and grass first.
2. Large villas get flat roofs (Florida). Better roof shapes, perhaps from LiDAR where it is open data.
3. No people, props or navmesh on bridge decks. Cars sometimes take shortcuts through courtyards.
4. Dense areas over about 1.5 km are heavy for the game.
5. A newer Overture release needs a new index (about 1 GB to download); the app ships one for a fixed release.
