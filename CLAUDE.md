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
    for t in ground roads buildings life look app nature route people blocks santos stadiums; do /tmp/venv/bin/python tests/test_$t.py; done       # no network needed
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
- Street names hang on the traffic lights (`signs._hang`, since 25 December, not seen in the game): each light shows the street that is coming up, 2.4 m wide.
  A street that only changes its direction word at a crossing (Central Road, West Central Road) is named once there (`junctions.once`). Poles with names stand only where there are no lights, one per crossing. `props.lights` places the lights before the signs for that. `signs.ARM` (5.35 m, upper edge) was
  estimated from one screenshot: if plates float below the arm or cut through it, measure `prop_traffic_01a` and `01d` (`devtools/vanilla/model_sizes.py`).
- `junctions._groups`: divided streets make two or four places in the map that are one crossing for a driver (`Junction.group`, `Arm.inner`). `middles` paves the square
  between four carriageways: it used to become a round slab of sidewalk (Arlington Heights Road and Central Road, `42.0665 -87.9799`), with stop lines around it.
- A street that runs into a divided one at a slant (Kirchhoff into Central Road, `42.0666 -87.9836`) crosses its near half on a piece that is far from square to it. `_halves` now knows the halves
  by the direction of their traffic, so both places are one crossing (up to 50 m apart), and every way in has its light; before, two of three were skipped as "between the halves". Not seen in the game yet.
- Lines along a median (`roads._dividers`): they run on past streets that join on the other side (`junctions.left_of`), where the halves draw apart and where a carriageway widens; they used to
  break off up to 27 m before a crossing. Stop lines and signs inside the opening of a median under 20 m are gone (`control == "wait"`, traffic still gives way there). Looked at in plans only.
- `pavements.py`: which streets have no sidewalk, block by block, seen in the aerial photo of `aerial.py`. The map data names sidewalks for about a tenth of the streets; every other street with houses got
  two. Now a block without a pale line in open lawn on both sides gets none (South Pine Avenue between Central Road and East Magnolia Street, `42.0655 -87.9787`, as VLAD said). Trees hide most, so unclear blocks
  keep the old rule. Compared with 106 mapped sides around Chicago and in Atlanta: 2 wrong, and those stay because they are mapped. Changes 5 % of the sides without data. The American
  photo server often answers 504; then nothing changes. Not seen in the game.
- **Photos from ArcGIS servers were stretched** until 26 December: asked in degrees, the server changes the box to the shape of the picture, up to 25 % off north and south of the middle. Roof colours and
  sidewalks in the US were therefore measured in the wrong places. Now asked in web mercator (`aerial._arcgis`), files are called `photo2_`. `USGSNAIPPlus` answers more often than `USGSNAIPImagery`. Sidewalks taken away
  without data: 16 % of the sides instead of 5; of 23 mapped sides near Pine Avenue one was judged wrongly, and mapped ones stay anyway.
- `lots.py`: car parks nobody mapped, seen in the same photo as wide asphalt beside service roads, metre by metre; hidden under trees up to 22 m is bridged, unseen stays empty. Example: flats on South Dwyer Avenue `42.0700 -87.9975`.
  **Without the photo** (the American server brought 2 % of 6 km on 26 December) the laser scans on Amazon answer the same question: `lidar.shine` reads how brightly the ground shines back, and asphalt is
  far darker than lawn (about 15,000 to 29,000 against 40,000). Only around the roads in question, at most 300 MB and 150 s. Dwyer comes out as with the photo. Concrete is as bright as lawn and stays unseen there.
  Where a road has bays, all open asphalt within 20 m belongs to the car park (`lots._asphalt`): both lots of the park north of Rolling Meadows High School, `42.0695 -88.0163`.
  On 6 km: 1970 roads to look at, 3.5 minutes and 3576 rows in the container, kept in the cache (`shine_`).
  `ground._forecourts`: ground between a shop and its service road inside a mapped shopping area is a car park even where it runs on into the yards next door (West Campbell Street east of Wilke Road, `42.0829 -88.0041`,
  was lawn around a stub of road). Bays there are laid out by us. Looked at in plans only.
  Flats and rows of homes on a private road get no drive of their own (`yards.Ways.shared`). Bays along public streets and car parks without any mapped road are not looked for.
- Loose kerbs in car parks (VLAD's "weird hedges", 26 December): where a car park and a road missed each other by 2 to 50 cm, a strip of grass was left with a kerb on both sides. `ground._ribbons` turns free ground
  narrower than 0.7 m with asphalt on both sides into asphalt. Most were slivers of sidewalk a few centimetres wide, gone since `ground.plan` opens the walks by 0.2 m.
  In 900 m around `42.0830 -87.9835`: 111 in 0.8.6-test, 13 after the walks, 1 now. Checked in the ground plan, not in the game.
- Stop signs in car parks: only mapped ones (`w.exits`). VLAD wants them where they really are, not by rule. Rolling Meadows High School has none in OpenStreetMap; the photo is too coarse to see them.
- Slanted crossings (Kirchhoff and Chestnut, `42.0679 -87.9867`): stop signs found no room in the sharp corner and were dropped while the line stayed. They now move back up to 10 m. Crossings lean with the walk that uses them (`roads._lean`).
- Turning lanes past a corner (`Junction.slip`, Arlington Heights Road and Northwest Highway, `42.0829 -87.9805`): no lights, stop signs or lines for the street that runs on; before, the main road had to stop there. Paint ends at the
  carriageway of the other street (`roads._others`), and scraps of ground under 45 m2 between lanes are asphalt.
- Turn lanes nobody mapped (`lanes._across`, Central Road and New Wilke Road, `42.0666 -88.0042`): a divided street without a lane count gets, for 90 m before a main crossing, the lanes that go on behind it
  and a left-turn lane if the opposite side has one; it takes its room from the median, and `roads.medians` keeps slabs from 1 m on. Only North America, only divided streets: 2 places on the 6 km map. Compared with
  the photo there: outer kerb within half a metre. Plans only.
- Kerbs (`roads.curves`): the corner radius was 2.5 m and the game's cars need about 7, so they drove over the sidewalk. The kerb now follows `turns.find`, 1.5 m away from houses.
- Cars that stopped on the main road at Maple Street (`42.0701 -87.9805`): likely the pedestrian crossings that every arm got in the path nodes, and house drives as junctions. Both are gone on streets with the right of way. **Not proven, look at it first.**
  None of this block was seen in the game yet; plans and photos only.
- Traffic against its direction (Route 53 at I-90): where a road left the map, `Graph._connect` opened everything without a way back to both directions, 12.7 of 18 km of motorway there. Now carriageways are joined at the
  edge up to 170 m apart, and main roads or ramps that still lead nowhere get no traffic. Collector lanes and ramps cut by the edge are therefore empty.
- Car parks on Route 53 (`42.0915 -88.0300`): unmapped ground touching a business area became a car park as a whole. Now only the part inside, 16 m off motorways, and not where the photo shows lawn (`lots.lawns`).
- `guide.py`: direction signs of highways. Number, routes and towns are the real words of OpenStreetMap's ramps (`destination`, `destination:ref`, `junction:ref`, read by `osm.py`); layout and place
  follow habit: over the lanes 15 m before an exit, beside the road 1/2 and 1 mile (500 and 1000 m) before, in the gore, and at ramps from a street. Without words a ramp shows the street it leads to.
  `guide.of(w)` plans the whole map once, before it is cut into blocks. Look at I-90 and IL 53, `42.0590 -88.0320` 1200 m, and Frankfurt `50.0530 8.6000`. Seen in the preview, not in the game.
  Missing: exit numbers that are only on the junction point (Germany), lane arrows of the real boards, signs on bridges, and their light at night.
- **Railroads (`rail.py`, 26 December, preview and plans only, not seen in the game):** everything comes from the map data (`rail` segments, platforms, stations), on every map. `load` sets `w.rails`, `w.platforms`, `w.stations`;
  subways and tunnels are left out, trams (`tags["flush"]`) lie flat in the street. `join` gives street and track a common point, so that `terrain` finds one height for both. `Plan` is what the ground needs (bed, slabs in
  streets, walks over the tracks, platforms with ramps, a walk from each platform to the next street or footway), `build` makes ballast and rails, `equip` the signs, lamps and gates. Stations without mapped platforms get two (`_missing`).
  `spans` and `stops` say where streets cross tracks; `roads` paints stop lines there and `traffic` takes away path nodes on and between the tracks and sets the speed to slow. **No trains run**, so gates stand open and lamps are dark;
  the game's trains need their own track files (`trains*.dat`), not tried. Look at Arlington Heights `42.0830 -87.9835` 450 m (three crossings, station), Tokyo `35.6685 139.6503` 450 m (crossings, bridge), Freiburg `47.9965 7.8415` 500 m
  (large station, trams on a bridge), Paris Est `48.8775 2.3590` 500 m (service roads run over the tracks at the end of the platforms there). Check in the game: do cars cross without stopping for good, and is there a bump?
- `access.py`: the map data calls hospital ring roads and house drives alike "driveway". Only drives of houses stay slabs with the pavement running on; the others are roads
  (`tags["entrance"]`), named or signalled ones streets (`unclassified`), so their lights belong to a real crossing and work. Example: hospital on Central Road, `42.0668 -87.9912`.
- `world._at_joints`: a street cut less than 1.5 m beside a junction lost an arm there: no stop line, broken lines, dead lights and cars that could not go on. Cuts now move onto the junction.
- Lights in the middle of a street (`w.midblock`, crossings for people) stand there without a crossing in the traffic paths, so they probably stay dark.
- Letters: the font inside Pillow has no ß, Cyrillic or Greek, so whole countries had no name signs. `assets/fonts` holds Overpass and Noto Sans (OFL); other scripts show
  the English name from the data, or no sign. Chart and shop signs still use Pillow's font.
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

**Where to pick up (25 December, 17:45 UTC):** `claude/project-thread-pnsap4` holds everything, version 0.8.7-test. It is **not on `main`** (0.7.0); that needs VLAD's yes.
On the PC it is `APP 0.8.7-test` in the project folder (older 0.8 versions offer maps that are too large, and do not put heightmap.dat back when they remove a map).
8.4 km crashed the game while loading (see "How many models fit"). `devtools/cut_map.py` cut the middle 6 km out of that map, it is installed, and VLAD walked around it: "pretty much everything is in".
New since then, **not seen in the game**: lights for every way into slanted crossings (Central and Kirchoff, `42.0666 -87.9836`), lines along medians (Central and Dunton, `42.0666 -87.9824`), both need a new map;
the heights in heightmap.dat against shadows that come and go (`santos.heights`), already in the installed map: check at the ice cream shop. Low shops like that one (`42.06685 -87.98078`): sign, door, awning and a walk to the street, new map needed.
0.8.4-test starts on Windows, but 6 km died there after 15 minutes: `set_precision` of GEOS refuses some outlines ("unable to assign free hole to a shell"), for instance a yard with a spike. About one block
in 25 meets one, depending on where the pin is, so a small map mostly works and a large one hardly ever. Fixed in 0.8.5-test: `rw2gta/__init__.py` repairs such outlines, and `blocks.build` starts a block again with
another grid (`ground.SHIFT`) when GEOS still gives up. The failure was repeated here and is a test. Always make a full 6 km map before handing over a version. A run that fails leaves its place and settings in `last-run.log`.
VLAD generated 6 km with 0.8.5-test on 26 December (25 minutes on the PC), installed it and is happy with most of it. 0.8.6-test adds highway signs (`guide.py`), streets without sidewalks (`pavements.py`) and
a patient photo download: the American photo server (NAIP) was overloaded all night, one lost piece used to drop the whole photo, and with it roof colours and the sidewalk rule. Now pieces are asked for in quarters and
missing ones stay black (`aerial._drawn`, 5 minutes at most, 100 s if nothing comes). The sidewalk rule has not been tried on 6 km, because only 22 % of that photo came. 0.8.6-test was not started on Windows.
0.8.7-test (26 December, on the PC since 08:35 UTC) adds car parks, shops behind them, corrected crossings and kerbs, railroads, stadiums and mown lawns. 6 km around VLAD's pin `42.0809 -87.9981` finished in the container in
41 minutes with 3 processes (11 of them loading, 5 of these waiting for the photo; 0.8.5 needed about 29): 13,714 models of 16,000, 1600 .ybn, 996 .ymap, 1.48 GB; 0.8.4 had 13,446 models and 974 .ymap. So 6 km still fits. Only the last
stadium fix (55987b9, fences) came after that run. Nothing of it was seen in the game or started on Windows. The photo server was still overloaded: 4 % of the photo came, so sidewalks there follow the old rule mostly.
VLAD can be waiting at the PC: copy a version first, long test runs in the background, never one long blocking step.
Next: VLAD's results, then a proper 0.8.0 for `main`.

Version 0.7.0 (24 December 2026, evening) on `claude/project-thread-pnsap4`: large maps and room to turn. Also on `main`.

**Seen in the game** (pictures in `/mnt/project-files/shots/0.6`), always at 60 frames per second and without a crash: Kirchoff/Wilke 450 m, Chicago suburb
600 m (summer, winter, night), Paris `48.8500 2.3535` 800 m, the Marais with 106 rooms, Zermatt, the Los Angeles freeway, Old Delhi `28.6560 77.2300` (before
the new heights), Merzouga in the Sahara `31.0990 -4.0117`, Rio `-22.9840 -43.2030`, Ubud on Bali `-8.5069 115.2625`, Hong Kong `22.2830 114.1560` 700 m,
Tucson `32.2900 -111.0300` and Uluru `-25.24 130.98` with their desert plants, Jussieu's courtyard, bars and barbers with people in them (Paris `48.8580 2.3580` 350 m). That covers lanes, turn arrows, stop signs, lights with queues, people, grass, Jussieu on its pillars, rooms by day and night, lit
windows, shops and signs, the F10 map with waypoint, route, directions, a new way after a wrong turn and the arrival.

**Not seen in the game yet:** extra street lamps in narrow streets, date palms of oases, mapped signs in Helsinki, arctic, Shanghai,
Istanbul, deep forests (Hallstatt `47.562 13.649`), mosques and temples, sports fields and pools close up.

**Room to turn (`turns.py`, seen in the game on Bali, the old jam is gone; Old Delhi not driven yet):** a car turning right on Bali hit a house corner at the kerb and blocked the crossing for good.
Now houses lose the corner (at most 3 m deep, 30 m2, a quarter of the house) or a strip that stands in the curve or in the lane, fences and props stay out of the curves
(`w.turns`), and traffic leaves streets where it cannot fit (`Graph`, 0.8 m around houses). `turns.LEG` is how early a car starts to turn: estimated from that one accident, so raise it if
cars still hit corners. Turns blocked in the calculation before and after: Bali 41 and 9, Old Delhi 41 and 4, Marais 7 and 0, Hong Kong 11 and 7; the Chicago suburb changes nothing.
What is left would cost too much of a house. `ground.plan` was not touched. Look first at game position 6135 -1427 of `-8.5069 115.2625` 600 m, then drive around Old Delhi `28.6560 77.2300`.
Known weak spots: turns that stay too tight, see above.
Boulders stay pale on red ground (Uluru).

**What limits the size of a map:** see "Large maps" below.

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
- `people.py` and `plugin/people.h`: people in those rooms (in 0.6.6, seen in the game in a bar, a restaurant and a barber shop; shots, greetings and F9 back were not tested). `rooms` marks spots (`n.spot`, `n.stand`),
  `people.fill` gives them to staff and visitors that suit the place and the country, `people.lines` writes `person ...` into `rw2gta.txt`, and the plugin
  creates at most 16 of them within 45 m. They do not walk about. Staff greet, everybody cowers when the player shoots. All native hashes and model names were
  looked up; names of scenarios and the barber's animation (`people.CUT`) come from memory, and the plugin copes with wrong ones. Check in the game: height
  and direction of those who sit (`z` in `n.spot`, `people.BENCH` and others), the barber's hands, people pushed into furniture. `tests/test_people.py` runs the plugin's part.
- `styles.py` picks a look by country (`COUNTRIES`), else by place on the globe (`_region`). `faith` decides church, mosque, Indian temple or
  hall; without a word in the data it guesses from the region. `streets.small_homes`: tiny buildings are homes where the map is full of them.
- Still open here: roof colours outside the ten countries (idea: Sentinel-2, 10 m pixels), Flanders' photo terms were not read (the page did not load).

## Large maps (in 0.7.0, seen in the game up to 3.6 km)

**Seen in the game on 24 December:** suburb 900 m, 1.8 km and 3.6 km, Paris 1.8 km. All loaded to the edges, no holes where simple models take over (still pictures; not watched
for flicker while driving), always 60 frames per second, also in a car at up to 37 m/s. The ground carried the player at ten places spread over 3.6 km, and the F10 map worked. The game then
used 4.4 GB of memory and 4.1 GB on the graphics card. Generation on VLAD's PC (6 cores, low priority, game menu open): 900 m 140 s, 1.8 km 234 s, 3.6 km 701 s, Paris 1.8 km 453 s.
Not checked: people crossing seams, console windows and cancelling in the app.
`devtools/cam.sh` moves the game's streaming focus. If it is not cleared (`31B73D1EA9F01DA2`, now in `go.sh` and `drive.sh`), collision loads only around the camera and the player falls through the ground.

VLAD wants areas about as large as the map of GTA V itself. Above 800 m, `blocks.tidy` rounds the size to a multiple of 300 m and the map is
built in squares of 600 m by several processes (`blocks.run`; `RW2GTA_WORKERS` sets how many). Up to 800 m everything runs as before, in one piece.

- `World.view(core, margin)` is the part of the map a block sees: same coordinates, 75 m of surroundings, `w.core` is what gets built. Generators
  must use `w.x0 .. w.y1` instead of `half_w` (a view has none), `w.mine(x, y)` to keep only their own things, and seeds from map coordinates.
- Only the whole map knows: elevation, lanes, path nodes (`life.traffic_files`), town map, directions, lists of models (`export.write_lists`).
- The navigation mesh is linked in a second step (`blocks.link`), because polygons at a border need the numbers of those next to them.
- From 1800 m on, `skyline.py` makes one model for every 300 m: ground sheet with a picture from above, buildings as boxes. It uses the trick of `far_trees`: near
  the player its drawable is a speck under the ground, from `reach - 165` m on the simple model. Full models are listed up to `reach` (450 to 950 m,
  less in dense cities, `blocks._reach`).
- The pack is split into several archives inside `dlc.rpf` (names have 16-bit offsets, `export.MOST_NAMES`) and written from disk.

Measured in the container, 3 processes: suburb of Chicago 1.8 km 156 s and 147 MB; 3.6 km (36 blocks, 7926 buildings, 12.3 million triangles) 10 minutes plus 2.5 for loading,
509 MB pack, about 1.1 GB on disk while it is made, 23 MB of downloads, up to 1.2 GB of memory in each process. Before, 2 km spent 5 minutes on
street planning alone (with the profiler on) and 3 km did not finish. Paris 1.8 km (4968 buildings, 14.3 million triangles): 6 minutes plus 2 for loading, 358 MB, 2 GB in each process, full models up to 530 m in the densest blocks.
Seams compared on real data: ground within 4 cm, 61 of 64 walking links across a seam answered.

**Check in the game first:** 1.8 km, then 3.6 km. (1) Does everything load, also far from the middle? (2) Does the change from simple to full models leave holes or
flicker, at about 450 to 900 m? (3) Frames per second and memory in the middle and while driving fast across the seams. (4) Do people and cars cross the seams (multiples of 600 m from the
west and south edge)? (5) Does the F10 map show (its picture is 4096 points wide above 2.1 km)? (6) The name signs, which have their own texture files per block.
If models are missing, suspect the number of models in the one .ytyp (about 7000 files at 3.6 km).

**In the place of Los Santos (`santos.py`, after 0.7.0, seen in the game once with a 900 m map on 25 December: city and mountains gone, the stadium left):** VLAD chose this on 25 December for a square about as large as GTA's own map (given as
75.8 km2 with its water), knowing that it is risky and may not work. The sea east of Los Santos holds 3.6 km at most (`santos.BESIDE`): the traffic grid ends at 8192 and the city begins
at about 4300 (from memory). Larger maps, up to 6 km (`blocks.LARGEST`), lie around (1500, 1500) instead: `w.origin`, `w.alone`; the option `alone` does the same for a small map, for tests.

- `santos.hide` adds 17,500 empty files (8 MB, 6 s) to the pack of the map, named like the placements, collision, walking mesh and paths of Los Santos in story mode. The game
  takes ours only if the archive is marked `overlay` and the pack has a lower `order` than Rockstar's patches (0; with 90 every patched district stayed). `loadCompletely`,
  `locked`, `$level` conditions and `filesToInvalidate` changed nothing. A pack with sets in GROUP_EARLY_ON, GROUP_STARTUP and GROUP_POST_DLC_PATCH hung before the menu. No file of the game changes. Only the names ship (`assets/index/santos.txt.xz`, 21 KB,
  `tools/index_santos.py` makes it from the output of `devtools/vanilla/map_files.py`). The stadium stayed because `map_files.py` skipped
  names with "ped" (sanpedro); fixed, not seen yet. Files of GTA Online are left out on purpose: they would be new names for story mode.
- `game._water` puts a copy of common.rpf into `mods`, whose water.xml is nothing but sea at z = 0. Removing the map, or installing a small one, deletes the copy, or puts the old
  list back if another mod had its own common.rpf. Alternative without that copy: native `LOAD_GLOBAL_WATER_FILE(1)`, the sea of Cayo Perico; not tried.
- `game._heights` writes the heights of the map into heightmap.dat, in the `mods` copies of update.rpf and common.rpf (`santos.heights`), and removing the map puts the old one back. Reason: VLAD's pictures of
  25 December (ice cream shop near Kirchoff Road and Wilke Road) show the same wall once with all shadows and once with none, depending on the camera. The game most likely asks this file where shadows are needed, and it
  still had the hills of Los Santos above a low map (cells of 50 m, x -4050 to 5100, y -4050 to 8400, z 0 to 816). **Not proven and not seen in the game.** It works with finished maps: install them again. If it does not help, the shader change at 300 m below was not the cause either.
- The plugin reads the line `alone`: it holds the player in the air at the start, takes them to the map by itself, and again after a death, an arrest or a fall below z = -40. F9 leads
  to the starting point. Old trains, distant car lights and scenario people are off.

VLAD walked the 900 m map on 25 December: city gone, no invisible walls, people and cars normal, arrival and waking up after a death work, and removing it in the app brought Los Santos and its lakes back.
Left were (fixed in the plugin, not seen yet): red and white lights over the sea at night (`DISABLE_VEHICLE_DISTANTLIGHTS`; if that fails, `distantlights*.dat` can be filled with zeros), and Los Santos
on the game's own map (`SET_MINIMAP_IN_PROLOGUE`). Things also flashed lighter at 300 m by day: far buildings had plain shaders, now they have those of the near ones (`export._mesh_inputs`). Likely cause, not proven.

**8.4 km around the Chicago suburb** in the container, 3 processes: 64 minutes (5 of them loading), 196 blocks, 37,094 buildings, 14,481 roads, 57.5 million triangles, pack 2.5 GB, about 24,700 models, 3136 collision files,
4.5 GB of memory in the main process. That is about 70 KB of pack per building; an archive ends at 4 GB, so about 55,000 buildings are the most (Paris at 8.4 km would have twice that and needs
several packs, or a smaller size). Room in the game (gameconfig.xml): 10,020 .ymap (Los Santos has 4485, a block about 10), 14,700 collision files (8377 and 16), 64,000 archetypes, 81,000 drawables.

**How many models fit (25 December):** the table `DrawableStore` holds 81,000 `.ydr`. The game's own files had filled 56,284 of it when it opened the props of the online pack mpheist, our 25,076 came on
top, and there the log ends. Story mode opens the parts of all online packs outside `GROUP_MAP`, about 64,700 models in the end, so about 16,000 are left for a map. A suburb has 130 per block: 6 km = 13,446.
`blocks.LARGEST` (6000) and `MOST_MODELS` stop larger maps. 6 km then loaded in the game, which fits the count; the crash itself gives no message. Story mode uses 9775 `.ybn` of 14,700 and 7369 `.ymap` of 10,020 (6 km adds 1600 and 974).
For more than 6 km: fewer files per block (one model of far trees per tile instead of four would save a third), or a larger `DrawableStore` in gameconfig.xml of our own copy of update.rpf. Neither was tried.
`devtools/vanilla/stream_files.py` counts the files; OpenIV.log in the game folder shows in which order archives are opened and where it ended.

**Check in the game**, first with a small map: `generate.py 42.0623567 -87.9777002 900 OUT CACHE alone`, installed with `game.install` (it needs the water, not only the pack and the plugin). (1) Does
the game start? (2) Is Los Santos gone: models, distant models, invisible walls, lakes, street lights at night? Write down names of what is left. (3) Does the player arrive without
pressing F9? (4) People and cars on the map? (5) After `game.uninstall`: is everything back? Then 4.5 km, then larger. `devtools/vanilla/pools.py` prints how many files the game has room for:
compare DrawableStore, TxdStore, StaticBounds, MapDataStore and the archetypes with the counts of a large map.
Not hidden, because no way was found yet: the names of the old districts and their gangs, sounds, scenario points (only switched off), the pause map.

A script that generates maps above 800 m needs `if __name__ == "__main__":`, because each new process reads it again.

Not done: forests are only painted on the ground in the distance, stadiums and tanks are plain boxes; no lit windows there at night.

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
- `gardens.py` gives each house its lot. Real property lines come from `parcels.py` (France, Netherlands, Czechia: seen in plans). Everywhere else `_lay_out` finds the
  largest rectangle behind the house, square to it, halfway to the neighbours and clear of drives and walks; on corners it lies beside the house. Never go back to
  "land nearest to the house" (Voronoi): on corners that made thin wedges of fence out in the grass (Fairview Street, `42.0738 -87.9807`). Fences, hedges and
  walls are those usual in the region. `devtools/checks/yards.py` draws the plan; checked in 11 countries, not yet in the game.
- `parcels.STATES` lists registers of 19 American states and Cook County, found on the web but never tried: the container may not reach them. Allow
  `gis.cookcountyil.gov`, set `TRY_STATES`, look at plans, then switch it on. Their licences are mostly not stated.
- `props.TRUNK` lists thick trunks, estimated from pictures; they keep 0.5 m off pavements, drives and walls. Slim trees may stand in pavements.
- Places without streets, houses or trees work. Business areas out of reach of cars get no car park (Namche Bazaar once was one).

Seen in the game: the Chicago suburb (summer and winter), Zermatt, Delhi, Merzouga, Ubud, Tucson. Not yet: arctic.

**Stadiums and sports fields (`stadiums.py`, `sports.py`, 26 December; preview only, not seen in the game):** the map knows Rolling Meadows High School (`42.0650 -88.0180`) as a track and a soccer pitch. `stadiums.find` lays out every running
track once for the whole map (`w.venues`, `World.view` hands them to the blocks) and adds the rest: (1) stands from a small laser scan around each track (`find_stands`: strips that rise evenly away from it; a mapped building in that place becomes the stand),
(2) colour of the lanes and artificial turf from the aerial photo (`_is_turf`, right on 16 fields), (3) by custom only in the USA and Canada and only without a scan: a large stand towards the school, a small one opposite. There also fence, gate with
booth, score board and masts. American football lines are white, soccer lines on the same field yellow (`sports.field_marks`, also for any pitch tagged with both). Elsewhere only lanes and mapped stands. Bleachers: `special._bleachers`; their far version is the collision.
Looked at: Rolling Meadows, Palatine `42.12903 -88.02237`, Prospect `42.07662 -87.95053`, Freiburg `47.99073 7.82723`, Amsterdam `52.34352 4.8541`. Check in the game: walking up stairs and rows, under the stand, colours of track and turf by day.
Not done: school colours and names, tennis courts are always blue, long jump, Amsterdam's Olympic stadium is a flat ring with windows, stands beside pitches without a track are only those of the map.
**Lawn and tall grass:** the lime green ground at that school was the meadow of the satellite's land cover. Grounds in `nature.KEPT` (schools, parks, residential and so on) are now mown outside dry climates; real meadows are darker and carry the game's
`proc_grasses01` knee-high and closer (`grass.TALL`). Watch frames per second in a large meadow. Small unknown buildings on school grounds are no longer houses with back yards (`world.CAMPUS`).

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

- **Python in the device shell:** it has 3.10 and no network. `TEST BUILD/vm/p13_a*` joined and unpacked with `tar xJ` in `$HOME` gives Python 3.13 with fivefury and the generator; copy `lib*.so*` from there
  into `p13/lib`, set `LD_LIBRARY_PATH`, put an empty `duckdb.py` into its site-packages. That reads and rebuilds packs without Blender or Windows (4 GB of memory).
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
`rw2gta_dev.asi` and `rw2gta_dev`. The project folder holds `APP 0.2` to `APP 0.5` and `APP 0.6.4`, `APP 0.6.5`, `APP 0.6.6`, `APP 0.7.0`, `APP 0.8.0-test`, `OLD 0.8.1-test (use 0.8.2)`, `APP 0.8.2-test`, `APP 0.8.3-test`, `APP 0.8.4-test` (fails above about 2 km), `APP 0.8.5-test` (VLAD's map of 26 December), `APP 0.8.6-test`, `APP 0.8.7-test` (current); `NEW APP`, `app`,
`RealWorld2GTA.zip` and `preview` are old leftovers. Maps and caches are in `%LOCALAPPDATA%\RealWorld2GTA`.

## Other open feedback and next steps

**Shops behind a car park (`retail.py`, 26 December, preview only, not seen in the game):** the shopping centre on Kirchoff Road in Rolling Meadows (`42.0793 -88.0180`, 520 m) came out as three storeys with flat windows. Its 20
businesses were known, but shop fronts were only drawn on walls within 16 m of a street, and its 8.6 m counted as three storeys. Now walls towards parking aisles or mapped car parks count like walls on a street (`face`; the businesses, the parking
and the street decide which side is the front), and low wide shop buildings are one high storey (`hall`; not if the map gives a number of storeys, 10.5 m at most): a front for each business, a wide one for the supermarket, sometimes a
canopy, behind it a bare wall with staff doors. Applies wherever the map says retail or has businesses. Seen in the preview there and in Tucson `32.2220 -110.8740` 400 m; as plans in Bletchley, Cologne, Paris, Delhi, Sydney.
New kinds in `places.USES`: store, beauty, dance, insurance (48 signs, the six pages are full; the next kind adds a page). Fronts without a known business stay without a sign.

**Low shops (25 December, preview only, not seen in the game):** the ice cream shop with an awning at chest height is `42.06685 -87.98078` (3.5 m high by laser). Below 3.9 m of wall
(`plans.LOW`) the edge of the roof gets lower and the cornice plain, shops get at least 3.3 m, the sign gives way before the door, and an awning leaves 2.1 m free (`elevations.HEADROOM`) or is
left out. `yards._shop_paths` paves the front of a shop and lays a walk to the street if nothing stands in between.

0. VLAD (26 December, for later): show places one can walk into on the big map (F10), like the icons on the game's own map. The plugin already has them: the `room` lines of `rw2gta.txt`; the kind of business would have to be added.
1. Ask VLAD about the unconfirmed list above, people and grass first.
2. Large villas get flat roofs (Florida). Better roof shapes, perhaps from LiDAR where it is open data.
3. No people, props or navmesh on bridge decks. Cars sometimes take shortcuts through courtyards.
4. Narrow two-way streets on Bali still see minor accidents; a long car stopped askew in front of the house that stands in the road at 6125 -1420, others pass.
5. A newer Overture release needs a new index (about 1 GB to download); the app ships one for a fixed release.
6. Barber shop at game position 6136 -1454 of `48.8580 2.3580` 350 m: the second barber cuts at an empty chair, the customer beside has nobody.
7. Boulders stay pale on red ground (Uluru); they should take the colour of the soil.
