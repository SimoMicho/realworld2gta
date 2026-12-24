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
- Extra Python packages in the app: `fivefury 0.5.1, szio 1.4.0, duckdb, shapely` were agreed. Ask before adding more.

## Get going (Linux, a fresh container)

    python3.13 -m venv /tmp/venv && /tmp/venv/bin/pip install -r requirements.txt
    for t in ground buildings life look app; do /tmp/venv/bin/python tests/test_$t.py; done       # no network needed
    /tmp/venv/bin/python devtools/generate.py 42.0623567 -87.9777002 600 /tmp/out /tmp/geo         # about 45 s

Two test places: VLAD's Chicago suburb `42.06235670106840 -87.97770023345947` (houses, parks, a pond, a school) and
Paris `48.85166309762743 2.3501408100128174` (dense blocks, river, quays, cobbles; 1000 m takes about 2.5 minutes).

To look at maps: put them into `<dir>/maps/<name>`, start `RW2GTA_DATA=<dir> RW2GTA_NO_WINDOW=1 python -m rw2gta.app`
and take pictures with Playwright. `Viewer.set({x, y, z, turn, tilt, distance})` moves the camera, angles are radians.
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

## State

Version 0.5.0 (24 December 2026), all on `main`.

**Seen working in the game:** loading the map and its collision, buildings, roads, trees, street furniture and F9; driving off the
edge of the map; and, from VLAD's 0.5 screenshot of Paris, relief on stone and cobbles, baked shade, gutters and cracks.

**Built, tested outside the game, not confirmed inside it:**
- people staying off the roads, after the navmesh fix in 0.4
- pond and pool water, calmer sea and river
- 3D grass batches on lawns, and their cost in frames per second
- sports fields, playgrounds, two lanes each way on main streets, the F10 town map
- no crash when driving fast across the map: 0.2 crashed, 0.3 fixed the cause that was found, no crash reported since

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
- Coarse elevation (`eudem`, `srtm`) contains roofs, so dense cities get levelled ground (`world._level_city`).
- Overture has no lane counts, few surfaces and few building styles; those are guessed by rules.
- fivefury reads grass instances wrongly (they sit in the graphics segment) but writes them correctly.
- The sandbox cannot run GTA. Only VLAD can confirm things in the game, unless they allow using their screen.

## Open feedback and next steps

1. **Surfaces that meet badly** (screenshot, 24 December, Paris): in work.
2. Ask VLAD about the unconfirmed list above, people and grass first.
3. Large villas get flat roofs (Florida). Better roof shapes, perhaps from LiDAR where it is open data.
4. No people, props or navmesh on bridge decks. Cars sometimes take shortcuts through courtyards.
5. Dense areas over about 1.5 km are heavy for the game.
6. A newer Overture release needs a new index (about 1 GB to download); the app ships one for a fixed release.
