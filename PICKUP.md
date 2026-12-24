# Pick-up note: combining, testing and the big map (branch claude/project-thread-pnsap4)

Paused 24 December 2026, 14:37 Chicago time, to save usage. Nothing here has been in the game yet.

**Written:** `rw2gta/routes.py` (street network as text), `plugin/route.h` (parses it, finds the fastest way, lists turns), `tests/test_route.py`.
`test_grid` and `test_oneway` pass. `test_every_pair_is_connected_and_continuous` fails and the tests after it have not run: first
find out whether some pairs really have no way (the town has a one-way street that ends at the map edge) or `find` is wrong.

**Next, in this order**
1. `game.install` appends `routes.text(w, ORIGIN)` to `rw2gta.txt`; `pipeline` writes it next to `map.json`. The plugin's `text` buffer must grow.
2. `plugin/rw2gta.cpp`: F10 opens a full-screen map with mouse cursor, wheel zoom, drag to pan, click to set a waypoint, right click
   to clear. Route on the big map and the minimap, a marker in the world, "in 120 m turn left onto ...", a new route after leaving it.
   Take over a waypoint set in the game's own pause map. Every native hash must be checked: npm `@ragempcommunity/types-client` has
   names and hashes; a wrong one crashes the game.
3. Optional lines in `rw2gta.txt` for weather, snow and time, for the land thread's climates.
4. Texture borders: see "First task next time" in CLAUDE.md. Baseline maps: Paris 48.85166 2.35014 and Chicago, 600 m.
5. Combine and test. Waiting: buildings, branch `claude/project-thread-2h7y9q`, commit 69ef5b7. Look at 48.8475, 2.3552 (500 m):
   buildings on pillars, pillars solid, people and cars go around them.

**PC:** approved in this thread: project folder (deleting too), GTA V folder, Blender, Steam, Rockstar launcher, Edge (view only), GTA V,
full-screen control. Resolve the game by its full path `D:\SteamLibrary\...\GTA5.exe`, not by name, and only while it runs. It runs in a window.
`rw2gta_dev` answers only while the game is not in its pause menu.
