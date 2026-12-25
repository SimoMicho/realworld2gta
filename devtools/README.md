# Development tools

None of this ships with the app. These are quick scripts, kept because they answered a question once and will again.

**checks/** looks at generated maps. `<map>` is the folder `pipeline.generate` wrote.

| Script | Shows |
|---|---|
| `shots.sh VIEWS [n]` | four pictures of a map from the app's preview |
| `plan.py LAT LON SIZE OUT.png [CACHE] [X Y WIDTH]` | plan from above with lane counts, lights and signs, without generating |
| `fast.py LAT LON SIZE OUT [CACHE] [winter]` | map for the preview without game files, much quicker |
| `yards.py LAT LON SIZE PIC [CACHE]` | plots, fences and patios from above |
| `tree_heights.py LAT LON SIZE PIC` | measured tree heights with houses and roads |
| `ground_heights.py LAT LON SIZE` | bridge ends, coast heights and steep spots (needs a place with water) |
| `navmesh_kinds.py LAT LON SIZE` | ground area per kind of navmesh |
| `ynv_density.py <map>` | ped density in the written navmesh files |
| `dead_ends.py <map>` | lanes at dead ends in the path nodes |
| `ydr_registers.py FILES.ydr` | shader parameters and registers |
| `smoke_test.py APP_FOLDER OUT` | one whole generation; run it on Windows with the app's own Python |

**vanilla/** measures the original game files. They only read, print numbers, and run on the PC that has the game:
`GTA` is the game folder and the first argument a folder with fivefury, such as `APP 0.5\python\Lib\site-packages`
(where a script ignores the argument, set `PYTHONPATH` instead). Do not commit anything they extract.

`shading_and_tangents` (vertex colours, normal maps), `shader_registers`, `grass_batches`, `where_is_model`,
`map_files` (everything Los Santos consists of), `pools` (how many files the game has room for), `stream_files` (how many it brings itself), `path_lanes`, `path_nodes`, `navmesh_density`, `pool_water`, `procedural_plants`, `minimap`.
- `cut_map.py`: cuts the middle out of a finished large map, without generating it again.
- `cam.sh`, `go.sh`, `drive.sh`: camera, player and a self-driving car in the running game, through `console.sh`.
