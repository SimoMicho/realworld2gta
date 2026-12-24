# Pick-up note: land and nature (branch claude/project-thread-dkri4c)

Paused again 24 December 2026, to save VLAD's usage (few threads at once). Continue when the coordinator says so. Delete this file when the work is merged.

## The job, for any place in the world
Back yards from data instead of odd gaps; trees where they really are (example: behind a condominium in the Chicago
suburb); climates including extreme ones, with mountains and matching weather; the terrain itself.

## Found so far
- `props._green` scatters trees at random: 15 to 40 % of an 11 m grid on lawns, more only inside mapped forests and parks.
  Unmapped woods therefore never appear. `props.palettes` knows only latitude, not climate.
- `ground._fill` makes all unmapped land beside houses plain grass: no fences, patios or plot borders.
- Coarse elevation is only levelled in dense cities (`world._level_city`).
- VLAD's first Paris picture shows large buildings floating over a slope on blocks (foundations: buildings thread).
  The second shows a steep plank footbridge and a slab end standing out of a lawn (bridges: roads thread).

## Done
`rw2gta/raster.py` (new, nothing in the generator uses it yet) reads all three rasters by range request with numpy and zlib only:
`canopy(w, cache)`, `cover(w, cache)`, `dem30(w, cache)`, each a `Picture` with `.value(x, y)` and `.smooth(x, y)` in local metres,
or None without data. Read without errors, 1 to 4 s each on first use, for Chicago, Paris, Zermatt (46.02 7.749), Longyearbyen (78.22 15.65),
Abu Dhabi (24.47 54.37) and Manaus (-3.1 -60.02). Tree heights above 2 m cover 23 % of the Chicago square and 12 % of Paris.
`devtools/checks/tree_heights.py LAT LON SIZE PICTURE.png` draws tree heights with buildings and roads on top.

Not yet done: **look at that picture** to confirm that the trees line up with houses and the condominium; no test in `tests/`;
`dem30` returns None beyond 50 degrees latitude, where its files are narrower.

- Canopy: Meta/WRI v2, `dataforgood-fb-data` bucket. CC BY 4.0 according to the catalogue the buildings thread read, credit needed.
- ESA WorldCover 2021 and Copernicus GLO-30: check licence pages, then add credits to README, LICENSES.md and `attribution` in `pipeline.py`.
- Climate: PyPI `kgcpy` 1.1.8, `kgcpy/kmz_int_reshape.png` (450 KB, about 3 km; package BSD, data Rubel et al. 2016). Not opened yet.
- The buildings thread adds `lidar.py` (US laser scans, package lazrs) and offers its vegetation points; it also loads businesses into `w.places`.

## Plan
1. Check the alignment picture and add a test for `raster.py` with a small made-up TIFF.
2. Trees: peaks of the canopy height, clear of roofs and roads; heights choose model and scale; random planting only without data.
3. Yards: plots from houses and streets, then fences, hedges, patios and sheds, never across drives or walks.
4. Climate: class from the raster plus height above sea; ground colours, plants, snow line, weather and time.
5. Mountains: better elevation, rock by slope, snow by height, less smoothing away from streets.
6. Tests in `tests/`, then compare Chicago and Paris with a desert, an arctic town, a mountain valley and a tropical place.

## Agreed with the testing thread
It merges all branches and edits `plugin/`, `chart.py`, `decals.py`, `look.py` and, in `ground.py`, stone road claims, `_Heading`
and `_tile`. Ours: `terrain.py`, `yards.py`, `ground._fill`, vegetation, new entries in `ground.MATERIAL` and `textures.py`.
Send it branch, commit, what to look at and coordinates, including the extreme places. Weather, time and snow go through
`rw2gta.txt`, which its plugin applies: send it the values. It can check model names against the game's files.

Baseline for comparison: `generate.py 42.0623567 -87.9777002 600`, made from commit 00331bc in 71 s (324 buildings, 262,853 triangles).
