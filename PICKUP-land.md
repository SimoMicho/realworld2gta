# Pick-up note: land and nature (branch claude/project-thread-dkri4c)

Paused 24 December 2026, before any generator code was written: VLAD wants two, at most three threads running at once, and buildings
and roads go first. Continue when the coordinator says so. Delete this file when the work is merged.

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

## Data that can be reached without a key (listed; no pixels read yet)
| Data | Where | Use |
|---|---|---|
| Canopy height, about 1 m, Meta/WRI v2 | `dataforgood-fb-data.s3.amazonaws.com/forests/v2/global/dinov3_global_chm_v2_ml3/chm/<10-digit quadkey>.tif` (v1: `forests/v1/alsgedi_global_v6_float/chm/`) | position and height of real trees |
| ESA WorldCover 10 m, 2021 | `esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N00E006_Map.tif` | bare, snow, shrub, crops, wetland |
| Copernicus 30 m elevation | `copernicus-dem-30m.s3.amazonaws.com` | mountains where Terrain Tiles only have SRTM |
| Koeppen-Geiger climate, about 3 km | PyPI `kgcpy` 1.1.8, `kgcpy/kmz_int_reshape.png` (450 KB; package BSD, data Rubel et al. 2016) | climate of a place, as an asset |

Still to check: licences and credits of each, how the TIFFs are compressed, v2 quality against v1.

## Plan
1. A small reader for tiled GeoTIFFs by range request with numpy and zlib only (no new package without asking VLAD).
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
