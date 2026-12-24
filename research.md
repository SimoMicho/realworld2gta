# Research: real-world places to playable GTA V maps

Written December 2026 for GTA V Legacy, single player. Labels used throughout:

- **Verified**: we ran it, read it in source code, or read it in the primary documentation.
- **Reported**: community posts or news. Plausible, not confirmed by us.
- **Unknown**: open question.

## 1. Summary

It is feasible to generate a GTA V map from public geodata with no manual Blender or CodeWalker work.
The recommended design is a pure Python pipeline that writes the game's binary files directly:

    place -> open map data -> cleaned model in metres -> generated geometry
          -> .ydr/.ybn/.ytd/.ytyp/.ymap (+ .ynd/.ynv) -> dlc.rpf -> mods folder

What we cannot get from data is what a place *looks* like. Footprints, streets and terrain are real;
facades, roofs, gardens and street clutter are plausible inventions guided by tags, region and seed.

## 2. Existing projects

| Project | What it does | Why it is not enough |
|---|---|---|
| Sollumz (Blender add-on) | Imports and exports most GTA V formats; 2.8+ writes binary files natively | A modelling tool. Placement, paths and navmesh are not covered by its docs |
| CodeWalker | World viewer and editor; navmesh generation panel, path node editing | Interactive. Its GUI is not a pipeline |
| cngil/gtav-mapagent | Generates .ymap placements from existing game props | No new geometry, no real geography |
| OpenMapTools (dexyfex) | Converts San Andreas and GTA IV maps | Old (2018), needs a source game map |
| iwatkot/maps4fs | Real-world places to Farming Simulator maps | Same idea, different engine: useful proof that the approach works |
| Buildify, Blosm | Procedural buildings and OSM import in Blender | Output is not game-ready |

We found no project that turns an arbitrary real place into GTA V geometry. (Absence of evidence: searches of
GitHub, the Cfx forum and GTA5-Mods, not proof.)

## 3. Geographic data

| Source | Use | Licence | Status |
|---|---|---|---|
| Overture Maps (S3 GeoParquet) | Buildings, roads, water, land use, street furniture | ODbL for the OSM-derived themes | **Verified**, used |
| AWS Terrain Tiles (terrarium PNG) | Elevation, worldwide | Mixed public sources, attribution required | **Verified**, used |
| Overpass API | Raw OSM tags | ODbL | Public instances discourage use as an app backend |
| Nominatim | Place search | ODbL | Max 1 request/s, identifying User-Agent, no autocomplete. Must be replaceable |
| Google 3D Tiles, Street View | Appearance | Terms forbid extraction and offline reuse | Rejected |

Overture is read with HTTP range requests on the parquet row groups that overlap the area, so no account, key or
server is needed. **Verified**: a 1.5 km square of Astoria, Oregon gives 1,046 road segments and 1,255 buildings.

Accuracy to expect:

- Building footprints: good in Europe, North America and Japan. Elsewhere many come from machine learning on
  imagery and are rougher.
- Heights: present for 1,053 of 1,255 buildings in Astoria; much sparser in other regions. We estimate the rest
  from type, area and neighbours.
- Terrain: roughly 10 m ground resolution in the US, about 30 m in most other places. Enough for hills, not kerbs. Everything
  finer (road camber, kerbs, building pads) is generated.
- Lane counts, widths, sidewalks, parking: patchy. Defaults per road class fill the gaps.

## 4. Generation approach

Options considered: photogrammetry (rejected: licence, mesh quality, collision), retrieving a library of finished
models (repetitive, licensing), neural generation (uncontrolled topology), and **rule-based procedural
generation** (chosen: clean topology, small files, deterministic, editable).

Determinism matters: each building is seeded from its own location, so a regenerated or larger map keeps the
same buildings.

Asset strategy: generated geometry for terrain, roads and buildings; the game's own props (trees, street lights,
hydrants, benches) placed by reference for vegetation and furniture. Referencing by name ships none of
Rockstar's files.

## 5. File formats

| File | Content | Written by us |
|---|---|---|
| .ydr | Drawable mesh, shaders, LODs | yes |
| .ytd | Textures (BC1/BC3 with mipmaps) | yes |
| .ybn | Collision (BVH of polygons with materials) | yes |
| .ytyp | Archetype definitions | yes |
| .ymap | Placements and streaming extents | yes |
| .ymf | Manifest linking .ymap to .ytyp | not needed, see section 8 |
| .ynd | Vehicle path nodes, 32x32 cells of 512 m | format supported |
| .ynv | Navigation mesh, 100x100 cells of 150 m | format supported |
| dlc.rpf | Archive plus content.xml and setup2.xml | yes |

**Verified** by reading CodeWalker's source: the navmesh grid runs from -6000 to 9000 and the path node grid from
-8192 to 8192 in x and y. Maps must sit inside both to have pedestrians and traffic, which leaves the sea around
San Andreas. We place maps to the east, centred on (6300, -1500).

Library: [fivefury](https://pypi.org/project/fivefury/) 0.5.1 (Unlicense) reads and writes all of the above.
Risks: young, single maintainer, and its page says new assets need checking in game. Fallback: Sollumz in headless
Blender for .ydr/.ybn, CodeWalker.Core for the rest.

## 6. Limits that shape the design

| Limit | Value | Response |
|---|---|---|
| Vertices per mesh | 65,535 | Split into 150 m tiles |
| Polygons per collision child | about 32,000 | Tiles split into several children |
| Links per path node | 31 | Never approached |
| Static collision pool | 16,000 files | One file per tile, not per building |
| Streaming memory | Shared with the base game | Shared texture dictionary, 256 px textures |

Practical area: 1.5 km square is comfortable (177,000 triangles, 8 MB). The sea east of the city has room for about
5 km. Larger areas need real LOD chains.

## 7. Living world

- **Traffic** needs .ynd cells with linked nodes, lane counts and flags. **Reported** to work for custom maps on the
  Cfx forum.
- **Pedestrians** need navmesh with sidewalk flags, plus population zones or scenario points. **Reported**: the
  largest single-player custom island (Gostown Paradise) ships without either, which suggests this is the hard
  part.
- Replacing cells that the base game does not use avoids conflicts with vanilla paths.

## 8. Installing

**Verified in game** on build 1.0.3889.0 with OpenIV.asi and Script Hook V: copy `update.rpf` into `mods/update/`, add the pack to
`dlclist.xml` inside that copy, and put the pack at `mods/update/x64/dlcpacks/<name>/dlc.rpf`. The original game files are
never changed, and deleting `mods` undoes everything.

What the game accepts, found by testing and by comparing with vanilla files:

- The pack must enable its files in `GROUP_UPDATE_STREAMING` as an `EXTRACONTENT_LEVEL_PACK`, like Rockstar's own
  `dt_additions` map patch. With `GROUP_STARTUP` the models load but never appear in the world.
- The .ytyp is requested through `DLC_ITYP_REQUEST`. A `_manifest.ymf` written by fivefury 0.5.1 crashes the game while loading.
- fivefury 0.5.1 texture dictionaries crash the game: textures straddle memory pages and strides are wrong. We
  write our own (`rw2gta/rsc.py`).
 Large packs may later need a larger `gameconfig.xml`.

## 9. What is and is not automated

- Automatic: data, terrain, roads, buildings, textures, collision, placement, packing, tests of all exported files.
- One-time manual setup: OpenIV and Script Hook V.
- Hard to automate well: bridges and tunnels with multiple levels, interiors, landmark buildings that people recognise.

## 10. Risks

1. **Legal.** Map data must be credited (ODbL). News reports of Rockstar's September 2026 mod guidelines say mods must be
   non-commercial and list real-world locations among protected elements not to be used. **We could not read the official
   page.** Treat maps as personal, do not sell them, never copy real brands, and read the guidelines before publishing any map.
2. **Never go online with mods installed.** It can get an account banned.
3. **Game updates** replace `update.rpf`; the copy in `mods` must be refreshed.
4. **Data gaps** make some places look generic.
5. **Library risk**, see section 5.

## 11. Plan

1. Prototype: one real place, solid to walk on, visible in game.
2. Better ground: intersections, markings, water, bridges, building pads.
3. Better buildings: facade modules, roof detail, regional styles, LODs.
4. Living world: traffic, pedestrians, vegetation, furniture.
5. App: search, map picker, preview, regenerate, one-click install.
6. Tests on places unlike each other: dense city, suburb, village, hills, coast.

## 12. Measured in the original game files (December 2026)

Read with `devtools/vanilla`; these numbers are what the generator imitates.

- **Vertex colours**, mean: buildings about R 0.6, G 0.08, B 0.45; terrain R about 0.85. R is sky light, G indoor light.
- **Tangents** run along dP/du; `cross(N, T) * w` points to -dP/dv, so green in a normal map points up.
- **Shader registers** of `default`, `normal`, `spec`, `decal` and `normal_spec` count up from 160. `water_poolenv` has
  197, 153, 152, 151, 149.
- **Grass** sits in `*_grass_0.ymap` files as batches of fewer than 1024 plants, about 0.8 per square metre. Models such as
  `urbangrngrass_01` (lod 50, fade 15), `urbangrnfrnds_01`, `proc_grasses01` and `urbanweeds01` are always loaded. One
  plant has 16 bytes: position 3 x u16 in the batch's box, normal 2, colour 3, scale, shade, padding 3. The usual tint is
  about (98, 105, 76).
- **Ped density** on navmesh polygons: 1 in suburbs, 1 to 3 downtown, 0 on roads.

## Sources

- Overture: https://docs.overturemaps.org , licence notes: https://docs.overturemaps.org/attribution/
- Terrain Tiles: https://registry.opendata.aws/terrain-tiles/ and https://github.com/tilezen/joerd
- Nominatim policy: https://operations.osmfoundation.org/policies/nominatim/
- CodeWalker source: https://github.com/dexyfex/CodeWalker
- Sollumz: https://github.com/Sollumz/Sollumz
- fivefury: https://pypi.org/project/fivefury/
- mapagent: https://github.com/cngil/gtav-mapagent , maps4fs: https://github.com/iwatkot/maps4fs
