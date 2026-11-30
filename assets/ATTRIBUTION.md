# Selected model sources and terms

This directory includes selected existing model payloads under `payloads/`.
Geometry, object configuration, texture and preview bytes are preserved from
the completed local asset collection. New portable source records are
projections of that collection: local machine paths and acquisition counters
were removed; the original source-record SHA256 is retained.

| Selected collection | Source and terms | Preparation |
| --- | --- | --- |
| Backpack, lunch cooler, conditioner, cleanser, moisturizer, crayons, handheld game | Google Scanned Objects / GoogleResearch on Gazebo Fuel; copyright 2020 Google LLC; [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | OBJ/material/texture sources converted to self-contained GLB with Z-up to Y-up rotation; no resize or recentering. Per-model original URLs, version 1 archive identifiers and hashes are in `sources/travel_packing_assets_v1/`. |
| Rolling suitcase, toiletry pouch | Innerscene original models; [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | Original GLB bytes and embedded copyright notices preserved. |
| Closed laptop, monitor, keyboard, mouse, USB dock | Innerscene original models; [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | Original-scale rigid models; no lid, button, wiring or electrical simulation. Exact file-token URLs and source hashes are recorded. |
| USB-A to USB-C cable | Grab3D; CC0 declaration recorded in `sources/home_workspace_assets_v2/usb_cable.json` | Static rigid mesh, not a deformable cable or laptop power adapter. |
| Ruby Ring dinner plate | Google Scanned Objects via official `ai-habitat/OVMM_objects`, revision `e69d754e7256f6f906a5d553f79ad38edc37e462`; CC BY 4.0 source family | Original OBJ/MTL/texture/collision/configuration bytes retained. |
| `Bread_5`, `Spoon_1` | AI2-THOR-derived assets distributed through the same pinned OVMM collection | Exact source Git/LFS identifiers are recorded. The collected per-file records did not contain a separate license declaration; consult the original collection and AI2-THOR terms before redistribution. This repository does not assign its code license to these files. |

Source URLs and saved license declarations are in `sources/`. Product names,
brands and logos remain those of their respective owners. No endorsement is
implied. The unchanged source house, other ordinary objects and three open-bin
template variants are external; their terms remain those of the original
handoff and underlying datasets.

`manifest.json` hashes the included payload and portable metadata bytes. It
does not certify reachability, collisions, successful packing or benchmark
performance. `upstream_files.json` is a selected file inventory, not a complete
scene dependency manifest.

## Family travel packing v2 resource selection

`family_travel_packing_v2.json` restores the original four-bag, twelve-content selection. Nine exact mesh/config pairs reuse the existing travel payloads; seven missing pairs are copied without resizing. The 14 Google Scanned Objects models (including the reading book, hat, hand towel, single sneaker, snack cup and two chocolate products) retain Copyright 2020 Google LLC and CC BY 4.0 attribution. The suitcase and toiletry pouch retain their original Innerscene CC0 declarations.

All sixteen portable source records in `sources/family_travel_packing_v2/` retain original-record SHA256, upstream URLs and license metadata. Saved GSO license metadata, the two Innerscene source pages and the original attribution notice accompany them in `evidence/`. No bag opening, interior geometry, seated human motion or four-bag native task validation is established by including these resources.

## Static context for the family scripted reference

`family_reference_context_v1.json` adds two existing Innerscene CC0 models: the LINEA 140 walnut desk as a finished-bag support (`ready_table`) and the mesh task chair (`packing_chair`). Exact original-scale mesh and candidate configuration bytes are preserved. Original source URLs, CC0/copyright declarations, record hashes and saved source pages are in `sources/family_reference_context_v1/`. These are two static context props, outside the sixteen movable family task items. Their new family-scene placement, COM frame, supports and seated-body fit remain native-untested.


## Additional workflow resources

Home exercise retains the original2.2m procedural barbell, yoga block and flat mat (CC0 geometry), with unchanged authored positional motion under its separately recorded project-internal provenance. Geometry CC0 does not relicense motion. The existing GSO hand towel remains CC-BY4.0.

After-work hygiene adds nine original CC0 rigid tool/fixture meshes. The existing towel and external HSSD rinse-cup render/config/collision keep their original asset-specific terms; cup binaries are not republished here. Workspace adds the original CC0 open laptop and reuses existing device/desk/chair bytes. Per-resource source hashes, scale and rights records are in assets/home_exercise_v1.json, assets/after_work_hygiene_v1.json and assets/workspace_relocation_v2.json. No native fit or physical-contact claim follows from these licenses.
