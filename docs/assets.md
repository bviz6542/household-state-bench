# Assets and provenance

The repository contains **56 selected model/configuration/texture/preview
files (77,575,522 bytes)** under `assets/payloads/`, with per-file SHA256 and size
in `assets/manifest.json`. A fresh clone includes these bytes directly. No
model weights or complete house dataset are included.

```sh
hsb assets verify
```

This checks the included bytes, not Habitat placement. Source/model terms are
in [assets/ATTRIBUTION.md](../assets/ATTRIBUTION.md). Portable source records
retain original source-record hashes and omit local acquisition paths.

The other mappings are:

| File | Meaning |
| --- | --- |
| `assets/catalog.json` | Logical object aliases and their asset-binding IDs. Multiple plate/spoon instances intentionally share a template. |
| `assets/bindings.json` | Selected templates/render files and external unchanged asset references; all refined-suite native validation flags remain false. |
| `assets/bin_profiles.json` | Exact original wide/compact open-bin profiles. The guest case uses `HriStateBlueBinSmall`; the other blue bins use the wide profile. |
| `assets/upstream_files.json` | 60 selected external regular-file receipts for unchanged ordinary templates/render/collision data and open bins. Original manifest symlink chains were resolved to archive-relative payload paths. |

For a separately unpacked complete original handoff:

```sh
python assets/verify_upstream.py --handoff /path/to/household-state-handoff
```

That optional source-only check verifies selected external bytes. The full
scene, articulated objects, navmesh, metadata, environment and transitive
runtime closure still need the original handoff; these 60 receipts alone do
not install it. See [runtime setup](runtime.md).

The four travel bags are distinct **closed rigid props**, never hidden-content
containers. Only the two real open bins are PACK targets. All ten ordinary
objects, including a closed bag, remain public PACK candidates for either bin;
the native geometric fit check may reject a candidate. No object-specific
action mask supplies the answer.

The workspace uses actual laptop/monitor/keyboard/mouse/dock meshes. Its laptop
is a static closed model; the cable is a rigid USB data-cable model. The new
protocol neither changes appearance IDs to imply work nor requires electronic
installation or typing. The dinner uses two plate instances and two spoon
instances, not renamed unrelated props.

No dimensions were changed to force a fit. Before native release, author and
check instance handles, COM/collision frames, initial/final support, released
non-overlap, oracle reach/grasp/release, real `is_inside` and carried-bin
contents. The existing asset or prototype success receipts cannot substitute
for those checks in this refined suite.
