"""Record/verify actual native asset bytes without changing benchmark sources."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
ASSETS=ROOT/"data/hri-household-state/assets"
METADATA=ROOT/"data/hri-household-state/metadata"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inventory():
    manifest=json.loads((ASSETS/"manifest.json").read_bytes())
    files={ASSETS/"manifest.json"}
    bins=[]
    for row in manifest["state_bin_assets"]:
        config=ASSETS/"files"/manifest["template_config_paths"][row["asset_id"]+".object_config.json"]
        attributes=json.loads(config.read_bytes())
        mesh=config.parent/attributes["render_asset"]
        assert digest(config)==row["config_sha256"], f"Bin config differs from manifest: {config}"
        assert digest(mesh)==row["mesh_sha256"], f"Bin mesh differs from manifest: {mesh}"
        assert attributes["join_collision_meshes"] is False and attributes["COM"]==[0,0,0]
        bins.append(dict(asset_id=row["asset_id"],mesh_sha256=digest(mesh),config_sha256=digest(config),
                         declared_dimensions=row["dimensions"],matches_embedded_provenance=True))
    for relative in manifest["template_config_paths"].values():
        config=ASSETS/"files"/relative
        attributes=json.loads(config.read_bytes())
        files.add(config)
        for key in ("render_asset","collision_asset"):
            path=config.parent/attributes[key]
            assert path.is_file(), str(path)
            files.add(path)
    files.update(p for p in METADATA.iterdir() if p.is_file())
    hashes={str(p.relative_to(ROOT)):digest(p) for p in sorted(files)}
    return dict(actual_file_sha256=hashes,procedural_bins=bins,
                scope="All registered rigid-object configs and their render/collision files, procedural bins, and copied metadata. Existing house/robot dependencies and external texture dependencies are not newly locked by this supplemental audit.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit",type=Path)
    parser.add_argument("--record",action="store_true")
    args=parser.parse_args()
    current=inventory()
    if args.record:
        if args.audit.exists():
            previous=json.loads(args.audit.read_bytes())
            assert previous["inventory"]==current, "Existing asset inventory differs; do not overwrite evidence"
        else:
            args.audit.parent.mkdir(parents=True,exist_ok=True)
            args.audit.write_text(json.dumps(dict(recorded_at_utc=datetime.now(timezone.utc).isoformat(),
                status="verified",checker_sha256=digest(__file__),inventory=current),ensure_ascii=False,indent=2)+"\n")
    else:
        previous=json.loads(args.audit.read_bytes())
        assert previous["checker_sha256"]==digest(__file__), "Checker changed since inventory record"
        assert previous["inventory"]==current, "Actual native asset/metadata bytes changed since inventory record"
    print(f"Verified {len(current['actual_file_sha256'])} actual files and {len(current['procedural_bins'])} procedural-bin provenance records.")


if __name__=="__main__":
    main()
