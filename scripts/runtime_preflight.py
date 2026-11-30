#!/usr/bin/env python3
"""Inspect pinned runtime sources and optional external data without importing them.

This command never constructs a simulator, loads a model, starts a subprocess,
installs dependencies or assigns an episode seed. A successful check is a file
integrity check, not a native-readiness certificate for the refined task suite.
"""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath


REPO = Path(__file__).resolve().parents[1]
VENDOR = REPO / "vendor" / "household_state"
ARCHIVE_SHA256 = "f8f9877ace6e6796931c8d6666ee1b0e5b95d473d01b567a9cd839f3e01886a8"
EXTERNAL_REQUIREMENTS = (
    "HANDOFF_MANIFEST.json",
    "scenarios/household-state/manifest.json",
    "scenarios/household-state/public.json",
    "scenarios/household-state/episodes.json.gz",
    "scenarios/household-hard/birdview/projection.json",
    "data/hri/provenance.json",
    "data/hri/train_2k.json.gz",
    "data/hri/data/hssd-partnr-ci/hssd-hab-partnr.scene_dataset_config.json",
    "data/hri-household-state/assets/manifest.json",
    "data/hri-household-state/metadata",
    "data/robots/hab_spot_arm",
    "data/humanoids/female_0",
    "assets/fonts/NotoSansKR-Regular.otf",
)


def sha256(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def relative_path(value):
    """Reject absolute, drive, Windows-separator and traversal paths."""
    if not isinstance(value, str) or "\\" in value or ":" in value:
        raise ValueError("Invalid relative manifest path")
    path = PurePosixPath(value)
    if not value or path.is_absolute() or any(p in ("", ".", "..") for p in value.split("/")):
        raise ValueError("Invalid relative manifest path")
    return path


def inspect_vendor(root=VENDOR):
    root = Path(root)
    manifest = json.loads((root / "SOURCE_MANIFEST.json").read_text(encoding="utf-8"))
    if manifest.get("source_archive_sha256") != ARCHIVE_SHA256:
        raise ValueError("Unexpected upstream archive identity")
    rows, seen, failures = manifest["files"], set(), []
    if manifest.get("selected_file_count") != len(rows):
        raise ValueError("Selected-file count mismatch")
    for row in rows:
        relative = relative_path(row["path"])
        if str(relative) in seen:
            raise ValueError("Duplicate manifest path")
        seen.add(str(relative))
        path = root.joinpath(*relative.parts)
        if path.is_symlink() or not path.is_file():
            failures.append({"path": str(relative), "reason": "missing_or_symlink"})
        elif path.stat().st_size != row["bytes"] or sha256(path) != row["sha256"]:
            failures.append({"path": str(relative), "reason": "content_mismatch"})
    return {"status": "SOURCE_INTEGRITY_PASS" if not failures else "SOURCE_INTEGRITY_FAIL",
            "files_checked": len(rows), "bytes_declared": sum(r["bytes"] for r in rows),
            "failures": failures, "source_archive_sha256": ARCHIVE_SHA256}


def inspect_external(root):
    """Check the named external snapshot only; do not recurse into installed code."""
    root = Path(root)
    checks = [{"path": rel, "exists": (root / rel).exists()} for rel in EXTERNAL_REQUIREMENTS]
    matches = None
    source_manifest = root / "HANDOFF_MANIFEST.json"
    if source_manifest.is_file():
        pinned = json.loads((VENDOR / "SOURCE_MANIFEST.json").read_text(encoding="utf-8"))
        matches = sha256(source_manifest) == pinned["source_manifest_sha256"]
    return {"status": "EXTERNAL_PATHS_PRESENT" if all(r["exists"] for r in checks) and matches
            else "EXTERNAL_INPUTS_MISSING_OR_DIFFERENT", "checks": checks,
            "handoff_manifest_matches": matches,
            "scope": "Named paths and exact upstream manifest bytes only; dependency closure, environment versions, simulator initialization and new geometry are untested."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoff-root", type=Path,
                        help="Optional existing full handoff root; never modified")
    parser.add_argument("--json-out", type=Path, help="Optional NEW report file (refuses overwrite)")
    args = parser.parse_args(argv)
    try:
        report = {"schema_version": 1, "vendor": inspect_vendor(),
                  "new_suite_native_ready": False,
                  "native_gate": "PENDING_NEW_GEOMETRY_EPISODES_REFERENCE_AND_PAIRING",
                  "executed": {"subprocesses": 0, "simulators": 0, "model_loads": 0,
                               "inference": 0, "training": 0}}
        if args.handoff_root:
            report["external"] = inspect_external(args.handoff_root)
        text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            with args.json_out.open("x", encoding="utf-8") as stream:
                stream.write(text)
        print(text, end="")
        failed = report["vendor"]["failures"] or ("external" in report and
                 report["external"]["status"] != "EXTERNAL_PATHS_PRESENT")
        return 1 if failed else 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, "Runtime source preflight failed: " + str(error) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
