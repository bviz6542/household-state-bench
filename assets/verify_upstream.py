"""Verify selected external payload bytes; never import a native/model runtime."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath


def verify(root: Path, manifest: Path) -> dict:
    root = root.resolve()
    inventory = json.loads(manifest.read_text(encoding="utf-8"))
    errors = []
    checked = 0
    for row in inventory["files"]:
        relative = PurePosixPath(row["path"])
        if relative.is_absolute() or ".." in relative.parts or "\\" in row["path"]:
            raise ValueError("Unsafe upstream inventory path")
        candidate = root.joinpath(*relative.parts).resolve()
        if not candidate.is_relative_to(root):
            errors.append({"path": row["path"], "error": "resolved outside handoff root"})
            continue
        if not candidate.is_file():
            errors.append({"path": row["path"], "error": "missing"})
            continue
        digest = hashlib.sha256()
        with candidate.open("rb") as stream:
            for chunk in iter(lambda: stream.read(2**20), b""):
                digest.update(chunk)
        if candidate.stat().st_size != row["size_bytes"] or digest.hexdigest() != row["sha256"]:
            errors.append({"path": row["path"], "error": "size or SHA256 differs"})
            continue
        checked += 1
    return {
        "status": "SELECTED_UPSTREAM_BYTES_PASS" if not errors else "SELECTED_UPSTREAM_BYTES_INCOMPLETE",
        "checked_files": checked,
        "declared_files": len(inventory["files"]),
        "errors": errors,
        "full_scene_dependency_closure_verified": False,
        "native_geometry_verified": False,
        "source_only": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", required=True, type=Path, help="Unpacked household-state-handoff directory")
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("upstream_files.json"))
    args = parser.parse_args()
    result = verify(args.handoff, args.manifest)
    print(json.dumps(result, indent=2))
    return int(bool(result["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
