"""Verify metadata inventory and optional externally installed payload bytes."""
from __future__ import annotations

from pathlib import Path, PurePosixPath

from .suite import file_sha256, read_json


def safe_path(root: Path, relative: str) -> Path:
    """A manifest is data; it cannot authorize escaping its selected root."""
    value = PurePosixPath(relative)
    if not relative or value.is_absolute() or ".." in value.parts or "\\" in relative or ":" in relative:
        raise ValueError(f"Unsafe manifest path: {relative!r}")
    base = root.resolve()
    path = (base / relative).resolve()
    if not path.is_relative_to(base):
        raise ValueError(f"Manifest path escapes root: {relative!r}")
    return path


def _verify_rows(rows: list, root: Path) -> list[dict]:
    checked = []
    seen = set()
    for row in rows:
        relative = row["path"]
        if relative in seen:
            raise ValueError(f"Duplicate inventory path: {relative}")
        seen.add(relative)
        path = safe_path(root, relative)
        if not path.is_file():
            raise ValueError(f"Missing payload or metadata file: {relative}")
        if path.stat().st_size != row["size_bytes"] or file_sha256(path) != row["sha256"]:
            raise ValueError(f"Size/SHA256 mismatch: {relative}")
        checked.append({"path": relative, "sha256": row["sha256"], "size_bytes": row["size_bytes"], "kind": row.get("kind", "metadata")})
    return checked


def verify_assets(manifest: str | Path, asset_root: str | Path | None = None) -> dict:
    path = Path(manifest)
    record = read_json(path)
    if record.get("schema_version") != 1:
        raise ValueError("Unsupported asset inventory schema_version")
    included = _verify_rows(record["files"], path.resolve().parent.parent)
    local_payload = [row for row in included if row["kind"] == "payload"]
    metadata = [row for row in included if row["kind"] != "payload"]
    if record.get("local_payload_included") is True and len(local_payload) != record.get("local_payload_file_count"):
        raise ValueError("Included local payload inventory count differs")
    external = record.get("external_files", [])
    # Validate path syntax even when bytes have not been installed.
    for row in external:
        safe_path(Path(asset_root or "."), row["path"])
    payload = _verify_rows(external, Path(asset_root)) if asset_root is not None else []
    local_verified = bool(local_payload) and record.get("local_payload_included") is True
    status = "INCLUDED_FILES_VERIFIED" if local_verified else "METADATA_ONLY"
    if asset_root is not None and external:
        status = "PAYLOAD_BYTES_VERIFIED"
    return {
        "status": status,
        "included_files_verified": len(included),
        "metadata_files_verified": len(metadata),
        "local_payload_files_verified": len(local_payload),
        "local_payload_bytes_verified": sum(row["size_bytes"] for row in local_payload),
        "local_payload_verified": local_verified,
        "external_files_declared": len(external),
        "payload_files_verified": len(payload),
        "external_payload_verified": asset_root is not None and bool(external),
        "upstream_dependencies_complete": record.get("upstream_dependencies_complete") is True,
        "native_fit_support_reach_or_inside_verified": False,
        "external_root": str(Path(asset_root).resolve()) if asset_root is not None else None,
    }
