"""Portable loading, deterministic compilation, and exclusive bundle writes."""
from __future__ import annotations

import hashlib
import json
from importlib import resources
from pathlib import Path

from .compiler import SOURCE_MANIFEST_SHA256, compile_design, validate_suite


INPUT_FILES = (
    "designs.json", "asset_catalog.json", "source_manifest.json",
    "private_tasks.json", "public_tasks.json", "protocol_lock.json",
)
PROTOCOL_LOCK_SHA256 = "974c0825f4c08c8c5388f8edded771912e770d30d7a5115c7b1f895dc9f02d72"


def definitions_path(explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit)
    checkout = Path(__file__).resolve().parents[2] / "benchmark" / "definitions"
    if checkout.is_dir():
        return checkout
    return Path(str(resources.files("household_state_bench").joinpath("data")))


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_inputs(directory: str | Path | None = None) -> dict:
    root = definitions_path(directory)
    values = {name[:-5]: read_json(root / name) for name in INPUT_FILES}
    if file_sha256(root / "source_manifest.json") != SOURCE_MANIFEST_SHA256:
        raise ValueError("Pinned source manifest bytes differ from the supplied protocol")
    if file_sha256(root / "protocol_lock.json") != PROTOCOL_LOCK_SHA256:
        raise ValueError("Protocol lock bytes changed; this release does not authorize protocol mutations")
    return values


def compile_suite(directory: str | Path | None = None) -> tuple[list, list]:
    inputs = load_inputs(directory)
    sources = {row["case_id"]: row for row in inputs["source_manifest"]["scenarios"]}
    pairs = [
        compile_design(design, sources[str(design["id"])], inputs["asset_catalog"])
        for design in inputs["designs"]
    ]
    private = [pair[0] for pair in pairs]
    public = [pair[1] for pair in pairs]
    validate_suite(private, public)
    return private, public


def validate_definitions(directory: str | Path | None = None) -> dict:
    inputs = load_inputs(directory)
    private, public = compile_suite(directory)
    if private != inputs["private_tasks"] or public != inputs["public_tasks"]:
        raise ValueError("Checked-in task JSON does not match deterministic design compilation")
    report = validate_suite(private, public)
    report.update(
        stage="CPU_DESIGN_CONTRACTS",
        simulator_executed=False,
        models_executed=False,
        native_geometry_verified=False,
    )
    return report


def write_json(path: Path, value) -> None:
    # Exclusive writes preserve all previous authoring output and evidence.
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def build_bundle(output: str | Path, directory: str | Path | None = None) -> dict:
    """Build logical task files. Never creates native episodes or reserves seeds."""
    report = validate_definitions(directory)
    private, public = compile_suite(directory)
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=False)
    write_json(destination / "private_tasks.json", private)
    write_json(destination / "public_tasks.json", public)
    for task, view in zip(private, public):
        case = destination / "cases" / task["case_id"]
        case.mkdir(parents=True)
        write_json(case / "task_blueprint.json", task)
        write_json(case / "public.json", view)
    write_json(destination / "validation.json", report)
    manifest = {
        "format": "household-state-bench-blueprint-v1",
        "native_ready": False,
        "native_episodes_generated": 0,
        "seeds_reserved": False,
        "files": [
            {"path": path.relative_to(destination).as_posix(), "sha256": file_sha256(path)}
            for path in sorted(destination.rglob("*.json"))
        ],
    }
    write_json(destination / "manifest.json", manifest)
    return {**report, "status": "BLUEPRINT_BUILT", "output": str(destination.resolve())}


def inspect_case(case_id: str, directory: str | Path | None = None, private: bool = False) -> dict:
    # A public projection is a security boundary, even for an explicitly supplied
    # definitions directory. Reject edited snapshots and return compiler output
    # rather than trusting a checked-in public JSON blob after validation.
    validate_definitions(directory)
    private_tasks, public_tasks = compile_suite(directory)
    for case in private_tasks if private else public_tasks:
        if case["case_id"] == case_id:
            return case
    raise ValueError(f"Unknown case {case_id!r}; choose 9501, 9502, 9503, 9504, or 9505")


def require_native_ready(case_id: str, directory: str | Path | None = None) -> None:
    task = inspect_case(case_id, directory, private=True)
    if task["native_ready"] is not True:
        raise ValueError(
            f"Case {case_id} is a CPU design blueprint, not a native episode. "
            "New asset handles/poses, released support/nonoverlap, reach/grasp/release, "
            "bin fit/containment/carry, and a matched successful native reference remain pending. "
            "No simulator, model, or seed was started. See docs/runtime.md and docs/readiness.md."
        )
    # Deliberately do not dispatch to the old suite even if someone edits one flag.
    raise ValueError(
        "No revised native release is registered. A native_ready flag alone does not authorize execution."
    )

