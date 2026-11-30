"""Small dependency-free command line for the versioned blueprint release."""
from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .assets import verify_assets
from .suite import build_bundle, inspect_case, require_native_ready, validate_definitions


def parser() -> argparse.ArgumentParser:
    command = argparse.ArgumentParser(prog="hsb", description=__doc__)
    command.add_argument("--version", action="version", version=__version__)
    sub = command.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate", help="Validate all five logical task definitions")
    validate.add_argument("--definitions", help="Alternative definitions folder (protocol pins still apply)")
    build = sub.add_parser("build", help="Compile a fresh nonnative blueprint bundle")
    build.add_argument("--out", required=True, help="New output directory; existing directories are rejected")
    build.add_argument("--definitions")
    inspect = sub.add_parser("inspect", help="Print a task's public projection (private only on explicit request)")
    inspect.add_argument("case_id")
    inspect.add_argument("--private", action="store_true", help="AUTHOR ONLY: include hidden human priorities")
    inspect.add_argument("--definitions")
    run = sub.add_parser("run", help="Check native release readiness; current blueprints fail closed")
    run.add_argument("case_id")
    run.add_argument("--policy", choices=("reference", "qwen"), default="reference")
    run.add_argument("--definitions")
    assets = sub.add_parser("assets", help="Verify asset metadata or installed external file bytes")
    asset_sub = assets.add_subparsers(dest="assets_command", required=True)
    verify = asset_sub.add_parser("verify", help="SHA256/size checks only, never a geometry test")
    verify.add_argument("--manifest", default="assets/manifest.json")
    verify.add_argument("--root", help="External payload root; omission checks metadata only")
    native = sub.add_parser("native", help="Source-only geometry authoring plans; no simulator is started")
    native_sub = native.add_subparsers(dest="native_command", required=True)
    plan = native_sub.add_parser("plan", help="Write a fresh unfrozen empty-scene geometry-survey draft")
    plan.add_argument("--case", default="9502", dest="case_id")
    plan.add_argument("--repo-root", default=".")
    plan.add_argument("--out", required=True)
    check = native_sub.add_parser("validate", help="Validate a draft/frozen plan and pinned local source bytes")
    check.add_argument("--repo-root", default=".")
    check.add_argument("--plan", required=True)
    return command


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        if args.command == "validate":
            result = validate_definitions(args.definitions)
        elif args.command == "build":
            result = build_bundle(args.out, args.definitions)
        elif args.command == "inspect":
            result = inspect_case(args.case_id, args.definitions, private=args.private)
        elif args.command == "assets":
            result = verify_assets(args.manifest, args.root)
        elif args.command == "native":
            from .native_authoring import validate_survey_plan, write_draft_plan
            if args.native_command == "plan":
                result = write_draft_plan(args.repo_root, args.out, args.case_id)
            else:
                from pathlib import Path
                from .suite import read_json
                result = validate_survey_plan(read_json(Path(args.plan)), args.repo_root)
        else:
            require_native_ready(args.case_id, args.definitions)
            return 2
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (ValueError, KeyError, FileNotFoundError, FileExistsError, TypeError) as error:
        print(json.dumps({"status": "ERROR", "error": str(error)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
