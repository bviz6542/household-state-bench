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
    validate.add_argument("--legacy", action="store_true", help="Validate the preserved five-case final-state snapshot")
    build = sub.add_parser("build", help="Compile a fresh nonnative blueprint bundle")
    build.add_argument("--out", required=True, help="New output directory; existing directories are rejected")
    build.add_argument("--definitions")
    build.add_argument("--legacy", action="store_true", help="Explicitly export the preserved final-state snapshot, including superseded 9501")
    inspect = sub.add_parser("inspect", help="Print a task's public projection (private only on explicit request)")
    inspect.add_argument("case_id")
    inspect.add_argument("--private", action="store_true", help="AUTHOR ONLY: include hidden human priorities")
    inspect.add_argument("--definitions")
    inspect.add_argument("--legacy", action="store_true", help="Inspect the preserved final-state version of this case")
    run = sub.add_parser("run", help="Check native release readiness; current blueprints fail closed")
    run.add_argument("case_id")
    run.add_argument("--policy", choices=("reference", "qwen"), default="reference")
    run.add_argument("--definitions")
    run.add_argument("--legacy", action="store_true", help="Check readiness of the preserved final-state version")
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
            if args.definitions and not args.legacy:
                raise ValueError("Use --legacy with --definitions for the pinned final-state compiler")
            if args.legacy:
                result = validate_definitions(args.definitions)
                result['definition_scope'] = 'HISTORICAL_FINAL_STATE_SNAPSHOT_9501_SUPERSEDED'
            else:
                from .family_tasks import validate_current_tasks
                result = validate_current_tasks()
        elif args.command == "build":
            if not args.legacy:
                raise ValueError("The current four-bag 9501 has no workflow compiler yet. Use inspect 9501 for its declaration; build --legacy explicitly exports the preserved old final-state suite.")
            result = build_bundle(args.out, args.definitions)
            result['definition_scope'] = 'HISTORICAL_FINAL_STATE_SNAPSHOT_9501_SUPERSEDED'
        elif args.command == "inspect":
            if args.definitions and not args.legacy:
                raise ValueError("Use --legacy with --definitions for the pinned final-state compiler")
            if args.case_id == '9501' and not args.legacy:
                from .family_tasks import family_public_projection, load_family_definition, validate_family_definition
                if args.private:
                    result = load_family_definition()
                    validate_family_definition(result)
                else:
                    result = family_public_projection()
            else:
                result = inspect_case(args.case_id, args.definitions, private=args.private)
                result['definition_scope'] = ('HISTORICAL_FINAL_STATE_SNAPSHOT' if args.legacy
                                              else 'HISTORICAL_PENDING_USER_ALIGNMENT')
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
            if args.case_id == '9501' and not args.legacy:
                raise ValueError("Family reference source is available, but this declaration is not a native episode. Complete native reference validation and a reviewed model action adapter remain pending; no model or simulator was started.")
            require_native_ready(args.case_id, args.definitions)
            return 2
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (ValueError, KeyError, FileNotFoundError, FileExistsError, TypeError) as error:
        print(json.dumps({"status": "ERROR", "error": str(error)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
