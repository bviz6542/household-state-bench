"""Build original V2 rigid props on CPU, preserving existing source assets."""
import argparse
import json
from pathlib import Path
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument('--out',required=True)
    parser.add_argument('--inventory',default='assets/after_work_hygiene_v2.json')
    args=parser.parse_args();repo=Path(args.repo).resolve();sys.path.insert(0,str(repo/'src'))
    from household_state_bench.hygiene_v2_assets import build
    out=Path(args.out);out=out if out.is_absolute() else repo/out
    inventory=Path(args.inventory);inventory=inventory if inventory.is_absolute() else repo/inventory
    if not inventory.resolve().is_relative_to(repo) or inventory.exists():raise ValueError('Fresh task-owned inventory path required')
    result=build(repo,out,previews=True)
    inventory.parent.mkdir(parents=True,exist_ok=True)
    inventory.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    forbidden=[name for name in sys.modules if name in ('torch','habitat','habitat_sim','transformers')]
    if forbidden:raise RuntimeError('CPU authoring imported a forbidden runtime')
    report=dict(status='CPU_ASSETS_WRITTEN_AND_GLB_READBACK_CHECKED',generated_meshes=len(result['generated_assets']),new_task_movables=3,
        existing_movables_reused=6,garment_context_candidates=result['additional_visual_context_candidates'],fixture_context_candidates=result['new_fixture_context_candidates'],additional_reused_mirror_instances=len(result['reused_instance_bindings']),inventory=str(inventory),native_runs=0,model_runs=0,forbidden_modules_loaded=forbidden,
        preview_scope='Orthographic CPU triangle rendering of the written GLB, not Habitat',native_validation='PENDING',
        cup_distribution_rights='BLOCKED_PENDING_ORIGINAL_ASSET_SPECIFIC_TERMS_REVIEW')
    target=repo/'build/hygiene-v2/asset_implementation_report.json';target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report))


if __name__=='__main__':main()
