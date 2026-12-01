"""Separate four-query PROBE_ONLY crop controller; CPU-safe import.

The original reviewed runtime/flock/server/response/cleanup group is called
unchanged on port 8851. No original module globals are replaced. New crop input
and reference gates fail before model launch. No native worker/seed is used.
"""
import argparse
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
CASE_IDS = ['case01', 'case02', 'case03', 'case04']
SOURCE_FILES = {
    'scripts/run_dinner_surface_crop_probe.py', 'scripts/run_dinner_surface_probe.py',
    'scripts/run_dinner_qwen_pilot.py', 'scripts/run_family_qwen_pilot.py', 'scripts/serve_family_qwen.py',
    'scripts/verify_dinner_surface_crop_processor.py', 'scripts/verify_dinner_composite_processor.py',
    'src/household_state_bench/__init__.py',
    'src/household_state_bench/dinner_surface_crop_probe.py', 'src/household_state_bench/dinner_stove_crop.py',
    'src/household_state_bench/dinner_surface_probe.py', 'src/household_state_bench/dinner_qwen_policy.py',
    'src/household_state_bench/family_qwen_policy.py',
}
GENERATION = dict(temperature=0, top_p=1, repetition_penalty=1, enable_thinking=False, max_tokens=32,
                  exact_image_count=3, required_image_groups=3, queries_per_case=1, retries=0, output_repairs=0)


def require(ok, message):
    if not ok: raise RuntimeError(message)


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pin(path, expected):
    require(isinstance(expected, str) and len(expected) == 64 and all(c in '0123456789abcdef' for c in expected), 'Actual lowercase SHA256 required')
    path = Path(path).resolve()
    require(path.is_file() and sha(path) == expected, 'Frozen crop file changed: '+str(path))
    return path


def load_shared(repo=ROOT):
    spec = importlib.util.spec_from_file_location('unchanged_surface_crop_runtime_helpers', Path(repo)/'scripts/run_dinner_surface_probe.py')
    shared = importlib.util.module_from_spec(spec); spec.loader.exec_module(shared)
    return shared


def source_gate(repo, pins):
    repo = Path(repo).resolve()
    require(isinstance(pins, dict) and SOURCE_FILES <= set(pins), 'Full crop/old runtime/verifier source closure required')
    for name, expected in pins.items():
        require(isinstance(name, str) and '\\' not in name and not Path(name).is_absolute() and '..' not in Path(name).parts,
                'Contained source paths required')
        path = (repo/name).resolve()
        require(path.is_relative_to(repo) and path.suffix in ('.py', '.json') and path.is_file()
                and path.stat().st_size <= 16*1024**2, 'Small contained crop source closure only')
        pin(path, expected)


def prepare_inputs(config, probe, helper, repo=ROOT, shared=None):
    """CPU-only preflight of immutable crop plan, NEW annotations and packets."""
    repo = Path(repo).resolve(); shared = shared or load_shared()
    plan_path = pin(config['plan'], config['plan_sha256']); plan = read(plan_path)
    require(plan.get('schema') == 'dinner_surface_crop_probe_plan_v1'
            and plan.get('status') == 'PROSPECTIVE_NOT_RUN_REQUIRES_PROBE_ONLY_RUNNER'
            and plan.get('question') == probe.PHYSICAL_QUESTION and plan.get('max_tokens') == 32
            and plan.get('generation') == GENERATION
            and all(plan.get(k) == 0 for k in ('model_requests_sent', 'task_trials_added', 'native_rollouts_added', 'native_seed_claims', 'training_steps')),
            'Exact prospective PROBE_ONLY crop plan required')
    require(plan.get('model') == dict(repo_id=helper.MODEL, revision=helper.REVISION, served_model=probe.SERVED_MODEL), 'Pinned checkpoint changed')
    previous_path = pin(config['previous_plan'], plan['previous_plan_sha256']); previous = read(previous_path)
    previous_annotations = pin(config['previous_annotations'], plan['previous_annotations_sha256'])
    require(previous.get('schema') == 'dinner_surface_probe_plan_v1'
            and previous.get('question') == plan['question'] and previous.get('model') == plan['model']
            and previous.get('generation') == plan['generation'], 'Original question/model/decoding changed')
    ap = pin(config['annotations'], config['annotations_sha256']); annotations = read(ap)
    require(annotations.get('schema') == 'dinner_surface_crop_probe_annotations_v1'
            and annotations.get('status') == 'FROZEN_BEFORE_QUERY' and annotations.get('model_requests') == 0
            and annotations.get('plan_sha256') == config['plan_sha256'], 'NEW frozen crop annotations required')
    cases, refs, prior = plan.get('cases', []), annotations.get('cases', []), previous.get('cases', [])
    require(all(len(rows) == 4 and [r.get('case_id') for r in rows] == CASE_IDS for rows in (cases, refs, prior)), 'Exactly four fixed anonymous cases required')
    frozen = {str(p):sha(p) for p in (plan_path, ap, previous_path, previous_annotations)}; prepared = []
    for case, ref, original in zip(cases, refs, prior):
        require(case['original_sample_dir'] == original['sample_dir']
                and case['original_metadata_sha256'] == original['metadata_sha256']
                and case['original_image_sha256'] == original['image_sha256']
                and case['assistant_reference'] == original['assistant_reference'], 'Crop case differs from the original paired case')
        source = Path(case['sample_dir']); source = (source if source.is_absolute() else repo/source).resolve()
        require(source.is_relative_to(repo/'outputs'), 'Crop packet must be contained under outputs')
        metadata = pin(source/'metadata.json', case['metadata_sha256'])
        payload, binding = probe.build_probe_request(source)
        require(binding['metadata_sha256'] == sha(metadata)
                and binding['original_metadata_sha256'] == case['original_metadata_sha256']
                and binding['original_image_sha256'] == case['original_image_sha256'], 'Original/derived metadata binding mismatch')
        images = shared.payload_images(payload); hashes = [r['sha256'] for r in images]
        require(hashes == case['image_sha256'] == ref.get('image_sha256')
                and ref.get('metadata_sha256') == case['metadata_sha256'], 'Crop plan/NEW annotation/PNG SHA mismatch')
        require(type(ref.get('scorable')) is bool and ref['scorable'] == case['assistant_reference']['scorable']
                and ref.get('reference') == case['assistant_reference']['reference']
                and ref['reference'] in probe.SURFACE_LABELS, 'Frozen original assistant reference changed')
        for path, expected in binding['source_files'].items():
            pinned = pin(path, expected); require(pinned.is_relative_to(source), 'Packet source escapes its directory')
            frozen[str(pinned)] = expected
        prepared.append(dict(case_id=case['case_id'], payload=payload, images=images, input_binding=binding))
    return dict(prepared=prepared, frozen=frozen, probe_only=True, native_rollouts_added=0)


def processor_gate(config, inputs):
    """Root's separate direct-view review receipt, not a rewritten raw report."""
    path = pin(config['processor_preview'], config['processor_preview_sha256']); receipt = read(path)
    require(receipt.get('schema') == 'dinner_surface_crop_processor_qa_v1' and receipt.get('status') == 'PASS'
            and receipt.get('plan_sha256') == config['plan_sha256'] and receipt.get('model_requests') == 0
            and receipt.get('weights_loaded') is False, 'Root frozen crop processor/direct-view review PASS required')
    cases = receipt.get('cases', [])
    require(len(cases) == 4 and [r.get('case_id') for r in cases] == CASE_IDS, 'Four processor review cases required')
    for row, prepared in zip(cases, inputs['prepared']):
        require(row.get('input_image_sha256') == [r['sha256'] for r in prepared['images']]
                and row.get('image_groups') == 3, 'Processor review does not bind the three derived images')
    require(receipt.get('verifier_source_sha256') == config['source_pins']['scripts/verify_dinner_surface_crop_processor.py'],
            'Actual processor verifier source changed')
    require(receipt.get('inverse_helper_source_sha256') == config['source_pins']['scripts/verify_dinner_composite_processor.py'],
            'Actual processor inverse helper source changed')
    frozen = {str(path):sha(path)}
    raw = pin(config['processor_raw_report'], config['processor_raw_report_sha256']); report = read(raw)
    require(sha(raw) == receipt.get('raw_processor_report_sha256'), 'Raw processor report/review binding differs')
    require(report.get('schema') == 'dinner_surface_crop_actual_processor_qa_v1'
            and report.get('status') == 'PIXELS_EXPORTED_REVIEW_PENDING'
            and report.get('plan_sha256') == config['plan_sha256'] and report.get('model_requests') == 0
            and report.get('model_weights_loaded') is False and report.get('training_steps') == 0
            and report.get('native_rollouts') == 0 and report.get('processor_class') == receipt.get('processor_class') == 'Qwen2VLImageProcessor'
            and report.get('processor_source_sha256') == receipt.get('processor_source_sha256')
            and isinstance(report.get('processor_source_sha256'), str) and len(report['processor_source_sha256']) == 64
            and [report.get(k) for k in ('patch_size', 'temporal_patch_size', 'merge_size', 'min_pixels', 'max_pixels')]
            == [16, 2, 2, 65536, 1048576], 'Actual raw CPU processor report/class/plan differs from review')
    samples = report.get('samples', [])
    require(len(samples) == 4 and [r.get('case_id') for r in samples] == CASE_IDS, 'Four actual raw processor samples required')
    for sample, prepared in zip(samples, inputs['prepared']):
        require(sample.get('metadata_sha256') == prepared['input_binding']['metadata_sha256']
                and sample.get('probe_only') is True and sample.get('task_trial') is False,
                'Raw processor metadata/condition differs')
        images = sample.get('images', [])
        require(len(images) == 3 and [r.get('view') for r in images] == ['bird', 'human', 'robot'], 'Three raw processor image groups required')
        for image, wire in zip(images, prepared['images']):
            grid = image.get('image_grid_thw', [])
            require(image.get('input_sha256') == wire['sha256'] and image.get('input_size') == wire['size']
                    and len(grid) == 3 and all(type(v) is int and v > 0 for v in grid)
                    and image.get('actual_processed_size') == [grid[2]*16, grid[1]*16],
                    'Raw processor three-image SHA/size/grid differs')
            preview = Path(image.get('preview_path', ''))
            require(not preview.is_absolute() and '..' not in preview.parts, 'Contained processor preview path required')
            preview = pin(raw.parent/preview, image['preview_sha256'])
            require(preview.is_relative_to(raw.parent), 'Processor preview escapes report directory')
            frozen[str(preview)] = sha(preview)
    frozen[str(raw)] = sha(raw)
    return frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args(); config = read(args.config)
    require(os.name == 'posix' and config.get('schema') == 'dinner_surface_crop_probe_run_config_v1', 'Explicit Linux crop-probe config required')
    source_gate(ROOT, config['source_pins']); shared = load_shared()
    shared.pin(config['base_config'], config['base_config_sha256']); base = shared.read(config['base_config'])
    dinner, helper, _ = shared.load_helpers()
    sys.path.insert(0, str(ROOT/'src')); probe = importlib.import_module('household_state_bench.dinner_surface_crop_probe')
    require(ROOT == helper.BASE == Path(base['repo']).resolve() and base['runtime_mode'] == 'existing_cpu_verified'
            and base['model_python'] == helper.EXISTING_PYTHON, 'Authorized existing Pro6000 model runtime only')
    for key, limit in (('readiness_timeout_seconds', 7200), ('server_startup_timeout_seconds', 1200), ('query_timeout_seconds', 600)):
        require(type(config.get(key)) in (int, float) and 0 < config[key] <= limit, 'Bounded timeout required: '+key)
    require(isinstance(config.get('tag'), str) and config['tag'].startswith('dinner_surface_crop_probe_') and len(config['tag']) <= 100,
            'Unique crop-only group tag required')
    out = Path(config['output']).resolve()
    require(out.is_relative_to(helper.BASE/'outputs') and out.name.startswith('dinner_surface_crop_probe_') and not out.exists(),
            'Fresh distinct crop-probe output required')
    inputs = prepare_inputs(config, probe, helper, shared=shared)
    inputs['frozen'].update(processor_gate(config, inputs))
    out.mkdir(parents=True, exist_ok=False); shared.write_new(out/'controller_config.json', config)
    binding = out/'crop_probe_execution_binding.json'
    shared.write_new(binding, dict(schema='dinner_surface_crop_execution_binding_v1', probe_only=True,
        plan_sha256=config['plan_sha256'], annotations_sha256=config['annotations_sha256'], physical_query_count=4,
        native_rollouts=0, task_trials=0, seed_claims=0, training_steps=0, runtime_helper='UNCHANGED_ORIGINAL_SURFACE_GROUP_PORT_8851'))
    inputs['frozen'][str(binding)] = sha(binding)
    try:
        runtime, download = read(base['runtime_verification']), read(base['download_verification'])
        require(download.get('status') == 'DOWNLOAD_VERIFIED', 'Existing complete checkpoint required; no download')
        require(helper.existing_runtime_gate(base, runtime) == base['model_python'], 'Reviewed runtime changed')
        require(helper.bridge_download(base, download, runtime, out) == base['model_python'], 'Existing checkpoint/runtime bridge changed')
        shared.run_group(config, base, inputs, out, dinner, helper, probe)
    except BaseException as error:
        if not (out/'summary.json').exists():
            shared.write_new(out/'summary.json', dict(status='INFRASTRUCTURE_ERROR', error=repr(error), observation_queries=0,
                task_trials=0, native_seed_claims=0, training_steps=0, optimizer_steps=0, probe_only=True))
        raise


if __name__ == '__main__': main()
