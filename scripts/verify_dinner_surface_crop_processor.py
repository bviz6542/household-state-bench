"""CPU-only previews from the exact pinned processor, for four crop probes.

Loads no model weights, starts no simulator, sends no requests and uses no GPU.
The patch inverse comes from the already reviewed original processor QA helper.
"""
import argparse
import hashlib
import inspect
import json
from pathlib import Path

from verify_dinner_composite_processor import unpatch_first_image


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-root', required=True)
    parser.add_argument('--samples', required=True)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise ValueError('Fresh CPU QA output required')
    plan_path = Path(args.plan)
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    if (plan.get('schema') != 'dinner_surface_crop_probe_plan_v1'
            or [case['case_id'] for case in plan['cases']] != ['case01', 'case02', 'case03', 'case04']):
        raise ValueError('Exactly four prospective crop cases required')
    from PIL import Image
    from transformers import AutoProcessor
    import numpy as np
    processor = AutoProcessor.from_pretrained(args.model_root, local_files_only=True,
                                             min_pixels=65536, max_pixels=1048576)
    ip = processor.image_processor
    if type(ip).__name__ != 'Qwen2VLImageProcessor':
        raise RuntimeError('Review new processor layout before decoding')
    source = Path(inspect.getfile(type(ip)))
    out.mkdir(parents=True, exist_ok=False)
    report = dict(schema='dinner_surface_crop_actual_processor_qa_v1',
                  status='PIXELS_EXPORTED_REVIEW_PENDING', model_requests=0,
                  model_weights_loaded=False, training_steps=0, native_rollouts=0,
                  processor_class=type(ip).__name__, processor_source_sha256=sha(source),
                  model_root=str(Path(args.model_root).resolve()), plan_sha256=sha(plan_path),
                  min_pixels=65536, max_pixels=1048576, patch_size=ip.patch_size,
                  temporal_patch_size=ip.temporal_patch_size, merge_size=ip.merge_size,
                  image_mean=list(ip.image_mean), image_std=list(ip.image_std), samples=[])
    for case in plan['cases']:
        sample = Path(args.samples) / case['case_id']
        paths = [sample/name for name in ('model_bird.png', 'human.png', 'robot.png')]
        if ([sha(path) for path in paths] != case['image_sha256']
                or sha(sample/'metadata.json') != case['metadata_sha256']):
            raise ValueError('Frozen crop sample bytes changed')
        images = [Image.open(path).convert('RGB') for path in paths]
        encoded = ip(images=images, return_tensors='pt', device='cpu')
        values, grids = encoded['pixel_values'], encoded['image_grid_thw']
        if values.device.type != 'cpu' or len(grids) != 3:
            raise RuntimeError('Exactly three CPU image groups required')
        offset, rows = 0, []
        for view, path, grid in zip(('bird', 'human', 'robot'), paths, grids.tolist()):
            count = int(grid[0]*grid[1]*grid[2])
            pixels = unpatch_first_image(values[offset:offset+count], grid,
                patch_size=ip.patch_size, temporal_patch_size=ip.temporal_patch_size,
                merge_size=ip.merge_size)
            offset += count
            array = pixels.permute(1, 2, 0).numpy()
            if ip.do_normalize:
                array = array*np.asarray(ip.image_std)+np.asarray(ip.image_mean)
            if ip.do_rescale:
                array = array/ip.rescale_factor
            preview = Image.fromarray(np.rint(np.clip(array, 0, 255)).astype('uint8'))
            target = out/(case['case_id']+'_'+view+'.png')
            preview.save(target)
            rows.append(dict(view=view, input_sha256=sha(path),
                input_size=list(images[len(rows)].size), image_grid_thw=grid,
                actual_processed_size=list(preview.size), preview_path=target.name,
                preview_sha256=sha(target)))
        if offset != len(values):
            raise RuntimeError('Unconsumed actual image patches')
        report['samples'].append(dict(case_id=case['case_id'], images=rows,
            metadata_sha256=sha(sample/'metadata.json'), probe_only=True, task_trial=False))
    (out/'processor_qa.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(status=report['status'], model_requests=0,
        processed_bird_sizes=[row['images'][0]['actual_processed_size'] for row in report['samples']])))


if __name__ == '__main__':
    main()
