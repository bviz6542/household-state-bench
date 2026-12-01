"""CPU-only actual image-processor QA; never loads model weights or sends a query.

Invert this pinned processor's patch layout to inspect its resized RGB inputs.
The preview undoes normalization and rounds to bytes; it is not a model answer.
"""
import argparse
import hashlib
import inspect
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def unpatch_first_image(values, grid, *, patch_size, temporal_patch_size, merge_size):
    """Inverse Qwen2VLImageProcessor B,T,Hblock,Wblock,mH,mW,C,tp,pH,pW."""
    t,h,w=(int(x) for x in grid)
    ps,tp,m=patch_size,temporal_patch_size,merge_size
    if t!=1 or h%m or w%m or values.shape!=(t*h*w,3*tp*ps*ps):
        raise ValueError('Unexpected pinned single-image patch layout')
    frames=values.reshape(1,t,h//m,w//m,m,m,3,tp,ps,ps).permute(0,1,7,6,2,4,8,3,5,9)
    frames=frames.reshape(1,t*tp,3,h*ps,w*ps)
    if not all((frames[0,index]==frames[0,0]).all().item() for index in range(tp)):
        raise ValueError('Single-image temporal repeats differ')
    return frames[0,0]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-root',required=True);parser.add_argument('--samples',required=True)
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    from PIL import Image
    from transformers import AutoProcessor
    import numpy as np
    processor=AutoProcessor.from_pretrained(args.model_root,local_files_only=True,min_pixels=65536,max_pixels=1048576)
    ip=processor.image_processor
    if type(ip).__name__!='Qwen2VLImageProcessor':raise RuntimeError('Review actual new processor layout before decoding')
    source=Path(inspect.getfile(type(ip)))
    report=dict(schema='dinner_actual_processor_qa_v1',status='PIXELS_EXPORTED_REVIEW_PENDING',
        model_requests=0,model_weights_loaded=False,training_steps=0,processor_class=type(ip).__name__,
        processor_source_sha256=sha(source),model_root=str(Path(args.model_root).resolve()),
        min_pixels=65536,max_pixels=1048576,patch_size=ip.patch_size,
        temporal_patch_size=ip.temporal_patch_size,merge_size=ip.merge_size,
        image_mean=list(ip.image_mean),image_std=list(ip.image_std),samples=[])
    for phase in ('before_meal_ready','after_meal_ready'):
        sample=Path(args.samples)/phase
        paths=[sample/name for name in ('model_bird.png','human.png','robot.png')]
        images=[Image.open(path).convert('RGB') for path in paths]
        encoded=ip(images=images,return_tensors='pt',device='cpu')
        values,grids=encoded['pixel_values'],encoded['image_grid_thw']
        if values.device.type!='cpu' or len(grids)!=3:raise RuntimeError('Three CPU image groups required')
        offset=0;rows=[]
        for view,path,grid in zip(('bird','human','robot'),paths,grids.tolist()):
            count=int(grid[0]*grid[1]*grid[2]);v=values[offset:offset+count];offset+=count
            pixels=unpatch_first_image(v,grid,patch_size=ip.patch_size,
                temporal_patch_size=ip.temporal_patch_size,merge_size=ip.merge_size)
            array=pixels.permute(1,2,0).numpy()
            if ip.do_normalize:array=array*np.asarray(ip.image_std)+np.asarray(ip.image_mean)
            if ip.do_rescale:array=array/ip.rescale_factor
            preview=Image.fromarray(np.rint(np.clip(array,0,255)).astype('uint8'))
            target=out/(phase+'_'+view+'.png');preview.save(target)
            rows.append(dict(view=view,input_sha256=sha(path),input_size=list(images[len(rows)].size),
                image_grid_thw=grid,actual_processed_size=list(preview.size),preview_path=target.name,
                preview_sha256=sha(target)))
        if offset!=len(values):raise RuntimeError('Unconsumed actual image patches')
        report['samples'].append(dict(phase=phase,images=rows,
            metadata_sha256=sha(sample/'metadata.json'),camera_only_not_task_trial=True))
    (out/'processor_qa.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=report['status'],model_requests=0,
        processed_bird_sizes=[row['images'][0]['actual_processed_size'] for row in report['samples']])))


if __name__=='__main__':main()
