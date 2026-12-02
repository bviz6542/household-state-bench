"""One local check of the newly closed V24 files and uncut movies."""
from pathlib import Path
import argparse, hashlib, json, subprocess, zipfile

p=argparse.ArgumentParser()
for name in ('archive','sha256','snapshot','receipt'): p.add_argument('--'+name,required=True)
a=p.parse_args(); archive=Path(a.archive); root=Path(a.snapshot).resolve(); receipt=Path(a.receipt)
sha=lambda b:hashlib.sha256(b).hexdigest()
assert not root.exists() and not receipt.exists()
assert sha(archive.read_bytes())==a.sha256
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    m=json.loads(z.read('manifest.json'))
    names=[x['path'] for x in m['files']]
    assert len(names)==len(set(names)) and set(z.namelist())==set(names)|{'manifest.json'}
    for x in m['files']:
        target=(root/x['path']).resolve(); assert target.is_relative_to(root)
        raw=z.read(x['path']); assert len(raw)==x['bytes'] and sha(raw)==x['sha256']
    root.mkdir(parents=True); z.extractall(root)
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
summary=read(root/'group/summary.json'); owned=read(root/'control/actual_owned_exit.json')
assert not summary['cleanup_errors'] and owned['all_proc_absent']
ffmpeg=Path('C:/Users/mraz9/Documents/ChatGPT/HRI/.media_runtime/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe')
videos=[]
for row in m['videos']:
    folder=root/row['case_id']; v=read(folder/'video_receipt.json'); movie=folder/v['video']
    assert sha(movie.read_bytes())==row['sha256']==v['sha256']
    frames=[json.loads(s) for s in (folder/'frame_metadata.jsonl').read_text().splitlines()]
    assert len(frames)==v['encoded_frames']==v['source_frames'] and v['uncut_tick_sequence']
    assert [x['tick'] for x in frames]==list(range(frames[-1]['tick']+1))
    assert all(x['same_native_state_three_images'] and not x['model_input_is_viewer_frame'] and x['capture_time_before']==x['capture_time_after'] for x in frames)
    decoded=subprocess.run([str(ffmpeg),'-hide_banner','-v','error','-i',str(movie),'-map','0:v:0','-an','-f','null','-','-progress','pipe:1'],capture_output=True,text=True,check=True)
    assert not decoded.stderr.strip()
    count=[int(s.split('=',1)[1]) for s in decoded.stdout.splitlines() if s.startswith('frame=')][-1]
    assert count==v['encoded_frames']
    cleanup=read(folder/'owned_cleanup.json'); assert cleanup['owned_environment_closed'] and not cleanup['errors']
    videos.append(dict(case_id=row['case_id'],path=str(movie),sha256=v['sha256'],full_decoded_frames=count,presentation_seconds=count/v['timeline']['video_presentation_fps'],native_seconds=v['timeline']['actual_elapsed_native_seconds'],current_terminal_verified=v['current_terminal_verified']))
result=dict(status='TRANSPORT_CRC_ALL_MANIFEST_SHA_UNCUT_FULL_CPU_DECODE_PASS',archive_sha256=a.sha256,archive_bytes=archive.stat().st_size,files=len(names),videos=videos,summary=summary,owned_exit=owned,scope='Saved file consistency and complete CPU decode only; no model/native/encoder/argmax/physics rerun',visual_review='PENDING')
receipt.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(result,ensure_ascii=False))
