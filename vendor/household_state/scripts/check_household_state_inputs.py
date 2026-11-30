"""Reproduce actual submitted mosaics from native images and current facts."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

from probe_household_state_qwen import verify_request
from state_observation_image import compose, factual_state, factual_caption_lines


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(data):
    return hashlib.sha256(data if isinstance(data,bytes) else Path(data).read_bytes()).hexdigest()


def rendered_bytes(home, actors, state, task):
    with Image.open(home) as im: bird=np.array(im.convert("RGB"))
    with Image.open(actors) as im: pair=np.array(im.convert("RGB"))
    image=Image.fromarray(compose(bird,pair,state,task))
    stream=BytesIO();image.save(stream,format="JPEG",quality=95,subsampling=0)
    return stream.getvalue()


def review(folder):
    result=read(folder/"native-result.json")
    task,design=read(folder/"frozen-task.json"),read(folder/"frozen-design.json")
    frames=set();history=[]
    for index,decision in enumerate(result["decisions"],1):
        rd=folder/f"round-{index:02d}"
        obs=read(rd/"observation.json")
        record=verify_request(rd/"observation.json")
        assert set(obs)=={"goal","options","frames","previous"}
        assert obs["goal"]==design["goal"] and obs["options"]==design["options"] and obs["previous"]==history
        assert record["action"]==decision["action"]
        history.append(f"{decision['action'] or 'INVALID_MODEL_OUTPUT'}: {decision['result']}")
        for relative in obs["frames"]:frames.add((rd/relative).resolve())
    invariance_checked=False
    for frame in sorted(frames):
        tick=int(frame.stem)
        native_state=read(folder/"state-camera"/f"{tick:06d}.json")
        receipt=read(frame.with_suffix(".json"))
        home,actors=folder/"camera"/f"{tick:06d}.jpg",folder/"actors-camera"/f"{tick:06d}.jpg"
        assert native_state["t"]==tick
        assert digest(home)==receipt["source_home"]["sha256"] and digest(actors)==receipt["source_actors"]["sha256"]
        assert factual_state(native_state,task)==receipt["facts"]
        assert factual_caption_lines(native_state,task)==receipt["captions"]
        expected=digest(frame)
        assert receipt["sha256"]==expected
        assert digest(rendered_bytes(home,actors,native_state,task))==expected, f"Mosaic differs from actual native sources: {frame}"
        if not invariance_checked:
            masked_task,masked_state=deepcopy(task),deepcopy(native_state)
            masked_task.update(goals="SECRET_REPLACED_GOALS",human_plan="SECRET_REPLACED_FUTURE",evaluation="SECRET_REPLACED_EVALUATION")
            masked_state.update(goals="SECRET_REPLACED_GOALS",goal_flags="SECRET_REPLACED_SCORE",success="SECRET_REPLACED_SUCCESS",claims_for_audit_only="SECRET_REPLACED_CLAIMS")
            assert digest(rendered_bytes(home,actors,masked_state,masked_task))==expected,"Privileged fields altered model-visible image"
            invariance_checked=True
    return dict(episode_id=task["episode_id"],executed_decisions=len(result["decisions"]),unique_used_mosaics=len(frames),
        actual_http_requests_reproduced=True,actual_image_bytes_reproduced_from_native_sources=True,
        current_factual_captions_match_native_state=True,private_goal_plan_score_claim_replacement_leaves_pixels_unchanged=invariance_checked,
        invalid_command_feedback_note="Unlisted outputs remain in decision raw_text but own-action history receives INVALID_MODEL_OUTPUT and generic parser feedback.")


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("run",type=Path);args=parser.parse_args()
    rows=[]
    for folder in sorted(args.run.glob("95*")):
        if (folder/"native-result.json").is_file():
            row=review(folder);rows.append(row);print(row["episode_id"],row["executed_decisions"],row["unique_used_mosaics"],flush=True)
    assert rows,"No completed model trials"
    out=dict(checked_at_utc=datetime.now(timezone.utc).isoformat(),status="passed",cases=rows,
             executed_decisions=sum(r["executed_decisions"] for r in rows),unique_mosaics=sum(r["unique_used_mosaics"] for r in rows))
    (args.run/"visual-input-independent-audit.json").write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n")
    print("Verified actual HTTP payloads, native-image composition, factual captions and private-field pixel invariance.")


if __name__=="__main__":
    main()
