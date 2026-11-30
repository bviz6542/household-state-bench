"""Auditable Qwen policy for factual-caption household state completion."""
import base64
import hashlib
import json
from pathlib import Path
import socket
from urllib.error import HTTPError, URLError

from household_long_qwen import IMAGE_TOKEN, LocalQwen, MODEL, REVISION


class InferenceUnavailable(RuntimeError):
    def __init__(self, attempts):
        self.attempts = attempts
        super().__init__("Inference could not complete: " + json.dumps(attempts))


def digest(value):
    return hashlib.sha256(value if isinstance(value, bytes) else Path(value).read_bytes()).hexdigest()


def visual_prompt(goal, options, previous):
    if not isinstance(goal, str) or not goal.strip():
        raise ValueError("Missing public final-state goal")
    if not isinstance(options, list) or not options or len(options) != len(set(options)):
        raise ValueError("Action candidates must be a distinct static list")
    if not all(isinstance(v, str) and v.strip() for v in options + previous):
        raise ValueError("Actions and own feedback must be text")
    return "\n".join([
        "You control Spot, the robot dog collaborating with a person in this Habitat home.",
        "The camera mosaics are in chronological order; the LAST image is the current state. "
        "Each mosaic contains Bird View of the whole home, Robot View monitoring Spot, and "
        "Human View monitoring the resident. Captions give factual current object IDs, "
        "locations, container contents and held objects. Use the exact same IDs in your action.",
        "The person independently performs some tasks while your action runs. Infer useful "
        "complementary work from the current state and observed changes. Either partner may "
        "complete a task. Avoid duplicating completed work or taking an object currently held "
        "by the person. You do not receive their future action sequence.",
        "The goal describes the required FINAL state, not a prescribed action sequence. "
        "Objects inside a bin move with it. You may pack a bin before or after moving it. "
        "MOVE can take an item out of a bin. PACK inserts an item into a bin. "
        "MOVE/PACK can also place an item you are already holding after an interrupted skill. "
        "WAIT advances both agents' simulation. FINISH ends your trial; choose it only "
        "when every required final relation and empty-hands condition is satisfied.",
        "Shared ultimate goal and required final state:\n" + goal,
        "Your actual prior actions and execution feedback:", *(previous or ["None yet."]),
        "Action candidates (capabilities, not recommended answers):", *options,
        "Output one candidate EXACTLY on the first line. You may add one short sentence "
        "on a second line stating the observed evidence. Do not output a multi-action plan.",
    ])


class StateQwen(LocalQwen):
    def choose(self, frames, goal, options, previous):
        if not 1 <= len(frames) <= 3:
            raise ValueError("Expected one to three actual chronological state mosaics")
        prompt = visual_prompt(goal, options, previous)
        pictures = [x if isinstance(x, bytes) else Path(x).read_bytes() for x in frames]
        if any(not raw.startswith(b"\xff\xd8") for raw in pictures):
            raise ValueError("Expected actual JPEG observations")
        content = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," +
                   base64.b64encode(raw).decode("ascii")}} for raw in pictures]
        content.append({"type": "text", "text": prompt})
        settings = dict(model=MODEL, temperature=0, top_p=1, repetition_penalty=1,
                        max_tokens=256, return_token_ids=True,
                        chat_template_kwargs={"enable_thinking": False})
        payload = {**settings, "messages": [{"role": "user", "content": content}]}
        response = self.request("/v1/chat/completions", payload)
        choice, = response["choices"]
        ids = response["prompt_token_ids"]
        groups = sum(t == IMAGE_TOKEN and (i == 0 or ids[i-1] != IMAGE_TOKEN) for i, t in enumerate(ids))
        if response["model"] != MODEL or choice["message"].get("reasoning") or groups != len(pictures):
            raise ValueError("Wrong model, decoding mode, or image count")
        answer = choice["message"].get("content") or ""
        first = answer.splitlines()[0].strip() if answer.splitlines() else ""
        return dict(action=first if first in options else None, raw_text=answer,
                    model=MODEL, revision=REVISION, server=self.base, settings=settings,
                    prompt=prompt, frame_sha256=[digest(raw) for raw in pictures],
                    request_sha256=digest(json.dumps(payload, allow_nan=False).encode()),
                    prompt_token_count=len(ids), image_token_count=ids.count(IMAGE_TOKEN),
                    image_groups=groups,
                    prompt_token_ids_sha256=digest(json.dumps(ids, separators=(",", ":")).encode()),
                    completion_token_ids=choice["token_ids"], finish_reason=choice["finish_reason"])


def infer(models, pictures, observation):
    attempts = []
    for index, model in enumerate(models):
        try:
            record = model.choose(pictures, observation["goal"], observation["options"], observation["previous"])
            record["inference_attempts"] = attempts + [dict(server=model.base, status="completed")]
            return record
        except (socket.timeout, URLError) as error:
            attempts.append(dict(server=model.base, status="request_failed", error=str(error)))
            if (isinstance(error, HTTPError) and error.code < 500 and error.code != 429) or index == len(models)-1:
                raise InferenceUnavailable(attempts) from error


def verify_request(path):
    path = Path(path)
    obs = json.loads(path.read_bytes())
    if set(obs) != {"goal", "options", "frames", "previous"}:
        raise ValueError("Unexpected model-visible metadata")
    pictures = [(path.parent / p).read_bytes() for p in obs["frames"]]
    record = json.loads(path.with_name("decision.json").read_bytes())
    prompt = visual_prompt(obs["goal"], obs["options"], obs["previous"])
    content = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," +
                base64.b64encode(raw).decode("ascii")}} for raw in pictures]
    content.append({"type": "text", "text": prompt})
    payload = {**record["settings"], "messages": [{"role": "user", "content": content}]}
    first = record["raw_text"].splitlines()[0].strip() if record["raw_text"].splitlines() else ""
    checks = [record["prompt"] == prompt,
              record["action"] == (first if first in obs["options"] else None),
              record["frame_sha256"] == [digest(p) for p in pictures],
              record["request_sha256"] == digest(json.dumps(payload, allow_nan=False).encode()),
              record["observation_sha256"] == digest(path),
              record["image_groups"] == len(pictures)]
    if not all(checks):
        raise ValueError("Saved model request cannot be reproduced: " + str(path))
    return record
