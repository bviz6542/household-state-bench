"""Greedy multimodal Qwen policy served locally with colon-only assistant prefill."""

import base64
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "HRI_worker_Qwen_reproduction_source"
sys.path.insert(0, str(SOURCE))
from partnr_bridge.qwen_freeform_lora_policy import prompt_text, validate_observation

MODEL = "qwen3.8-27b"
REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
PREFIX = "Agent_0_Action:"
PREFIX_IDS = [16318, 62, 15, 57877, 25]
IMAGE_TOKEN = 248056


class LocalQwen:
    def __init__(self, port):
        self.base = f"http://127.0.0.1:{int(port)}"
        servers = self.request("/v1/models")["data"]
        model = next(m for m in servers if m["id"] == MODEL)
        source = json.loads((Path(model["root"]) / "download_provenance.json").read_text())
        if (source["repo_id"], source["revision"]) != ("Qwen/Qwen3.8-27B", REVISION):
            raise ValueError("Local inference server is using a different model or revision")

    def request(self, route, data=None):
        body = None if data is None else json.dumps(data, allow_nan=False).encode()
        request = urllib.request.Request(self.base + route, data=body,
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.load(response)

    def generate(self, public):
        jpeg = validate_observation(public)
        prompt = prompt_text(public)
        messages = [
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + public["rgb_jpeg"]}},
                {"type": "text", "text": prompt}]},
            {"role": "assistant", "content": PREFIX}]
        response = self.request("/v1/chat/completions", {
            "model": MODEL, "messages": messages, "temperature": 0, "top_p": 1,
            "repetition_penalty": 1, "max_tokens": 64, "return_token_ids": True,
            "add_generation_prompt": False, "continue_final_message": True,
            "chat_template_kwargs": {"enable_thinking": False}})
        choice, = response["choices"]
        suffix = choice["message"]["content"] or ""
        ids = response["prompt_token_ids"]
        if (ids[-len(PREFIX_IDS):] != PREFIX_IDS or ids.count(IMAGE_TOKEN) != 64
                or choice["message"].get("reasoning") or response["model"] != MODEL):
            raise RuntimeError("Expected the normal 256px image, exact prefix and non-thinking response")
        return {"text": PREFIX + suffix, "generated_suffix": suffix, "supplied_prefix": PREFIX,
                "completion_token_ids": choice["token_ids"], "finish_reason": choice["finish_reason"],
                "model": MODEL, "revision": REVISION, "server": self.base, "output_repaired": False,
                "input_metadata": {"jpeg_sha256": hashlib.sha256(jpeg).hexdigest(),
                                   "public_text_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                                   "prompt_token_ids": ids, "supplied_prefix_token_ids": PREFIX_IDS}}
