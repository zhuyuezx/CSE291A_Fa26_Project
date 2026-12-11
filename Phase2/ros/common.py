"""Generation settings shared by every worker, the SLO deadline, and JSON helpers."""

import hashlib
import json

import requests

TELEMETRY = {"timings_per_token": True, "return_progress": True}
GENERATION = {"temperature": 0, "seed": 0, "chat_template_kwargs": {"enable_thinking": False}}


DEADLINE, TIMEOUT, MAX_INFLIGHT = 25., 900., 64


def read(path):
    return json.loads(path.read_bytes())


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def verify_templates(endpoints):
    probe = {"messages": [{"role": "user", "content": "Reply yes or no."}],
             "chat_template_kwargs": GENERATION["chat_template_kwargs"]}
    fingerprints = {}
    for worker, endpoint in endpoints.items():
        response = requests.post(f"{endpoint.rstrip('/')}/apply-template", json=probe, timeout=10)
        response.raise_for_status()
        prompt = response.json()["prompt"]
        if "<think>" in prompt and "</think>" not in prompt.split("<think>")[-1]:
            raise RuntimeError(f"{worker} still renders a reasoning prompt with thinking disabled")
        fingerprints[worker] = hashlib.sha256(prompt.encode()).hexdigest()
    if len(set(fingerprints.values())) != 1:
        raise RuntimeError(f"Workers render different input prompts with the declared generation settings: {fingerprints}")
    return fingerprints
