"""Compute serving-model prompt embeddings for length prediction (GPU host).

For each prompt: render it with the serving instance's own chat template
(/apply-template on the main llama-server, thinking disabled, generation
prompt added), then take the last-token hidden state from a separate
embedding-only llama-server running the identical GGUF (--embeddings
--pooling last). Resume-safe; writes one JSON line per prompt.
"""

import argparse
import json
from pathlib import Path
import time

import requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, required=True, help="JSONL with id, messages")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--serve", default="http://127.0.0.1:8080")
    parser.add_argument("--embed", default="http://127.0.0.1:8081")
    a = parser.parse_args()
    rows = [json.loads(l) for l in a.prompts.read_text(encoding="utf-8").split("\n") if l.strip()]
    done = set()
    if a.out.exists():
        done = {json.loads(l)["id"] for l in a.out.read_text(encoding="utf-8").split("\n") if l.strip()}
    started = time.time()
    with a.out.open("a", encoding="utf-8") as out:
        for n, r in enumerate(rows):
            if r["id"] in done:
                continue
            rendered = requests.post(a.serve + "/apply-template", timeout=60, json={
                "messages": r["messages"], "chat_template_kwargs": {"enable_thinking": False},
                "add_generation_prompt": True}).json()["prompt"]
            data = requests.post(a.embed + "/embedding", timeout=300, json={"content": rendered}).json()
            emb = data[0]["embedding"] if isinstance(data, list) else data["embedding"]
            emb = emb[0] if isinstance(emb[0], list) else emb
            out.write(json.dumps({"id": r["id"], "embedding": [round(x, 5) for x in emb]}) + "\n")
            if (n + 1) % 200 == 0:
                out.flush()
                print(f"{n + 1}/{len(rows)} {time.time() - started:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
