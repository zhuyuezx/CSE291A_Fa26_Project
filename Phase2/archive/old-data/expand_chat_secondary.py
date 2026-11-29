"""Add independent WildChat chat prompts for a separate secondary test.

Uses only the public non-toxic WildChat-1M viewer. The original evaluation
pool is copied byte-for-byte; neither its split nor the first test is changed.
Raw API responses stay in the ignored source directory for reproducibility.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import unicodedata

import requests
from tokenizers import Tokenizer


API = "https://datasets-server.huggingface.co/rows"
DATASET = "allenai/WildChat-1M"
REPOSITORY_SHA_AT_COLLECTION = "7d6490e462285cf85d91eabea0f9a954fbddcd1f"


def normalized(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def fetch(page_path, offset):
    params = {"dataset": DATASET, "config": "default", "split": "train",
              "offset": offset, "length": 100}
    if not page_path.exists():
        for attempt in range(4):
            try:
                response = requests.get(API, params=params, timeout=(12, 60))
                response.raise_for_status()
                page_path.write_bytes(response.content)
                break
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
    raw = page_path.read_bytes()
    payload = json.loads(raw)
    if (payload.get("partial") or len(payload["rows"]) != 100 or
            [row["row_idx"] for row in payload["rows"]] !=
            list(range(offset, offset + 100))):
        raise ValueError(f"Incomplete WildChat page at offset {offset}")
    return payload["rows"], hashlib.sha256(raw).hexdigest()


def build(original, tokenizer_path, source_dir, output, start, pages, target):
    if output.exists():
        raise FileExistsError(output)
    if start < 6000 or start % 100 or pages < 1 or target < 1:
        raise ValueError("Read full pages starting after the original 0:6000 range")
    raw_pool = (original / "pool.jsonl").read_bytes()
    prior = [json.loads(line) for line in raw_pool.splitlines() if line.strip()]
    seen_ids = {row["id"] for row in prior}
    seen_text = {normalized(content) for row in prior
                 for content in ([m["content"] for m in row["messages"]
                                  if m["role"] == "user"] if row.get("messages")
                                 else row.get("meta", {}).get("user_turns", []))
                 if isinstance(content, str)}
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    source_dir.mkdir(parents=True, exist_ok=True)
    selected = []
    page_hashes = {}
    rejected = Counter()
    for offset in range(start, start + pages * 100, 100):
        rows, digest = fetch(source_dir / f"wildchat-{offset:06d}.json", offset)
        page_hashes[str(offset)] = digest
        for wrapper in rows:
            item = wrapper["row"]
            if item.get("language") != "English" or item.get("toxic") or item.get("redacted"):
                rejected["language_or_filter"] += 1
                continue
            conversation = item.get("conversation") or []
            if not conversation or conversation[0].get("role") != "user":
                rejected["no_first_user"] += 1
                continue
            prompt = conversation[0].get("content")
            if not isinstance(prompt, str) or not prompt.strip():
                rejected["empty"] += 1
                continue
            tokens = len(tokenizer.encode(prompt).ids)
            if not 9 <= tokens <= 2956:
                rejected["length"] += 1
                continue
            identifier = f"{DATASET}:{item['conversation_hash']}"
            key = normalized(prompt)
            if identifier in seen_ids or key in seen_text:
                rejected["duplicate"] += 1
                continue
            seen_ids.add(identifier)
            seen_text.add(key)
            selected.append({
                "id": identifier, "cls": "chat", "source": DATASET,
                "split": "test", "messages": [{"role": "user", "content": prompt}],
                "prompt_tokens": tokens, "max_tokens": 1024,
                "scorer": "none", "reference": None,
                "meta": {"conversation_hash": item["conversation_hash"],
                         "orig_model": item.get("model"),
                         "turns": item.get("turn"),
                         "source_row_idx": wrapper["row_idx"],
                         "cohort": "secondary-chat"},
            })
            if len(selected) == target:
                break
        if len(selected) == target:
            break
    if len(selected) < target:
        raise ValueError(f"Only {len(selected)}/{target} eligible chat prompts")
    output.mkdir(parents=True)
    with (output / "pool.jsonl").open("wb") as file:
        file.write(raw_pool)
        if not raw_pool.endswith(b"\n"):
            file.write(b"\n")
        for row in selected:
            file.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
    (output / "mixes.json").write_bytes((original / "mixes.json").read_bytes())
    manifest = {
        "purpose": "Separate post hoc chat-tail validation; no primary-test change",
        "source": "https://huggingface.co/datasets/allenai/WildChat-1M",
        "repository_sha_at_collection": REPOSITORY_SHA_AT_COLLECTION,
        "viewer_api": API, "start_offset": start,
        "page_sha256": page_hashes,
        "original_pool_sha256": hashlib.sha256(raw_pool).hexdigest(),
        "new_pool_sha256": hashlib.sha256((output / "pool.jsonl").read_bytes()).hexdigest(),
        "added_chat": len(selected), "rejections": dict(rejected),
        "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                          encoding="utf-8")
    return {"added_chat": len(selected), "pages_used": len(page_hashes),
            "new_pool_sha256": manifest["new_pool_sha256"],
            "rejections": dict(rejected)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=int, default=6000)
    parser.add_argument("--pages", type=int, default=12)
    parser.add_argument("--target", type=int, default=150)
    args = parser.parse_args()
    print(json.dumps(build(args.original, args.tokenizer, args.sources,
                           args.out, args.start, args.pages, args.target), indent=2))
