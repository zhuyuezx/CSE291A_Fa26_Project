"""Build a separate training-only prompt set for output-length labels.

Adds chat (WildChat-1M rows from offset 10,000), instruction (unused IFEval)
and code (unused MBPP tasks) prompts in the same formats, caps and token
limits as the evaluation pool. Every prompt is deduplicated by ID and by
normalized user text against BOTH existing pools (primary and secondary
chat), so no prompt can coincide with any frozen test plan. The pools are not
modified; the output is a separate JSONL plus a manifest with page hashes.
These prompts get labels from local greedy generation only. They are never
used for routing evaluation.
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


def normalized(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def fetch(cache, dataset, config, split, offset, length=100):
    path = cache / f"{dataset.replace('/', '__')}-{config}-{split}-{offset:07d}.json"
    if not path.exists():
        params = {"dataset": dataset, "config": config, "split": split,
                  "offset": offset, "length": length}
        for attempt in range(7):
            try:
                response = requests.get(API, params=params, timeout=(12, 90))
                response.raise_for_status()
                path.write_bytes(response.content)
                break
            except requests.RequestException:
                if attempt == 6:
                    raise
                # The public viewer rate-limits bursts (HTTP 429); back off generously.
                time.sleep(min(120, 5 * 2 ** attempt))
        time.sleep(1.5)
    raw = path.read_bytes()
    payload = json.loads(raw)
    return payload["rows"], payload.get("num_rows_total"), hashlib.sha256(raw).hexdigest()


def existing(pools):
    ids, texts = set(), set()
    for pool in pools:
        for line in pool.read_bytes().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            ids.add(row["id"])
            for m in row.get("messages") or []:
                if m.get("role") == "user" and isinstance(m.get("content"), str):
                    texts.add(normalized(m["content"]))
            for turn in (row.get("meta") or {}).get("user_turns", []) or []:
                if isinstance(turn, str):
                    texts.add(normalized(turn))
    return ids, texts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, action="append", required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--chat-target", type=int, default=500)
    parser.add_argument("--chat-start", type=int, default=10000)
    a = parser.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    a.cache.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(a.tokenizer))
    seen_ids, seen_text = existing(a.pool)
    sanitized_tasks = {i.split(":", 1)[1] for i in seen_ids if i.startswith("mbpp-sanitized:")}
    selected, rejected, hashes = [], Counter(), {}

    def accept(identifier, cls, source, prompt, cap, scorer, reference, meta):
        tokens = len(tok.encode(prompt).ids)
        if not 9 <= tokens <= 2956 or tokens + cap > 3980:
            rejected[f"{cls}:length"] += 1
            return False
        key = normalized(prompt)
        if identifier in seen_ids or key in seen_text:
            rejected[f"{cls}:duplicate"] += 1
            return False
        seen_ids.add(identifier)
        seen_text.add(key)
        selected.append({"id": identifier, "cls": cls, "source": source,
                         "split": "length-train-extension",
                         "messages": [{"role": "user", "content": prompt}],
                         "prompt_tokens": tokens, "max_tokens": cap, "scorer": scorer,
                         "reference": reference, "meta": meta})
        return True

    # Instruction following: every IFEval row not already in a pool.
    offset, total = 0, None
    while total is None or offset < total:
        rows, total, digest = fetch(a.cache, "google/IFEval", "default", "train", offset)
        hashes[f"ifeval:{offset}"] = digest
        for w in rows:
            r = w["row"]
            accept(f"google/IFEval:{r['key']}", "instruct", "google/IFEval", r["prompt"], 1024,
                   "ifeval", {"instruction_id_list": r["instruction_id_list"], "kwargs": r["kwargs"]},
                   {"source_row_idx": w["row_idx"]})
        offset += 100
    # Code: full MBPP tasks not present as sanitized tasks.
    for split in ("train", "test", "validation", "prompt"):
        offset, total = 0, None
        while total is None or offset < total:
            rows, total, digest = fetch(a.cache, "google-research-datasets/mbpp", "full", split, offset)
            hashes[f"mbpp-{split}:{offset}"] = digest
            for w in rows:
                r = w["row"]
                if str(r["task_id"]) in sanitized_tasks:
                    rejected["code:sanitized_overlap"] += 1
                    continue
                prompt = (r["text"].strip() + "\nYour code should pass these tests:\n" +
                          "\n".join(r["test_list"]) + "\nReply with only the Python code in one code block.")
                accept(f"mbpp:{r['task_id']}", "code", "mbpp", prompt, 512, "mbpp_tests",
                       {"test_list": r["test_list"]}, {"mbpp_split": split})
            offset += 100
    # Chat: English, non-toxic, non-redacted WildChat first turns from a fresh range.
    chats, offset = 0, a.chat_start
    while chats < a.chat_target:
        rows, _, digest = fetch(a.cache, "allenai/WildChat-1M", "default", "train", offset)
        hashes[f"wildchat:{offset}"] = digest
        for w in rows:
            item = w["row"]
            if item.get("language") != "English" or item.get("toxic") or item.get("redacted"):
                rejected["chat:filter"] += 1
                continue
            conv = item.get("conversation") or []
            if not conv or conv[0].get("role") != "user" or not isinstance(conv[0].get("content"), str) \
                    or not conv[0]["content"].strip():
                rejected["chat:no_first_user"] += 1
                continue
            if accept(f"allenai/WildChat-1M:{item['conversation_hash']}", "chat", "allenai/WildChat-1M",
                      conv[0]["content"], 1024, "none", None,
                      {"conversation_hash": item["conversation_hash"], "source_row_idx": w["row_idx"]}):
                chats += 1
                if chats == a.chat_target:
                    break
        offset += 100
    a.out.mkdir(parents=True)
    with (a.out / "prompts.jsonl").open("w", encoding="utf-8") as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {"purpose": "Training-only prompts for local output-length labels; never evaluated",
                "dedup_pools_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in a.pool},
                "tokenizer_sha256": hashlib.sha256(a.tokenizer.read_bytes()).hexdigest(),
                "page_sha256": hashes, "rejections": dict(rejected),
                "added_by_class": dict(Counter(r["cls"] for r in selected))}
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"added": manifest["added_by_class"], "rejections": manifest["rejections"]}, indent=1))


if __name__ == "__main__":
    main()
