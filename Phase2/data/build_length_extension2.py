"""Second training-only prompt batch for output-length labels (new sources).

Adds WildChat-1M first turns from a later, unused row range; Databricks
Dolly-15k instructions (CC BY-SA 3.0) as class "instruct" (cap 1024); and
CodeAlpaca-20k tasks (CC BY 4.0) as class "code" (cap 512). Deduplicated by
ID and normalized user text against every --pool file (primary pool,
secondary chat pool, first extension batch). Selection within Dolly and
CodeAlpaca is a deterministic hash order, so it is reproducible. Labels are
for predictor training only; evaluation stays on EC2-measured training IDs.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer

from build_length_extension import existing, fetch, normalized


def order_key(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, action="append", required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--chat-start", type=int, default=30000)
    parser.add_argument("--chat-target", type=int, default=1000)
    parser.add_argument("--dolly-target", type=int, default=800)
    parser.add_argument("--code-target", type=int, default=800)
    a = parser.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    a.cache.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(a.tokenizer))
    seen_ids, seen_text = existing(a.pool)
    selected, rejected, hashes = [], Counter(), {}

    def accept(identifier, cls, source, prompt, cap, meta):
        tokens = len(tok.encode(prompt).ids)
        if not 9 <= tokens <= 2956 or tokens + cap > 3980:
            rejected[f"{cls}:{source}:length"] += 1
            return False
        key = normalized(prompt)
        if identifier in seen_ids or key in seen_text:
            rejected[f"{cls}:{source}:duplicate"] += 1
            return False
        seen_ids.add(identifier)
        seen_text.add(key)
        selected.append({"id": identifier, "cls": cls, "source": source,
                         "split": "length-train-extension-2",
                         "messages": [{"role": "user", "content": prompt}],
                         "prompt_tokens": tokens, "max_tokens": cap, "scorer": "none",
                         "reference": None, "meta": meta})
        return True

    def local_rows(name):
        # Whole-file downloads (resolve/main), hashed in the manifest; row_idx = file order.
        path = a.cache / name
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        text = path.read_text(encoding="utf-8")
        records = (json.loads(text) if name.endswith(".json")
                   else [json.loads(line) for line in text.splitlines() if line.strip()])
        return [{"row_idx": i, "row": r} for i, r in enumerate(records)]

    dolly = local_rows("dolly-15k.jsonl")
    dolly.sort(key=lambda w: order_key(w["row"]["instruction"] + "\n" + (w["row"]["context"] or "")))
    taken = 0
    for w in dolly:
        r = w["row"]
        prompt = r["instruction"].strip()
        if r.get("context"):
            prompt += "\n\n" + r["context"].strip()
        if accept(f"databricks/databricks-dolly-15k:{w['row_idx']}", "instruct", "dolly", prompt, 1024,
                  {"category": r["category"], "source_row_idx": w["row_idx"]}):
            taken += 1
            if taken == a.dolly_target:
                break
    code = local_rows("code_alpaca_20k.json")
    code.sort(key=lambda w: order_key(w["row"]["instruction"] + "\n" + (w["row"]["input"] or "")))
    taken = 0
    for w in code:
        r = w["row"]
        prompt = r["instruction"].strip()
        if r.get("input"):
            prompt += "\n" + r["input"].strip()
        if accept(f"sahil2801/CodeAlpaca-20k:{w['row_idx']}", "code", "codealpaca", prompt, 512,
                  {"source_row_idx": w["row_idx"]}):
            taken += 1
            if taken == a.code_target:
                break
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
            if accept(f"allenai/WildChat-1M:{item['conversation_hash']}", "chat", "wildchat",
                      conv[0]["content"], 1024,
                      {"conversation_hash": item["conversation_hash"], "source_row_idx": w["row_idx"]}):
                chats += 1
                if chats == a.chat_target:
                    break
        offset += 100
    a.out.mkdir(parents=True)
    with (a.out / "prompts.jsonl").open("w", encoding="utf-8") as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {"purpose": "Second training-only prompt batch for local output-length labels",
                "licenses": {"wildchat": "ODC-BY", "dolly": "CC BY-SA 3.0", "codealpaca": "CC BY 4.0"},
                "dedup_pools_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in a.pool},
                "tokenizer_sha256": hashlib.sha256(a.tokenizer.read_bytes()).hexdigest(),
                "page_sha256": hashes, "rejections": dict(rejected),
                "added_by_source": dict(Counter(r["source"] for r in selected))}
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"added": manifest["added_by_source"], "rejections": manifest["rejections"]}, indent=1))


if __name__ == "__main__":
    main()
