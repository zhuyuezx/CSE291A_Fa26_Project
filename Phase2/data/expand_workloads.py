"""Append a reproducible, held-out QA, math, and document-QA supplement."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import unicodedata

import pyarrow.parquet as pq
import requests
from tokenizers import Tokenizer


SOURCES = {
    "svamp.json": "https://raw.githubusercontent.com/arkilpatel/SVAMP/main/SVAMP.json",
    "boolq-dev.parquet": "https://huggingface.co/datasets/google/boolq/resolve/main/data/validation-00000-of-00001.parquet",
    "arc-easy.parquet": "https://huggingface.co/datasets/allenai/ai2_arc/resolve/main/ARC-Easy/test-00000-of-00001.parquet",
    "arc-challenge.parquet": "https://huggingface.co/datasets/allenai/ai2_arc/resolve/main/ARC-Challenge/test-00000-of-00001.parquet",
    "qwen-tokenizer.json": "https://huggingface.co/Qwen/Qwen3.5-2B/resolve/main/tokenizer.json",
}

CHECKSUMS = {
    "svamp.json": "5be77703a6d891ae476d7c082787ad361392aa02453b132516cdd5f4e7934e3e",
    "boolq-dev.parquet": "52355d11524b4b874a9b9dcc278feb10f672d52c4f4eff9872e695ede59820f8",
    "arc-easy.parquet": "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177",
    "arc-challenge.parquet": "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9",
    "qwen-tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
}


def download(sources):
    sources.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        path = sources / name
        if path.exists():
            continue
        response = requests.get(url, timeout=(12, 45))
        response.raise_for_status()
        data = response.content
        if sha256(data).hexdigest() != CHECKSUMS[name]:
            raise ValueError(f"source bytes changed for {name}")
        partial = path.with_suffix(path.suffix + ".part")
        partial.write_bytes(data)
        partial.replace(path)


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def math_rows(path):
    for row in json.loads(path.read_bytes()):
        text = f"{row['Body'].strip()} {row['Question'].strip()}"
        yield row["ID"], text, f"{text}\nGive the final numeric answer.", str(row["Answer"])


def context_rows(path):
    for index, row in enumerate(pq.read_table(path).to_pylist()):
        text = f"{row['passage'].strip()}\n\nQuestion: {row['question'].strip()}"
        prompt = f"Use the passage to answer with yes or no.\n\n{text}"
        yield f"validation-{index}", text, prompt, ["yes" if row["answer"] else "no"]


def science_rows(path):
    for row in pq.read_table(path).to_pylist():
        choices = row["choices"]
        key = row["answerKey"]
        if key not in choices["label"]:
            continue
        labels = {label: chr(ord("A") + i) for i, label in enumerate(choices["label"])}
        options = "\n".join(f"{labels[label]}. {text}" for label, text in zip(choices["label"], choices["text"]))
        text = f"{row['question'].strip()}\n{options}"
        yield row["id"], text, f"{text}\nAnswer with the choice letter only.", labels[key]


def build(original, sources, output, seed):
    if output.resolve() in {original.resolve(), sources.resolve()}:
        raise ValueError("use a separate output directory")
    files = {name: sources / name for name in SOURCES}
    for name, file in files.items():
        if sha256(file.read_bytes()).hexdigest() != CHECKSUMS[name]:
            raise ValueError(f"source bytes changed for {name}")
    raw = (original / "pool.jsonl").read_bytes()
    original_rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    seen_ids = {row["id"] for row in original_rows}
    seen_text = {normalized(content) for row in original_rows
                 for content in ([m["content"] for m in row["messages"]] if row["messages"]
                                 else row["meta"].get("user_turns", [])) if isinstance(content, str)}
    tokenizer = Tokenizer.from_file(str(files["qwen-tokenizer.json"]))
    specs = [
        ("arkilpatel/SVAMP", "math", "gsm8k_number", 512, 1000, math_rows(files["svamp.json"])),
        ("google/boolq", "rag_short", "qa_em_f1", 64, 1500, context_rows(files["boolq-dev.parquet"])),
        ("allenai/ai2_arc:ARC-Easy", "knowledge", "mc_letter", 8, 750, science_rows(files["arc-easy.parquet"])),
        ("allenai/ai2_arc:ARC-Challenge", "knowledge", "mc_letter", 8, 750,
         science_rows(files["arc-challenge.parquet"])),
    ]
    added = []
    for source, kind, scorer, cap, limit, stream in specs:
        candidates = list(stream)
        random.Random(f"{seed}:{source}").shuffle(candidates)
        count = 0
        for local_id, text, prompt, answer in candidates:
            item_id = f"{source}:{local_id}"
            keys = {normalized(text), normalized(prompt)}
            if item_id in seen_ids or seen_text & keys:
                continue
            tokens = len(tokenizer.encode(prompt).ids)
            if not 0 < tokens <= 3500:
                continue
            seen_ids.add(item_id)
            seen_text.update(keys)
            added.append({"id": item_id, "cls": kind, "source": source, "split": "test",
                          "messages": [{"role": "user", "content": prompt}], "prompt_tokens": tokens,
                          "max_tokens": cap, "scorer": scorer, "reference": answer,
                          "meta": {"cohort": "supplement"}})
            count += 1
            if count == limit:
                break

    output.mkdir(parents=True, exist_ok=False)
    pool = output / "pool.jsonl"
    with pool.open("wb") as file:
        file.write(raw)
        if not raw.endswith(b"\n"):
            file.write(b"\n")
        for row in added:
            file.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
    (output / "mixes.json").write_bytes((original / "mixes.json").read_bytes())
    all_rows = original_rows + added
    manifest = {
        "seed": seed, "original_sha256": sha256(raw).hexdigest(), "expanded_sha256": sha256(pool.read_bytes()).hexdigest(),
        "split_counts": dict(Counter(row["split"] for row in all_rows)),
        "single_turn_test": sum(row["split"] == "test" and bool(row["messages"]) for row in all_rows),
        "added_by_source": dict(Counter(row["source"] for row in added)),
        "added_by_class": dict(Counter(row["cls"] for row in added)),
        "source_files": {name: {"url": url, "sha256": CHECKSUMS[name]}
                         for name, url in SOURCES.items()},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=Path(__file__).resolve().parent / "workloads")
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--download", action="store_true", help="fetch missing source files and check their hashes")
    args = parser.parse_args()
    if args.download:
        download(args.sources)
    print(json.dumps(build(args.original, args.sources, args.out_dir, args.seed), indent=2))


if __name__ == "__main__":
    main()
