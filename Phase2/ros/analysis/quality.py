"""Answer quality of the physical runs, scored offline from the logged response text.

Every device serves the same model, but greedy outputs differ across hardware types, so routing can
change answers. Scored here (scorer of each request in its workload pool): multiple choice (letter),
GSM8K (number after ####), MATH (last \\boxed{}), RAG (token F1 of the text after "Answer:"),
summaries (ROUGE-L F1) and tool calls (BFCL-style match of name and arguments). Code (needs running
model-written code) and instruction following (IFEval rule checkers) are not scored.

Two views:
- per run: mean score of each policy on each setting (does a policy change quality?);
- per device pair: requests answered on both devices of a pair, mean score on each (does hardware
  change quality?). Greedy output is deterministic on a device, so one observation per device suffices.

usage: python -m ros.analysis.quality [--out results/quality.json]
"""

import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import re
import string

from ros.analysis.main_table import METHODS, PHYSICAL, SETTINGS, rows_for
from ros.common import write_json

PHASE2 = Path(__file__).resolve().parents[2]
POOLS = [PHASE2 / "data" / "workloads" / name / "pool.jsonl" for name in ("gpu-test-holdout", "cpu-test-chat")]
SCORED = ("mc_letter", "gsm8k_number", "math_boxed", "qa_em_f1", "rouge_l", "bfcl_ast")


def number(text):
    text = text.replace(",", "").replace("$", "").strip()
    try:
        return float(text)
    except ValueError:
        return None


def last_boxed(text):
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    depth, i = 1, start + len("\\boxed{")
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[i:j]
    return None


def norm_math(s):
    s = s.replace("\\left", "").replace("\\right", "").replace("\\!", "").replace("dfrac", "frac")
    s = s.replace("tfrac", "frac").replace("^\\circ", "").replace("^{\\circ}", "").replace("\\%", "")
    s = s.replace("$", "").replace(" ", "").rstrip(".")
    return s


def words(s):
    s = "".join(c for c in s.lower() if c not in string.punctuation)
    return [w for w in s.split() if w not in ("a", "an", "the")]


def f1(pred, ref):
    p, r = words(pred), words(ref)
    if not p or not r:
        return float(p == r)
    common = sum(min(p.count(w), r.count(w)) for w in set(p))
    if not common:
        return 0.
    precision, recall = common / len(p), common / len(r)
    return 2 * precision * recall / (precision + recall)


def rouge_l(pred, ref):
    p, r = pred.lower().split(), ref.lower().split()
    if not p or not r:
        return 0.
    prev = [0] * (len(r) + 1)
    for a in p:
        cur = [0]
        for j, b in enumerate(r):
            cur.append(prev[j] + 1 if a == b else max(prev[j + 1], cur[j]))
        prev = cur
    lcs = prev[-1]
    if not lcs:
        return 0.
    precision, recall = lcs / len(p), lcs / len(r)
    return 2 * precision * recall / (precision + recall)


def same_value(got, allowed):
    for a in allowed:
        if isinstance(a, str) and isinstance(got, str) and a.strip().lower() == got.strip().lower():
            return True
        if not isinstance(a, str) and not isinstance(got, str) and got == a:
            return True
        if isinstance(a, (int, float)) and isinstance(got, str) and number(got) == a:
            return True
    return False


def tool_call(text, ref):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        call = json.loads(text)
    except ValueError:
        return 0.
    if not isinstance(call, dict) or not isinstance(call.get("arguments"), dict):
        return 0.
    (name, spec), = ref[0].items()
    if call.get("name") != name or set(call["arguments"]) - set(spec):
        return 0.
    for arg, allowed in spec.items():
        if arg in call["arguments"]:
            if not same_value(call["arguments"][arg], allowed):
                return 0.
        elif "" not in allowed:
            return 0.
    return 1.


def score(item, text):
    kind, ref = item["scorer"], item["reference"]
    if kind == "mc_letter":
        m = re.search(r"\b([A-J])\b", text.strip())
        return float(bool(m) and m.group(1) == ref)
    if kind == "gsm8k_number":
        tail = text.rsplit("####", 1)[1] if "####" in text else text
        nums = re.findall(r"-?[\d,]*\.?\d+", tail)
        return float(bool(nums) and number(nums[-1]) == number(ref))
    if kind == "math_boxed":
        got = last_boxed(text)
        if got is None:
            return 0.
        a, b = norm_math(got), norm_math(ref)
        return float(a == b or (number(a) is not None and number(a) == number(b)))
    if kind == "qa_em_f1":
        answer = text.rsplit("Answer:", 1)[1] if "Answer:" in text else text
        return max(f1(answer.strip().splitlines()[0] if answer.strip() else "", r) for r in ref)
    if kind == "rouge_l":
        return rouge_l(text, ref)
    if kind == "bfcl_ast":
        return tool_call(text, ref)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=PHASE2 / "results" / "quality.json")
    a = parser.parse_args()
    pool = {}
    for path in POOLS:
        for line in path.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            if item["scorer"] in SCORED:
                pool[item["id"]] = item

    # 1. per policy and setting (fixed settings only; churn runs use the same requests as trace 1)
    per_run = {}
    for key, label, traces, split in SETTINGS:
        entry = {}
        for p, name in METHODS:
            rows = rows_for(traces, p)
            if rows is None:
                continue
            by = defaultdict(list)
            for r in rows:
                if r["workload"] in pool:
                    by[pool[r["workload"]]["scorer"]].append(score(pool[r["workload"]], r["response_text"]))
            entry[p] = {"name": name, **{k: sum(v) / len(v) for k, v in by.items()},
                        "macro": sum(sum(v) / len(v) for v in by.values()) / len(by),
                        "scored": sum(len(v) for v in by.values())}
        if entry:
            per_run[key] = {"label": label, "methods": entry}

    # 2. per device pair over every logged answer of the valid runs
    answers = defaultdict(dict)                   # workload -> device -> score
    for path in sorted(PHYSICAL.glob("*/*/*/attempt-*/requests.json")):
        if (path.parents[2] / "INVALID.md").exists():
            continue
        for r in json.loads(path.read_text(encoding="utf-8"))["requests"]:
            if r.get("ok") and r["workload"] in pool and r.get("endpoint"):
                answers[r["workload"]].setdefault(r["endpoint"], score(pool[r["workload"]], r["response_text"]))
    devices = sorted({d for v in answers.values() for d in v})
    pairs = {}
    for x, y in combinations(devices, 2):
        both = [w for w, v in answers.items() if x in v and y in v]
        if len(both) >= 30:
            pairs[f"{x}-{y}"] = {"requests": len(both), x: sum(answers[w][x] for w in both) / len(both),
                                 y: sum(answers[w][y] for w in both) / len(both)}
    write_json(a.out, {"scorers": SCORED, "per_run": per_run, "device_pairs": pairs})

    for key, e in per_run.items():
        print(f"\n### {e['label']}")
        for p, r in e["methods"].items():
            print(f"  {r['name']:14s} macro {r['macro']:.3f}  " +
                  "  ".join(f"{k} {r[k]:.3f}" for k in SCORED if k in r) + f"  (n={r['scored']})")
    print("\n### device pairs (same requests)")
    for k, v in pairs.items():
        x, y = k.split("-")
        print(f"  {k:9s} n={v['requests']:4d}  {x} {v[x]:.3f}  {y} {v[y]:.3f}")


if __name__ == "__main__":
    main()
