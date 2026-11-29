"""Audit response quality and exact output parity across matched router runs.

Only reference scorers that can be evaluated without executing generated code
or guessing an external judge are used. Other tasks remain explicitly unscored.
"""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import re
import string

from online_experiment import write_json


NUMBER = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize_qa(value):
    value = value.casefold().translate(str.maketrans("", "", string.punctuation))
    return " ".join(ARTICLES.sub(" ", value).split())


def qa_score(output, references):
    answer = normalize_qa(output)
    scores = []
    for reference in references:
        gold = normalize_qa(str(reference))
        exact = int(answer == gold)
        a, b = Counter(answer.split()), Counter(gold.split())
        common = sum((a & b).values())
        f1 = (2 * common / (sum(a.values()) + sum(b.values()))
              if a or b else 1.)
        scores.append((exact, f1))
    return max(scores, default=(0, 0.))


def number_score(output, reference):
    # The dataset requests a final '#### <number>' line. Fail closed if the
    # requested final answer is absent rather than taking an intermediate step.
    matches = re.findall(r"(?m)^\s*####\s*([^\n]+)", output)
    if not matches:
        return 0
    predicted = NUMBER.search(matches[-1].replace("$", ""))
    expected = NUMBER.search(str(reference).replace("$", ""))
    if predicted is None or expected is None:
        return 0
    try:
        return int(Decimal(predicted.group().replace(",", "")) ==
                   Decimal(expected.group().replace(",", "")))
    except InvalidOperation:
        return 0


def choice_score(output, reference):
    # A leading letter inside a free-form explanation is ambiguous. Accept
    # only a standalone letter or an explicit final 'Answer: X' statement.
    match = re.search(r"(?i)(?:^\s*\(?([A-D])\)?\s*[.]?\s*$|"
                      r"\banswer\s*[:\-]\s*\(?([A-D])\)?\b)", output.strip())
    return int(match is not None and (match.group(1) or match.group(2)).upper() ==
               str(reference).strip().upper())


def boxed_score(output, reference):
    """Strictly compare the last complete LaTeX boxed answer, without CAS."""
    cursor = 0
    answers = []
    while (start := output.find(r"\boxed{", cursor)) >= 0:
        depth = 1
        position = start + len(r"\boxed{")
        first = position
        while position < len(output) and depth:
            if output[position] == "{":
                depth += 1
            elif output[position] == "}":
                depth -= 1
            position += 1
        if depth == 0:
            answers.append(output[first:position - 1])
        cursor = start + len(r"\boxed{")
    canonical = lambda value: re.sub(r"\s+", "", str(value).strip().strip("$"))
    return int(bool(answers) and canonical(answers[-1]) == canonical(reference))


def rouge_l_f1(output, reference):
    """Case-folded word ROUGE-L F1 without stemming or stopword removal."""
    a = re.findall(r"\w+", output.casefold())
    b = re.findall(r"\w+", str(reference).casefold())
    if not a or not b:
        return float(not a and not b)
    previous = [0] * (len(b) + 1)
    for token in a:
        current = [0]
        for index, gold in enumerate(b, 1):
            current.append(previous[index - 1] + 1 if token == gold
                           else max(previous[index], current[-1]))
        previous = current
    return 2 * previous[-1] / (len(a) + len(b))


def score(item, output):
    scorer = item["scorer"]
    if scorer == "qa_em_f1":
        exact, f1 = qa_score(output, item["reference"])
        return {"qa_exact": exact, "qa_f1": f1}
    if scorer == "gsm8k_number":
        return {"math_final_number": number_score(output, item["reference"])}
    if scorer == "mc_letter":
        return {"multiple_choice": choice_score(output, item["reference"])}
    if scorer == "math_boxed":
        return {"math_boxed_exact": boxed_score(output, item["reference"])}
    if scorer == "rouge_l":
        return {"rouge_l_f1": rouge_l_f1(output, item["reference"])}
    return {}


def compare(plan_path, pool_path, runs):
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if len(plan["requests"]) != len({row["id"] for row in plan["requests"]}):
        raise ValueError("The matched plan must contain unique IDs")
    wanted = {row["id"] for row in plan["requests"]}
    pool = {}
    for line in pool_path.read_text(encoding="utf-8").splitlines():
        if line:
            item = json.loads(line)
            if item["id"] in wanted:
                pool[item["id"]] = item
    if set(pool) != wanted:
        raise ValueError("Plan and dataset request IDs disagree")
    by_policy = {}
    cropped = {}
    for policy, root in runs.items():
        result = json.loads((root / "result.json").read_text(encoding="utf-8"))
        full_rows = json.loads((root / result["attempt"] / "requests.json").read_text(
            encoding="utf-8"))["requests"]
        rows = full_rows[:len(plan["requests"])]
        if (len(rows) != len(plan["requests"])
                or [row["workload"] for row in rows] != [p["id"] for p in plan["requests"]]
                or any(abs(row["arrival_s"] - p["arrival_s"]) > 1e-6
                       for row, p in zip(rows, plan["requests"]))):
            raise ValueError(f"{policy} is not a complete matched replay")
        by_policy[policy] = rows
        cropped[policy] = len(full_rows) - len(rows)
    reference = next(iter(by_policy))
    report = {"requests": len(wanted), "reference_policy": reference,
              "scorer_coverage": dict(Counter(pool[key]["scorer"] for key in wanted)),
              "additional_requests_after_compared_prefix": cropped,
              "policies": {}}
    originals = by_policy[reference]
    for policy, rows in by_policy.items():
        totals = defaultdict(list)
        disagreements = []
        failed_indices = []
        for index, (base, row) in enumerate(zip(originals, rows)):
            if not row["ok"] or "response_text" not in row:
                failed_indices.append(index)
            item = pool[row["workload"]]
            response = row.get("response_text", "") if row["ok"] else ""
            for name, value in score(item, response).items():
                totals[name].append(value)
            agree = (row["ok"] and base["ok"] and
                     response.strip() == base.get("response_text", "").strip())
            if not agree:
                disagreements.append(index)
        report["policies"][policy] = {
            "failed_or_missing_response_indices": failed_indices,
            "exact_output_agreement_vs_reference": 1 - len(disagreements) / len(rows),
            "output_tokens_equal_vs_reference": sum(
                a.get("output_tokens") is not None and
                a.get("output_tokens") == b.get("output_tokens")
                for a, b in zip(originals, rows)) / len(rows),
            "mean_supported_scores": {name: sum(values) / len(values) for name, values in totals.items()},
            "supported_score_counts": {name: len(values) for name, values in totals.items()},
            "different_output_indices": disagreements,
        }
    report["plan_sha256"] = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--run", action="append", required=True,
                        help="POLICY=directory containing result.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    runs = {}
    for argument in args.run:
        policy, separator, folder = argument.partition("=")
        if not separator or policy in runs:
            parser.error("--run requires unique POLICY=directory values")
        runs[policy] = Path(folder)
    result = compare(args.plan, args.pool, runs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print({policy: row["exact_output_agreement_vs_reference"]
           for policy, row in result["policies"].items()})
