"""Build a never-seen held-out request pool for the GPU and mixed CPU+GPU tests.

The class mix mirrors the primary CPU test (1,000 primary rows plus about 15%
spare per class). Each class reuses the original pool's exact prompt template,
output cap, scorer and reference convention. Where the original source is
exhausted, a documented substitute is used (see SUBSTITUTIONS). Every new row
is disjoint, by ID (in both the original and the substitute naming) and by
normalized user text, from every prompt the project has used: the primary
pool (both splits), the secondary-chat pool, both length-extension prompt
batches and every ID in models/phase2/**/plan*.json.

Like expand_chat_secondary.py, the output pool.jsonl is the original pool's
bytes followed by the new rows (split "test", meta.cohort "gpu-holdout"), so
existing loaders work. Raw source files are whole-file downloads pinned to a
dataset revision; WildChat pages come from the public viewer API. Source
files are only parsed as data.
"""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import time
import unicodedata

import pyarrow as pa
import pyarrow.parquet as pq
import requests
from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parents[2]
HF = "https://huggingface.co/datasets"
REVISIONS = {
    "madrylab/platinum-bench": "51920a33bfb4620c789729ace14141e87a14969b",
    "rajpurkar/squad_v2": "3ffb306f725f7d2ce8394bc1873b24868140c412",
    "hotpotqa/hotpot_qa": "1908d6afbbead072334abe2965f91bd2709910ab",
    "edinburgh-dawg/mmlu-redux-2.0": "372ea425445d51e1ba1188c56e5e893f8138621f",
    "madrylab/gsm8k-platinum": "e762492455a1cf7967de89f05b6bef72fc713b66",
    "HuggingFaceH4/MATH-500": "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
    "dgslibisey/MuSiQue": "c8f4f8c9465fb69d31a8eae894c3fd509c4ca321",
    "abisee/cnn_dailymail": "96df5e686bee6baa90b8bee7c28b81fa3fa6223d",
    "gorilla-llm/Berkeley-Function-Calling-Leaderboard": "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
    "allenai/IFBench_test": "ed7c12452594b7028b15807b86d3938150b663ae",
    "OpenCoder-LLM/opc-sft-stage2": "7d28f40d579edd7c24402d17d0c7639f991e6f8d",
    "google-research-datasets/mbpp": "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
    "allenai/WildChat-1M": "7d6490e462285cf85d91eabea0f9a954fbddcd1f",
}
MMLU_SUBJECTS = (
    "abstract_algebra anatomy astronomy business_ethics clinical_knowledge college_biology "
    "college_chemistry college_computer_science college_mathematics college_medicine "
    "college_physics computer_security conceptual_physics econometrics electrical_engineering "
    "elementary_mathematics formal_logic global_facts high_school_biology high_school_chemistry "
    "high_school_computer_science high_school_european_history high_school_geography "
    "high_school_government_and_politics high_school_macroeconomics high_school_mathematics "
    "high_school_microeconomics high_school_physics high_school_psychology high_school_statistics "
    "high_school_us_history high_school_world_history human_aging human_sexuality "
    "international_law jurisprudence logical_fallacies machine_learning management marketing "
    "medical_genetics miscellaneous moral_disputes moral_scenarios nutrition philosophy prehistory "
    "professional_accounting professional_law professional_medicine professional_psychology "
    "public_relations security_studies sociology us_foreign_policy virology world_religions"
).split()


def _url(repo, path):
    return f"{HF}/{repo}/resolve/{REVISIONS[repo]}/{path}"


FILES = {
    "platinum-squad.parquet": (_url("madrylab/platinum-bench", "squad/test-00000-of-00001.parquet"),
                               "7de76c74350cc918e4faa1527a391653082bc5817f5a930412af2110ce3f0184"),
    "platinum-hotpotqa.parquet": (_url("madrylab/platinum-bench", "hotpotqa/test-00000-of-00001.parquet"),
                                  "be21bcac0aa470f034efb62c88ee153331baee3f15e212f68c7c93d18d8972ef"),
    "squad-v2-validation.parquet": (_url("rajpurkar/squad_v2", "squad_v2/validation-00000-of-00001.parquet"),
                                    "0560174ab095c5ac0a8c8dc8da05f1625453c45a77e4ce9cabc6947ddfdd24cb"),
    "hotpot-distractor-validation.parquet": (
        _url("hotpotqa/hotpot_qa", "distractor/validation-00000-of-00001.parquet"),
        "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6"),
    "gsm8k-platinum-test.parquet": (_url("madrylab/gsm8k-platinum", "main/test-00000-of-00001.parquet"),
                                    "0c466762794c61ef364b7f72c3cb7e8bf9e5d8feca2c62e1bfce81eae7c7a1ea"),
    "math500-test.jsonl": (_url("HuggingFaceH4/MATH-500", "test.jsonl"),
                           "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"),
    "musique-ans-dev.jsonl": (_url("dgslibisey/MuSiQue", "musique_ans_v1.0_dev.jsonl"),
                              "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b"),
    "cnndm-3.0.0-test.parquet": (_url("abisee/cnn_dailymail", "3.0.0/test-00000-of-00001.parquet"),
                                 "04e322d2634a96dba76bf9a6294fbbe48e0b36abeae43f13d86ba2c3bebffe4e"),
    "bfcl-v3-simple.json": (_url("gorilla-llm/Berkeley-Function-Calling-Leaderboard", "BFCL_v3_simple.json"),
                            "fbc37b2ad252bf9af985582e0e07b456173fe627d957491472ea9cef5fb83158"),
    "bfcl-v3-simple-answers.json": (
        _url("gorilla-llm/Berkeley-Function-Calling-Leaderboard", "possible_answer/BFCL_v3_simple.json"),
        "2911a2bc00df82c4f999ffa64fedb0164cb88e96212ffa5972087eb91fd496ee"),
    "ifbench-test.parquet": (_url("allenai/IFBench_test", "data/train-00000-of-00001.parquet"),
                             "80037e4d99c39a55c1e2e7d5a863d8d9edeb5ebe136ba8c1e849f8c015027c6a"),
    "opc-educational-instruct.parquet": (
        _url("OpenCoder-LLM/opc-sft-stage2", "educational_instruct/train-00000-of-00001.parquet"),
        "59cc262e240140ca265655a8d14d2a0f28139164a8e532294308692408095759"),
}
for _config, _digests in {"full": ("a053e4bb85ceb77430ae80592addb4ca4dc6ba087592f9e04537800ee88b7431",
                                   "566fd53060ffba5766dace1d1e2f4c38906781526de222b0dfbdbc325b696c77",
                                   "09d125ca31edacb7800be8c67c45abff618faf0214ff551291817d06bdb914ae",
                                   "3f0ec060987432d99fe8fb409d31e6c67445b208a01741c5583517c80a10fe80"),
                          "sanitized": ("73c623309b7b5d65fd5661204b35f779f8e66301aa9832d1ad4b8fc3b21151fd",
                                        "e9e9efa2c0d59ef5e55537a9d126b8f875d5ac010a8d75628d76824884e15850",
                                        "d95f8ad6d2fff08fe4826122d6e3e31f75716825d0c5c340d297aca5e9e0de0e",
                                        "27e065fcab3c863959933328a7fdbf404e1bcb5464b1be6fe0dcd9530e420204")}.items():
    for _split, _digest in zip(("prompt", "test", "train", "validation"), _digests):
        FILES[f"mbpp-{_config}-{_split}.parquet"] = (
            _url("google-research-datasets/mbpp", f"{_config}/{_split}-00000-of-00001.parquet"), _digest)
for _subject in MMLU_SUBJECTS:
    FILES[f"mmlu-redux-2.0/{_subject}.arrow"] = (
        _url("edinburgh-dawg/mmlu-redux-2.0", f"{_subject}/data-00000-of-00001.arrow"), None)
# Concatenation of the 57 MMLU-Redux arrow files in MMLU_SUBJECTS order.
MMLU_COMBINED_SHA256 = "c39a6d2e22c0e2c6e90c43f8e6ec109d8f22ada0d6924c0985fa737cee164f83"

VIEWER_API = "https://datasets-server.huggingface.co/rows"

# Primary quotas mirror the main CPU test; spare = ceil(15%).
PRIMARY = {"rag_short": 250, "knowledge": 180, "math": 150, "code": 100, "instruct": 80,
           "chat": 100, "rag_multihop": 40, "rag_long": 40, "summ": 30, "tool": 30}
SPARE_FRACTION = 0.15
MAX_PROMPT = 3500          # original build_workloads --max-prompt
MAX_TOTAL = 3980           # prompt_tokens + max_tokens
SUMM_MAX_PROMPT = 2000     # original cnn_dailymail filter (<= 2000 tokens)
CODE_NEAR_DUP_JACCARD = 0.7

SUBSTITUTIONS = {
    "rag_short": {
        "original": "madrylab/platinum-bench:squad (SQuAD 2.0 dev subset)",
        "substitute": "rajpurkar/squad_v2 validation",
        "reason": ("All 161 non-rejected platinum SQuAD rows are already in the pool; only the 89 rows "
                   "platinum rejected remain. SQuAD 2.0 dev is platinum's own parent set, so it keeps the "
                   "unanswerable questions that make up 74/161 (46%) of the original class; SQuAD v1.1 has none. "
                   "The exact platinum no-CoT template is reused and the unanswerable share is stratified "
                   "to 74/161. All 250 platinum IDs (incl. rejected) and every paragraph already used by "
                   "a pool prompt are excluded; at most one question per paragraph."),
    },
    "rag_multihop": {
        "original": "madrylab/platinum-bench:hotpotqa (HotpotQA distractor dev subset)",
        "substitute": "hotpotqa/hotpot_qa distractor validation",
        "reason": ("All 181 non-rejected platinum HotpotQA rows are already in the pool; only 69 rejected "
                   "rows remain. HotpotQA distractor dev is platinum's parent set; the exact platinum "
                   "template (supporting paragraphs only, in supporting-fact order) is reused and all 250 "
                   "platinum IDs are excluded."),
    },
    "instruct": {
        "original": "google/IFEval",
        "substitute": "allenai/IFBench_test",
        "reason": ("All 541 IFEval prompts are used (300 in the pool, 241 in length-extension). IFBench is "
                   "the closest verifiable-instruction benchmark: single-turn prompts with appended, "
                   "programmatically checkable constraints and the same instruction_id_list/kwargs schema. "
                   "Its constraint IDs are IFBench's own, so scorer is 'ifbench' (not 'ifeval'); cap 1024 "
                   "kept."),
    },
    "code": {
        "original": "mbpp-sanitized + openai/openai_humaneval",
        "substitute": "OpenCoder-LLM/opc-sft-stage2:educational_instruct (after any unused MBPP task)",
        "reason": ("HumanEval (164) is fully used and 973/974 MBPP tasks are used (257 in the pool, 716 in "
                   "length-extension). educational_instruct holds short, self-contained, execution-validated "
                   "Python function tasks written in MBPP style ('Write a function to ...') with assert "
                   "test cases, so the MBPP prompt template, the first three asserts, cap 512 and "
                   "scorer mbpp_tests are reused. Candidates whose description has word-Jaccard >= 0.7 with "
                   "any used code prompt or another selected task are rejected."),
    },
}

SQUAD_TEMPLATE = ('Answer the question using the information in the paragraph.\n\n{context}\n\nQuestion: '
                  '{question}\n\nThen, provide the final answer in the format: "Answer: XXX", where XXX '
                  'should be just a short phrase or word. If the question is unanswerable from the '
                  'context, the final answer should be: "Answer: N/A".')
HOTPOT_HEAD = "Answer the question using the information in the paragraphs.\n\n"
HOTPOT_TAIL = ('\n\nThen, provide the final answer in the format: "Answer: XXX", where XXX should be '
               'just a short phrase or word.')
MUSIQUE_HEAD = "Answer the question using the information in the paragraphs. Reply with the answer only.\n\n"
GSM_SUFFIX = "\nSolve the problem step by step. End with the final answer on its own line as '#### <number>'."
MATH_SUFFIX = "\nSolve the problem step by step and put the final answer in \\boxed{}."
MC_SUFFIX = "\n\nAnswer with the letter of the correct option only."
SUMM_PREFIX = "Summarize the following news article in 3 to 4 sentences.\n\n"
CODE_TESTS = "\nYour code should pass these tests:\n"
CODE_SUFFIX = "\nReply with only the Python code in one code block."
TOOL_HEAD = "You have access to the following functions:\n"
TOOL_TAIL = ('\n\nTo call a function, reply with only a JSON object: {"name": <function name>, '
             '"arguments": {<argument name>: <value>}}.\n\nRequest: ')


def normalized(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def platinum_answer(text):
    """Reference normalization used by platinum-bench for SQuAD/HotpotQA targets."""
    return " ".join(re.sub(r'[.,;"]', "", text.lower()).split())


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- downloads

def download(sources):
    sources.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in FILES.items():
        path = sources / name
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(url, timeout=(12, 300))
        response.raise_for_status()
        if expected and hashlib.sha256(response.content).hexdigest() != expected:
            raise ValueError(f"source bytes changed for {name}")
        partial = path.with_name(path.name + ".part")
        partial.write_bytes(response.content)
        partial.replace(path)


def verify_sources(sources):
    digests = {}
    for name, (_, expected) in FILES.items():
        digest = sha256_file(sources / name)
        if expected and digest != expected:
            raise ValueError(f"source bytes changed for {name}")
        digests[name] = digest
    combined = hashlib.sha256(b"".join((sources / f"mmlu-redux-2.0/{s}.arrow").read_bytes()
                                       for s in MMLU_SUBJECTS)).hexdigest()
    if combined != MMLU_COMBINED_SHA256:
        raise ValueError("MMLU-Redux arrow files changed")
    return digests


def fetch_wildchat(sources, offset):
    path = sources / f"wildchat-{offset:06d}.json"
    if not path.exists():
        params = {"dataset": "allenai/WildChat-1M", "config": "default", "split": "train",
                  "offset": offset, "length": 100}
        for attempt in range(7):
            try:
                response = requests.get(VIEWER_API, params=params, timeout=(12, 90))
                response.raise_for_status()
                path.write_bytes(response.content)
                break
            except requests.RequestException:
                if attempt == 6:
                    raise
                time.sleep(min(120, 5 * 2 ** attempt))  # the viewer rate-limits bursts (429)
        time.sleep(1.5)
    raw = path.read_bytes()
    payload = json.loads(raw)
    if (payload.get("partial") or len(payload["rows"]) != 100 or
            [row["row_idx"] for row in payload["rows"]] != list(range(offset, offset + 100))):
        raise ValueError(f"Incomplete WildChat page at offset {offset}")
    return payload["rows"], hashlib.sha256(raw).hexdigest()


def parquet_rows(path):
    return pq.read_table(path).to_pylist()


def jsonl_rows(path):
    # bytes.splitlines: str.splitlines would also split on U+2028 etc. inside JSON strings.
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def arrow_rows(path):
    with path.open("rb") as file:
        return pa.ipc.open_stream(file).read_all().to_pylist()


# --------------------------------------------------------------- exclusions

def user_texts(row):
    texts = [m["content"] for m in row.get("messages") or []
             if m.get("role") == "user" and isinstance(m.get("content"), str)]
    texts += [t for t in (row.get("meta") or {}).get("user_turns", []) or [] if isinstance(t, str)]
    return texts


def strings_in(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from strings_in(item)
    elif isinstance(value, list):
        for item in value:
            yield from strings_in(item)


def load_exclusions(pools, prompt_files, plan_root):
    sets = {}
    for path in list(pools) + list(prompt_files):
        rows = jsonl_rows(path)
        sets[str(path.relative_to(ROOT)).replace("\\", "/")] = {
            "rows": rows, "ids": {r["id"] for r in rows},
            "texts": {normalized(t) for r in rows for t in user_texts(r)},
            "sha256": sha256_file(path)}
    plan_files, unreadable = [], []
    for directory, _, names in os.walk(plan_root, onerror=lambda e: unreadable.append(e.filename)):
        plan_files += [Path(directory) / n for n in names if n.startswith("plan") and n.endswith(".json")]
    plan_files.sort()
    plan_ids = set()
    for path in plan_files:
        plan_ids.update(strings_in(json.loads(path.read_text(encoding="utf-8"))))
    sets["models/phase2/**/plan*.json"] = {
        "rows": [], "ids": plan_ids, "texts": set(),
        "files": {str(p.relative_to(ROOT)).replace("\\", "/"): sha256_file(p) for p in plan_files},
        "unreadable_directories": sorted(str(Path(u).relative_to(ROOT)).replace("\\", "/")
                                         for u in unreadable)}
    return sets


# ---------------------------------------------------------------- candidates
# Each generator yields dicts: id, alt_ids, source, prompt, cap, scorer,
# reference, meta, and optionally stratum / context.

def squad_candidates(src, used_contexts, seed):
    platinum = {r["id"] for r in parquet_rows(src / "platinum-squad.parquet")}
    rows = parquet_rows(src / "squad-v2-validation.parquet")
    random.Random(f"{seed}:squad_v2").shuffle(rows)
    for r in rows:
        if r["id"] in platinum or r["context"] in used_contexts:
            continue
        texts = r["answers"]["text"]
        yield {"id": f"rajpurkar/squad_v2:{r['id']}", "alt_ids": [f"platinum-bench/squad:{r['id']}"],
               "source": "rajpurkar/squad_v2",
               "prompt": SQUAD_TEMPLATE.format(context=r["context"], question=r["question"]),
               "cap": 64, "scorer": "qa_em_f1",
               "reference": [platinum_answer(t) for t in texts] if texts else ["n/a"],
               "meta": {"title": r["title"], "answerable": bool(texts),
                        "substitute_for": "platinum-bench/squad"},
               "stratum": "answerable" if texts else "unanswerable", "context": r["context"]}


def hotpot_prompt(r):
    titles = []
    for title in r["supporting_facts"]["title"]:
        if title not in titles:
            titles.append(title)
    paragraphs = dict(zip(r["context"]["title"], r["context"]["sentences"]))
    if any(t not in paragraphs for t in titles) or len(titles) > 26:
        return None
    body = "\n\n".join(f"Paragraph {chr(ord('A') + i)}: {t} \n\n{' '.join(paragraphs[t])}"
                       for i, t in enumerate(titles))
    return f"{HOTPOT_HEAD}{body}\n\nQuestion: {r['question']}{HOTPOT_TAIL}"


def hotpot_candidates(src, seed):
    platinum = {r["id"] for r in parquet_rows(src / "platinum-hotpotqa.parquet")}
    rows = parquet_rows(src / "hotpot-distractor-validation.parquet")
    random.Random(f"{seed}:hotpot_qa").shuffle(rows)
    for r in rows:
        prompt = hotpot_prompt(r)
        if r["id"] in platinum or prompt is None:
            continue
        yield {"id": f"hotpotqa/hotpot_qa:{r['id']}", "alt_ids": [f"platinum-bench/hotpotqa:{r['id']}"],
               "source": "hotpotqa/hotpot_qa", "prompt": prompt, "cap": 64, "scorer": "qa_em_f1",
               "reference": [platinum_answer(r["answer"])],
               "meta": {"type": r["type"], "level": r["level"],
                        "substitute_for": "platinum-bench/hotpotqa"}}


def musique_prompt(r):
    body = "\n\n".join(f"Paragraph {i + 1}: {p['title']}\n{p['paragraph_text']}"
                       for i, p in enumerate(r["paragraphs"]))
    return f"{MUSIQUE_HEAD}{body}\n\nQuestion: {r['question']}"


def musique_candidates(src, seed):
    rows = [r for r in jsonl_rows(src / "musique-ans-dev.jsonl") if r.get("answerable")]
    random.Random(f"{seed}:musique").shuffle(rows)
    for r in rows:
        yield {"id": f"dgslibisey/MuSiQue:{r['id']}", "alt_ids": [], "source": "dgslibisey/MuSiQue",
               "prompt": musique_prompt(r), "cap": 64, "scorer": "qa_em_f1",
               "reference": [r["answer"]] + list(r["answer_aliases"]),
               "meta": {"hops": r["id"].split("__")[0]}}


def mmlu_prompt(r):
    options = "\n".join(f"{'ABCD'[i]}. {c}" for i, c in enumerate(r["choices"]))
    return f"{r['question']}\n\n{options}{MC_SUFFIX}"


def mmlu_candidates(src, seed):
    rows = []
    for subject in MMLU_SUBJECTS:
        for r in arrow_rows(src / f"mmlu-redux-2.0/{subject}.arrow"):
            if r["error_type"] == "ok" and len(r["choices"]) == 4:
                rows.append((subject, r))
    random.Random(f"{seed}:mmlu-redux").shuffle(rows)
    for subject, r in rows:
        digest = hashlib.md5(r["question"].encode("utf-8")).hexdigest()[:10]
        yield {"id": f"mmlu-redux-2.0:{subject}:{digest}", "alt_ids": [], "source": "mmlu-redux-2.0",
               "prompt": mmlu_prompt(r), "cap": 8, "scorer": "mc_letter",
               "reference": "ABCD"[int(r["answer"])], "meta": {"subject": subject}}


def gsm_candidates(src, seed):
    rows = parquet_rows(src / "gsm8k-platinum-test.parquet")
    random.Random(f"{seed}:gsm8k-platinum").shuffle(rows)
    for r in rows:
        if r.get("cleaning_status") == "rejected":
            continue
        digest = hashlib.md5(r["question"].encode("utf-8")).hexdigest()[:12]
        yield {"id": f"madrylab/gsm8k-platinum:{digest}", "alt_ids": [], "source": "madrylab/gsm8k-platinum",
               "prompt": r["question"] + GSM_SUFFIX, "cap": 512, "scorer": "gsm8k_number",
               "reference": r["answer"].split("####")[-1].strip(), "meta": {}, "stratum": "gsm8k"}


def math_candidates(src, seed):
    rows = jsonl_rows(src / "math500-test.jsonl")
    random.Random(f"{seed}:MATH-500").shuffle(rows)
    for r in rows:
        yield {"id": f"HuggingFaceH4/MATH-500:{r['unique_id']}", "alt_ids": [],
               "source": "HuggingFaceH4/MATH-500", "prompt": r["problem"] + MATH_SUFFIX, "cap": 1024,
               "scorer": "math_boxed", "reference": r["answer"],
               "meta": {"subject": r["subject"], "level": r["level"]}, "stratum": "math500"}


def summ_candidates(src, seed):
    rows = parquet_rows(src / "cnndm-3.0.0-test.parquet")
    random.Random(f"{seed}:cnn_dailymail").shuffle(rows)
    for r in rows:
        yield {"id": f"abisee/cnn_dailymail:{r['id']}", "alt_ids": [], "source": "abisee/cnn_dailymail",
               "prompt": SUMM_PREFIX + r["article"], "cap": 256, "scorer": "rouge_l",
               "reference": r["highlights"], "meta": {}}


def tool_prompt(q):
    return TOOL_HEAD + json.dumps(q["function"], indent=1) + TOOL_TAIL + q["question"][0][0]["content"]


def tool_candidates(src, seed):
    questions = jsonl_rows(src / "bfcl-v3-simple.json")
    answers = {r["id"]: r for r in jsonl_rows(src / "bfcl-v3-simple-answers.json")}
    random.Random(f"{seed}:bfcl").shuffle(questions)
    for q in questions:
        if len(q["question"]) != 1 or len(q["question"][0]) != 1 or q["id"] not in answers:
            continue
        yield {"id": f"gorilla-llm/BFCL_v3_simple:{q['id']}", "alt_ids": [],
               "source": "gorilla-llm/BFCL_v3_simple", "prompt": tool_prompt(q), "cap": 256,
               "scorer": "bfcl_ast", "reference": answers[q["id"]]["ground_truth"], "meta": {}}


def ifbench_candidates(src, seed):
    rows = parquet_rows(src / "ifbench-test.parquet")
    random.Random(f"{seed}:ifbench").shuffle(rows)
    for r in rows:
        # Parquet struct unification adds null keys and widens ints to float; undo both.
        kwargs = [{k: int(v) if isinstance(v, float) and v.is_integer() else v
                   for k, v in (kw or {}).items() if v is not None} for kw in r["kwargs"]]
        yield {"id": f"allenai/IFBench_test:{r['key']}", "alt_ids": [], "source": "allenai/IFBench_test",
               "prompt": r["prompt"], "cap": 1024, "scorer": "ifbench",
               "reference": {"instruction_id_list": list(r["instruction_id_list"]), "kwargs": kwargs},
               "meta": {"substitute_for": "google/IFEval"}}


def mbpp_prompt(description, tests):
    return description.strip() + CODE_TESTS + "\n".join(tests) + CODE_SUFFIX


def code_candidates(src, used_ids, seed):
    used_tasks = {i.split(":", 1)[1] for i in used_ids if i.startswith(("mbpp:", "mbpp-sanitized:"))}
    for split in ("train", "test", "validation", "prompt"):
        for r in parquet_rows(src / f"mbpp-full-{split}.parquet"):
            if str(r["task_id"]) in used_tasks:
                continue
            setup = (r.get("test_setup_code") or "").strip()
            yield {"id": f"mbpp:{r['task_id']}", "alt_ids": [f"mbpp-sanitized:{r['task_id']}"],
                   "source": "mbpp", "prompt": mbpp_prompt(r["text"], r["test_list"]), "cap": 512,
                   "scorer": "mbpp_tests",
                   "reference": {"test_list": list(r["test_list"]), "test_imports": [setup] if setup else []},
                   "meta": {"mbpp_split": split}, "description": r["text"].strip()}
    rows = parquet_rows(src / "opc-educational-instruct.parquet")
    random.Random(f"{seed}:opc-educational").shuffle(rows)
    for r in rows:
        description = (r["instruction"] or "").strip()
        tests = list(r["testcase"] or [])
        entry = r["entry_point"] or ""
        if (not description or "```" in description or len(tests) < 3 or not entry or
                any(not isinstance(t, str) or "\n" in t.strip() or not t.startswith("assert ")
                    or entry not in t for t in tests[:3])):
            continue
        tests = [t.strip() for t in tests[:3]]
        yield {"id": f"OpenCoder-LLM/opc-sft-stage2:educational_instruct:{r['seq_id']}", "alt_ids": [],
               "source": "OpenCoder-LLM/opc-sft-stage2:educational_instruct",
               "prompt": mbpp_prompt(description, tests), "cap": 512, "scorer": "mbpp_tests",
               "reference": {"test_list": tests, "test_imports": []},
               "meta": {"entry_point": entry, "source_testcases": len(r["testcase"]),
                        "substitute_for": "mbpp-sanitized"},
               "description": description}


def chat_candidates(src, start, page_hashes):
    offset = start
    while True:
        rows, digest = fetch_wildchat(src, offset)
        page_hashes[str(offset)] = digest
        for wrapper in rows:
            item = wrapper["row"]
            if item.get("language") != "English" or item.get("toxic") or item.get("redacted"):
                yield {"reject": "chat:language_or_filter"}
                continue
            conversation = item.get("conversation") or []
            prompt = conversation[0].get("content") if conversation and conversation[0].get("role") == "user" else None
            if not isinstance(prompt, str) or not prompt.strip():
                yield {"reject": "chat:no_first_user"}
                continue
            yield {"id": f"allenai/WildChat-1M:{item['conversation_hash']}", "alt_ids": [],
                   "source": "allenai/WildChat-1M", "prompt": prompt, "cap": 1024, "scorer": "none",
                   "reference": None,
                   "meta": {"conversation_hash": item["conversation_hash"], "orig_model": item.get("model"),
                            "turns": item.get("turn"), "source_row_idx": wrapper["row_idx"]}}
        offset += 100


# ------------------------------------------------------------- template checks

def template_checks(src, original_rows):
    """Rebuild original pool rows from the source files with this script's templates."""
    pool = {r["id"]: r for r in original_rows}
    checks = Counter()

    def check(cls, item_id, prompt, reference=None, cap=None):
        row = pool.get(item_id)
        if row is None:
            return
        checks[f"{cls}:checked"] += 1
        ok = (row["messages"][0]["content"] == prompt and
              (cap is None or row["max_tokens"] == cap) and
              (reference is None or row["reference"] == reference))
        checks[f"{cls}:exact"] += int(ok)

    for r in parquet_rows(src / "squad-v2-validation.parquet"):
        check("rag_short", f"platinum-bench/squad:{r['id']}",
              SQUAD_TEMPLATE.format(context=r["context"], question=r["question"]), cap=64)
    for r in parquet_rows(src / "hotpot-distractor-validation.parquet"):
        prompt = hotpot_prompt(r)
        if prompt:
            check("rag_multihop", f"platinum-bench/hotpotqa:{r['id']}", prompt, cap=64)
    for c in musique_candidates(src, 0):
        check("rag_long", c["id"], c["prompt"], c["reference"], 64)
    for c in mmlu_candidates(src, 0):
        check("knowledge", c["id"], c["prompt"], c["reference"], 8)
    for c in gsm_candidates(src, 0):
        check("math:gsm8k", c["id"], c["prompt"], c["reference"], 512)
    for c in math_candidates(src, 0):
        check("math:MATH-500", c["id"], c["prompt"], c["reference"], 1024)
    for c in summ_candidates(src, 0):
        check("summ", c["id"], c["prompt"], c["reference"], 256)
    for c in tool_candidates(src, 0):
        check("tool", c["id"], c["prompt"], c["reference"], 256)
    for split in ("prompt", "test", "train", "validation"):
        for r in parquet_rows(src / f"mbpp-sanitized-{split}.parquet"):
            check("code:mbpp", f"mbpp-sanitized:{r['task_id']}", mbpp_prompt(r["prompt"], r["test_list"]),
                  cap=512)
    return {key: checks[key] for key in sorted(checks)}


# -------------------------------------------------------------------- build

def word_set(text):
    return set(re.findall(r"[a-z0-9_]+", normalized(text)))


def jaccard(a, b):
    return len(a & b) / len(a | b) if a and b else 0.


def build(a):
    if a.out.exists():
        raise FileExistsError(a.out)
    src = a.sources
    source_sha256 = verify_sources(src)
    tokenizer = Tokenizer.from_file(str(a.tokenizer))
    raw_pool = (a.original / "pool.jsonl").read_bytes()
    original_rows = [json.loads(line) for line in raw_pool.splitlines() if line.strip()]
    exclusions = load_exclusions([a.original / "pool.jsonl"] + a.exclude_pool, a.exclude_prompts, a.plan_root)
    seen_ids = set().union(*(e["ids"] for e in exclusions.values()))
    seen_text = set().union(*(e["texts"] for e in exclusions.values()))
    all_excluded_rows = [r for e in exclusions.values() for r in e["rows"]]

    squad_head = "Answer the question using the information in the paragraph.\n\n"
    used_contexts = set()
    for r in all_excluded_rows:
        for t in user_texts(r):
            if t.startswith(squad_head) and "\n\nQuestion: " in t:
                used_contexts.add(t[len(squad_head):t.rindex("\n\nQuestion: ")])
    code_refs = []
    for r in all_excluded_rows:
        if r.get("cls") == "code":
            for t in user_texts(r):
                code_refs.append(word_set(t.split(CODE_TESTS)[0]))
    wildchat_prefixes = {normalized(t)[:100] for r in all_excluded_rows
                         if "WildChat" in r.get("source", "") or r.get("source") == "wildchat"
                         for t in user_texts(r)}

    rejected = Counter()
    selected = []
    chat_pages = {}
    shortfall = {}

    def take(cls, stream, quota, min_tokens=1, max_prompt=MAX_PROMPT, extra=None):
        picked = []
        for cand in stream:
            if len(picked) == quota:
                break
            if "reject" in cand:
                rejected[cand["reject"]] += 1
                continue
            label = f"{cls}:{cand['source']}"
            tokens = len(tokenizer.encode(cand["prompt"]).ids)
            if not min_tokens <= tokens <= max_prompt or tokens + cand["cap"] > MAX_TOTAL:
                rejected[f"{label}:length"] += 1
                continue
            key = normalized(cand["prompt"])
            if cand["id"] in seen_ids or any(i in seen_ids for i in cand["alt_ids"]) or key in seen_text:
                rejected[f"{label}:duplicate"] += 1
                continue
            if extra is not None:
                reason = extra(cand)
                if reason:
                    rejected[f"{label}:{reason}"] += 1
                    continue
            seen_ids.add(cand["id"])
            seen_ids.update(cand["alt_ids"])
            seen_text.add(key)
            cand["tokens"] = tokens
            picked.append(cand)
        return picked

    plan = {}

    def finish(cls, strata):
        """strata: list of (picked, primary_n). Primary rows first, then spare, each seeded-shuffled."""
        primary, spare = [], []
        for picked, primary_n in strata:
            primary += picked[:primary_n]
            spare += picked[primary_n:]
        random.Random(f"{a.seed}:{cls}:primary").shuffle(primary)
        random.Random(f"{a.seed}:{cls}:spare").shuffle(spare)
        need = PRIMARY[cls] + math.ceil(PRIMARY[cls] * SPARE_FRACTION)
        got = len(primary) + len(spare)
        if got < need or len(primary) < PRIMARY[cls]:
            shortfall[cls] = {"needed": need, "achieved": got, "primary_achieved": len(primary)}
        for rank, cand in enumerate(primary + spare):
            meta = dict(cand["meta"])
            meta.update({"cohort": "gpu-holdout", "holdout_rank": rank,
                         "holdout_role": "primary" if rank < len(primary) else "spare"})
            selected.append({"id": cand["id"], "cls": cls, "source": cand["source"], "split": "test",
                             "messages": [{"role": "user", "content": cand["prompt"]}],
                             "prompt_tokens": cand["tokens"], "max_tokens": cand["cap"],
                             "scorer": cand["scorer"], "reference": cand["reference"], "meta": meta})
        plan[cls] = {"primary": len(primary), "spare": len(spare),
                     "by_source": dict(Counter(c["source"] for c in primary + spare))}

    def split_quota(total, share):
        first = round(total * share)
        return first, total - first

    def spare_of(cls):
        return math.ceil(PRIMARY[cls] * SPARE_FRACTION)

    # rag_short: stratify the unanswerable share to the original class (platinum SQuAD rows).
    original_squad = [r for r in original_rows if r["cls"] == "rag_short"]
    share = sum(r["reference"] == ["n/a"] for r in original_squad) / len(original_squad)
    p_un, p_an = split_quota(PRIMARY["rag_short"], share)
    s_un, s_an = split_quota(spare_of("rag_short"), share)
    contexts_taken = set()

    def one_per_context(cand):
        if cand["context"] in contexts_taken:
            return "same_paragraph"
        contexts_taken.add(cand["context"])
        return None

    stream = list(squad_candidates(src, used_contexts, a.seed))
    unans = take("rag_short", (c for c in stream if c["stratum"] == "unanswerable"), p_un + s_un,
                 extra=one_per_context)
    ans = take("rag_short", (c for c in stream if c["stratum"] == "answerable"), p_an + s_an,
               extra=one_per_context)
    finish("rag_short", [(unans, p_un), (ans, p_an)])

    finish("knowledge", [(take("knowledge", mmlu_candidates(src, a.seed),
                               PRIMARY["knowledge"] + spare_of("knowledge")), PRIMARY["knowledge"])])

    # math: same 50/50 gsm8k-platinum / MATH-500 split as the original pool (200 / 200).
    original_math = Counter(r["source"] for r in original_rows if r["cls"] == "math")
    gsm_share = original_math["madrylab/gsm8k-platinum"] / sum(original_math.values())
    p_g, p_m = split_quota(PRIMARY["math"], gsm_share)
    s_g, s_m = math.ceil(spare_of("math") * gsm_share), spare_of("math") - math.ceil(spare_of("math") * gsm_share)
    gsm = take("math", gsm_candidates(src, a.seed), p_g + s_g)
    mth = take("math", math_candidates(src, a.seed), p_m + s_m)
    finish("math", [(gsm, p_g), (mth, p_m)])

    accepted_code = []

    def code_filter(cand):
        words = word_set(cand["description"])
        if any(jaccard(words, ref) >= CODE_NEAR_DUP_JACCARD for ref in code_refs + accepted_code):
            return "near_duplicate"
        accepted_code.append(words)
        return None

    finish("code", [(take("code", code_candidates(src, seen_ids, a.seed),
                          PRIMARY["code"] + spare_of("code"), extra=code_filter), PRIMARY["code"])])

    finish("instruct", [(take("instruct", ifbench_candidates(src, a.seed),
                              PRIMARY["instruct"] + spare_of("instruct"), min_tokens=9,
                              max_prompt=MAX_TOTAL - 1024), PRIMARY["instruct"])])

    def chat_template(cand):
        prefix = normalized(cand["prompt"])[:100]
        if prefix in wildchat_prefixes:
            return "duplicate_template"
        wildchat_prefixes.add(prefix)
        return None

    finish("chat", [(take("chat", chat_candidates(src, a.chat_start, chat_pages),
                          PRIMARY["chat"] + spare_of("chat"), min_tokens=9, max_prompt=MAX_TOTAL - 1024,
                          extra=chat_template), PRIMARY["chat"])])

    finish("rag_multihop", [(take("rag_multihop", hotpot_candidates(src, a.seed),
                                  PRIMARY["rag_multihop"] + spare_of("rag_multihop")), PRIMARY["rag_multihop"])])
    finish("rag_long", [(take("rag_long", musique_candidates(src, a.seed),
                              PRIMARY["rag_long"] + spare_of("rag_long")), PRIMARY["rag_long"])])
    finish("summ", [(take("summ", summ_candidates(src, a.seed), PRIMARY["summ"] + spare_of("summ"),
                          max_prompt=SUMM_MAX_PROMPT), PRIMARY["summ"])])
    finish("tool", [(take("tool", tool_candidates(src, a.seed), PRIMARY["tool"] + spare_of("tool")),
                     PRIMARY["tool"])])

    # ------------------------------------------------------- verification
    new_ids = [r["id"] for r in selected]
    new_texts = [normalized(r["messages"][0]["content"]) for r in selected]
    if len(set(new_ids)) != len(new_ids) or len(set(new_texts)) != len(new_texts):
        raise ValueError("duplicate rows inside the new cohort")
    alt = {r["id"]: [] for r in selected}
    for r in selected:
        local = r["id"].rsplit(":", 1)[1]
        if r["source"] == "rajpurkar/squad_v2":
            alt[r["id"]] = [f"platinum-bench/squad:{local}"]
        elif r["source"] == "hotpotqa/hotpot_qa":
            alt[r["id"]] = [f"platinum-bench/hotpotqa:{local}"]
        elif r["source"] == "mbpp":
            alt[r["id"]] = [f"mbpp-sanitized:{local}"]
    verification = {"new_rows": len(selected), "sets": {}}
    for name, e in exclusions.items():
        verification["sets"][name] = {
            "excluded_ids": len(e["ids"]), "excluded_texts": len(e["texts"]),
            "id_overlap": sum(i in e["ids"] for i in new_ids),
            "alternate_id_overlap": sum(any(x in e["ids"] for x in alt[i]) for i in new_ids),
            "text_overlap": sum(t in e["texts"] for t in new_texts)}
    verification["rag_short_paragraph_overlap_with_used_prompts"] = sum(
        r["messages"][0]["content"][len(squad_head):r["messages"][0]["content"].rindex("\n\nQuestion: ")]
        in used_contexts for r in selected if r["cls"] == "rag_short")
    code_words = [word_set(r["messages"][0]["content"].split(CODE_TESTS)[0]) for r in selected if r["cls"] == "code"]
    verification["code_max_description_jaccard_vs_used"] = round(max(
        (jaccard(w, ref) for w in code_words for ref in code_refs), default=0.), 4)
    verification["within_cohort_duplicate_ids"] = len(new_ids) - len(set(new_ids))
    verification["within_cohort_duplicate_texts"] = len(new_texts) - len(set(new_texts))
    verification["all_zero"] = all(v["id_overlap"] == 0 and v["alternate_id_overlap"] == 0 and
                                   v["text_overlap"] == 0 for v in verification["sets"].values()) and \
        verification["rag_short_paragraph_overlap_with_used_prompts"] == 0
    for row in selected:
        if row["prompt_tokens"] + row["max_tokens"] > MAX_TOTAL:
            raise ValueError(f"token budget exceeded for {row['id']}")
    if not verification["all_zero"]:
        raise ValueError(json.dumps(verification, indent=1))

    # ------------------------------------------------------------- write
    a.out.mkdir(parents=True)
    with (a.out / "pool.jsonl").open("wb") as file:
        file.write(raw_pool)
        if not raw_pool.endswith(b"\n"):
            file.write(b"\n")
        for row in selected:
            file.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
    (a.out / "mixes.json").write_bytes((a.original / "mixes.json").read_bytes())
    written = (a.out / "pool.jsonl").read_bytes()
    if not written.startswith(raw_pool):
        raise ValueError("original pool bytes were not preserved")

    def pct(values):
        values = sorted(values)
        return {f"p{int(q * 100)}": values[min(len(values) - 1, int(len(values) * q))]
                for q in (0.1, 0.5, 0.9)} | {"max": values[-1]} if values else {}

    tokens_new = {cls: pct([r["prompt_tokens"] for r in selected if r["cls"] == cls]) for cls in PRIMARY}
    tokens_orig = {cls: pct([r["prompt_tokens"] for r in original_rows if r["cls"] == cls and r["split"] == "test"])
                   for cls in PRIMARY}
    manifest = {
        "purpose": ("Never-seen held-out request pool for GPU-fleet and mixed CPU+GPU physical routing "
                    "tests; class mix mirrors the primary CPU test"),
        "builder": "Phase2/data/build_gpu_holdout.py", "seed": a.seed,
        "cohort": "gpu-holdout", "split": "test",
        "primary_quota": PRIMARY, "spare_fraction": SPARE_FRACTION,
        "spare_rule": "meta.holdout_role/holdout_rank: use rank < primary_quota[cls] as the 1,000-row test",
        "achieved": plan, "achieved_by_class": dict(Counter(r["cls"] for r in selected)),
        "achieved_by_source": dict(Counter(r["source"] for r in selected)),
        "shortfall": shortfall,
        "length_rules": {"max_prompt_tokens": MAX_PROMPT, "max_prompt_plus_cap": MAX_TOTAL,
                         "summ_max_prompt_tokens": SUMM_MAX_PROMPT,
                         "chat_and_instruct_prompt_tokens": [9, MAX_TOTAL - 1024],
                         "prompt_tokens_counted_on": "the single user message, as in the original pool"},
        "selection": {"order": "seeded shuffle per source (chat: WildChat row order from chat_start)",
                      "rag_short_unanswerable_share": round(share, 4),
                      "rag_short_strata": {"unanswerable": [p_un, s_un], "answerable": [p_an, s_an]},
                      "math_gsm8k_share": round(gsm_share, 4),
                      "math_strata": {"gsm8k-platinum": [p_g, s_g], "MATH-500": [p_m, s_m]},
                      "chat_filters": ("English, not toxic, not redacted, first user turn, 9-2956 tokens, "
                                       "exact normalized-text dedup and 100-character normalized-prefix "
                                       "template dedup (the original chat rows have no repeated 100-char "
                                       "prefix)"),
                      "chat_start_offset": a.chat_start},
        "sources": {
            "rag_short": {"dataset": "rajpurkar/squad_v2", "revision": REVISIONS["rajpurkar/squad_v2"],
                          "split": "validation"},
            "rag_multihop": {"dataset": "hotpotqa/hotpot_qa", "revision": REVISIONS["hotpotqa/hotpot_qa"],
                             "config": "distractor", "split": "validation"},
            "knowledge": {"dataset": "edinburgh-dawg/mmlu-redux-2.0",
                          "revision": REVISIONS["edinburgh-dawg/mmlu-redux-2.0"], "filter": "error_type == ok"},
            "math": [{"dataset": "madrylab/gsm8k-platinum", "revision": REVISIONS["madrylab/gsm8k-platinum"]},
                     {"dataset": "HuggingFaceH4/MATH-500", "revision": REVISIONS["HuggingFaceH4/MATH-500"]}],
            "code": [{"dataset": "google-research-datasets/mbpp",
                      "revision": REVISIONS["google-research-datasets/mbpp"], "use": "unused full tasks"},
                     {"dataset": "OpenCoder-LLM/opc-sft-stage2", "config": "educational_instruct",
                      "revision": REVISIONS["OpenCoder-LLM/opc-sft-stage2"], "license": "MIT"}],
            "instruct": {"dataset": "allenai/IFBench_test", "revision": REVISIONS["allenai/IFBench_test"]},
            "chat": {"dataset": "allenai/WildChat-1M", "repository_sha_at_collection": REVISIONS["allenai/WildChat-1M"],
                     "viewer_api": VIEWER_API, "start_offset": a.chat_start, "page_sha256": chat_pages},
            "rag_long": {"dataset": "dgslibisey/MuSiQue", "revision": REVISIONS["dgslibisey/MuSiQue"],
                         "file": "musique_ans_v1.0_dev.jsonl"},
            "summ": {"dataset": "abisee/cnn_dailymail", "revision": REVISIONS["abisee/cnn_dailymail"],
                     "config": "3.0.0", "split": "test"},
            "tool": {"dataset": "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
                     "revision": REVISIONS["gorilla-llm/Berkeley-Function-Calling-Leaderboard"],
                     "file": "BFCL_v3_simple.json"},
        },
        "substitutions": SUBSTITUTIONS,
        "source_files": {name: {"url": FILES[name][0], "sha256": digest} for name, digest in source_sha256.items()},
        "mmlu_combined_sha256": MMLU_COMBINED_SHA256,
        "template_reproduction_of_original_rows": template_checks(src, original_rows),
        "rejections": dict(sorted(rejected.items())),
        "prompt_tokens_new": tokens_new, "prompt_tokens_original_test": tokens_orig,
        "exclusion_sets": {name: e.get("sha256") or {"files": e["files"],
                                                     "unreadable_directories": e["unreadable_directories"]}
                           for name, e in exclusions.items()},
        "original_pool_sha256": hashlib.sha256(raw_pool).hexdigest(),
        "pool_sha256": hashlib.sha256(written).hexdigest(),
        "mixes_sha256": sha256_file(a.out / "mixes.json"),
        "tokenizer_sha256": sha256_file(a.tokenizer),
        "rows": {"original": len(original_rows), "new": len(selected), "total": len(original_rows) + len(selected)},
    }
    (a.out / "disjoint-verification.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    manifest["disjoint_verification_sha256"] = sha256_file(a.out / "disjoint-verification.json")
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                         encoding="utf-8")
    return {"achieved": manifest["achieved_by_class"], "shortfall": shortfall,
            "pool_sha256": manifest["pool_sha256"], "all_zero": verification["all_zero"]}


def main():
    phase2 = ROOT / "models" / "phase2"
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--original", type=Path, default=ROOT / "Phase2" / "data" / "workloads")
    parser.add_argument("--tokenizer", type=Path, default=phase2 / "workload-expansion-sources" / "qwen-tokenizer.json")
    parser.add_argument("--sources", type=Path, default=phase2 / "gpu-holdout-source")
    parser.add_argument("--out", type=Path, default=phase2 / "workloads-gpu-holdout-20261127")
    parser.add_argument("--exclude-pool", type=Path, action="append",
                        default=[phase2 / "workloads-secondary-chat" / "pool.jsonl"])
    parser.add_argument("--exclude-prompts", type=Path, action="append",
                        default=[phase2 / "length-extension-20261127" / "prompts.jsonl",
                                 phase2 / "length-extension2-20261127" / "prompts.jsonl"])
    parser.add_argument("--plan-root", type=Path, default=phase2)
    parser.add_argument("--chat-start", type=int, default=200000)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--download", action="store_true", help="fetch missing pinned source files")
    a = parser.parse_args()
    if a.chat_start < 200000 or a.chat_start % 100:
        raise ValueError("WildChat rows before 200000 overlap earlier cohorts; use a page-aligned offset")
    a.original, a.tokenizer, a.sources, a.out, a.plan_root = (
        p.resolve() for p in (a.original, a.tokenizer, a.sources, a.out, a.plan_root))
    a.exclude_pool = [p.resolve() for p in a.exclude_pool]
    a.exclude_prompts = [p.resolve() for p in a.exclude_prompts]
    if a.download:
        download(a.sources)
    print(json.dumps(build(a), indent=2))


if __name__ == "__main__":
    main()
