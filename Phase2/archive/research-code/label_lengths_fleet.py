"""Label training-only extension prompts on several llama.cpp workers in parallel.

Standalone (requests only), for the router host. One thread per endpoint
pulls prompts from a shared queue, uses the frozen greedy settings and each
prompt's cap, and appends one JSON line per completed prompt (thread-safe,
resumable). IDs already present in any --skip file are not labeled. Prompts
are taken in the given class order, so different hosts can work from
different ends of the list.
"""

import argparse
import json
from pathlib import Path
from queue import Empty, Queue
import threading
import time

import requests

GENERATION = {"temperature": 0, "seed": 0, "chat_template_kwargs": {"enable_thinking": False}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--endpoint", action="append", required=True, help="NAME=URL")
    parser.add_argument("--skip", type=Path, action="append", default=[])
    parser.add_argument("--order", default="code,chat-reverse,instruct")
    parser.add_argument("--timeout", type=float, default=900)
    a = parser.parse_args()
    # Split on "\n" only: str.splitlines() also breaks on U+2028/U+0085 etc.,
    # which occur inside JSON strings of some WildChat/Dolly prompts.
    rows = [json.loads(line) for line in a.prompts.read_text(encoding="utf-8").split("\n")
            if line.strip()]
    done = set()
    for path in [*a.skip, a.out]:
        if path.exists():
            done |= {json.loads(line)["id"] for line in path.read_text(encoding="utf-8").split("\n")
                     if line.strip()}
    ordered = []
    for part in a.order.split(","):
        cls, _, rev = part.partition("-")
        group = sorted((r for r in rows if r["cls"] == cls), key=lambda r: r["id"],
                       reverse=rev == "reverse")
        ordered += [r for r in group if r["id"] not in done]
    work = Queue()
    for r in ordered:
        work.put(r)
    lock = threading.Lock()
    print(f"{len(ordered)} prompts to label; {len(done)} already done", flush=True)

    def worker(name, url):
        while True:
            try:
                item = work.get_nowait()
            except Empty:
                return
            body = {"messages": item["messages"], "max_tokens": item["max_tokens"],
                    "stream": False, "cache_prompt": False, **GENERATION}
            started = time.perf_counter()
            try:
                response = requests.post(url.rstrip("/") + "/v1/chat/completions", json=body,
                                         timeout=a.timeout)
                response.raise_for_status()
                data = response.json()
            except requests.RequestException as exc:
                print(f"{name} failed {item['id']}: {exc}", flush=True)
                continue
            row = {"id": item["id"], "cls": item["cls"], "max_tokens": item["max_tokens"],
                   "prompt_tokens": item["prompt_tokens"],
                   "output_tokens": data["usage"]["completion_tokens"],
                   "prompt_tokens_worker": data["usage"]["prompt_tokens"],
                   "finish_reason": data["choices"][0].get("finish_reason"),
                   "worker": name, "wall_s": time.perf_counter() - started}
            with lock:
                with a.out.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row) + "\n")
            print(name, item["cls"], item["id"], row["output_tokens"], round(row["wall_s"], 1),
                  flush=True)

    threads = [threading.Thread(target=worker, args=tuple(spec.split("=", 1)))
               for spec in a.endpoint]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print("done", flush=True)


if __name__ == "__main__":
    main()
