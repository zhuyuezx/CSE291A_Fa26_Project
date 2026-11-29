"""Copy a matched prefix of live training journals for offline development.

The source journals keep growing while this command runs. Only the first
``count`` successful, consecutively numbered requests on every worker are
copied; a snapshot never contains a partially written last record.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil


WORKERS = ("C1", "C2", "C3")


def prefix(path: Path, worker: str, count: int, plan: dict) -> list[str]:
    result = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if len(result) == count:
                break
            row = json.loads(line)
            index = len(result)
            if (row["worker"] != worker or row["request_id"] != index
                    or row["workload"] != plan["new_requests"][index]["id"]
                    or not row["ok"]):
                raise ValueError(f"Unmatched or failed request {index} on {worker}")
            result.append(line)
    if len(result) != count:
        raise ValueError(f"{worker} has {len(result)} complete records; need {count}")
    return result


def snapshot(source: Path, destination: Path, plan_path: Path, count: int) -> dict:
    if not 1 <= count <= 666 or destination.exists():
        raise ValueError("Choose a count from 1 to 666 and a new destination")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if manifest["plan_sha256"] != hashlib.sha256(plan_path.read_bytes()).hexdigest():
        raise ValueError("Source manifest does not match the training plan")
    records = {worker: prefix(source / worker / "requests.jsonl", worker, count, plan)
               for worker in WORKERS}
    destination.mkdir(parents=True)
    shutil.copy2(source / "manifest.json", destination / "manifest.json")
    for worker, lines in records.items():
        target = destination / worker
        target.mkdir()
        shutil.copy2(source / worker / "preflight.json", target / "preflight.json")
        (target / "requests.jsonl").write_text("".join(lines), encoding="utf-8")
    details = {"count_per_worker": count, "source": str(source),
               "plan_sha256": manifest["plan_sha256"],
               "journal_sha256": {worker: hashlib.sha256(
                   (destination / worker / "requests.jsonl").read_bytes()).hexdigest()
                   for worker in WORKERS}}
    (destination / "snapshot.json").write_text(
        json.dumps(details, indent=2) + "\n", encoding="utf-8")
    return details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    args = parser.parse_args()
    print(snapshot(args.source, args.destination, args.plan, args.count))


if __name__ == "__main__":
    main()
