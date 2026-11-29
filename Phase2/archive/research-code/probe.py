"""Record application-layer transfer time and inference-process RSS."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import time

import psutil
import requests


MAX_BYTES = 1024 * 1024


def process_memory(process):
    info = process.memory_info()
    peak = getattr(info, "peak_wset", None)
    status = Path(f"/proc/{process.pid}/status")
    if status.is_file():
        with status.open(encoding="utf-8") as lines:
            for line in lines:
                if line.startswith("VmHWM:"):
                    peak = int(line.split()[1]) * 1024
                    break
    return {"rss_bytes": info.rss, "peak_rss_bytes": peak}


class Handler(BaseHTTPRequestHandler):
    def reply_json(self, record):
        body = json.dumps(record).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/memory":
            self.send_error(404)
            return
        try:
            memory = process_memory(self.server.process)
        except (OSError, psutil.Error):
            self.send_error(503, "Inference process is unavailable")
            return
        self.reply_json(memory)

    def do_POST(self):
        if self.path != "/transfer":
            self.send_error(404)
            return
        try:
            size = int(self.headers["Content-Length"])
        except (TypeError, ValueError):
            self.send_error(400, "Expected a content length")
            return
        if not 0 <= size <= MAX_BYTES:
            self.send_error(413)
            return
        self.connection.settimeout(10)
        try:
            payload = self.rfile.read(size)
        except TimeoutError:
            self.send_error(408, "Timed out reading request body")
            return
        if len(payload) != size:
            self.send_error(400, "Incomplete request body")
            return
        self.reply_json({"received_bytes": size})


def serve(args):
    process = psutil.Process(args.pid)
    process_memory(process)
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        server.process = process
        print(f"Probing process {args.pid} at {args.host}:{args.port}", flush=True)
        server.serve_forever()


def sample(args):
    url = args.url.rstrip("/")
    records = []
    if args.command == "transfer":
        for size in args.sizes:
            for rep in range(args.reps):
                payload = b"x" * size
                start = time.perf_counter()
                response = requests.post(url + "/transfer", data=payload, timeout=15)
                elapsed = time.perf_counter() - start
                response.raise_for_status()
                received = response.json()["received_bytes"]
                if received != size:
                    raise ValueError(f"expected {size} bytes, received {received}")
                records.append({"payload_bytes": size, "rep": rep, "rtt_s": elapsed})
    else:
        origin = time.perf_counter()
        for rep in range(args.reps):
            time.sleep(max(0.0, origin + args.interval * rep - time.perf_counter()))
            response = requests.get(url + "/memory", timeout=15)
            response.raise_for_status()
            records.append(dict(response.json(), received_unix_s=time.time()))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"kind": args.command, "url": url, "samples": records},
                                  indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    server = commands.add_parser("serve")
    server.add_argument("--pid", required=True, type=int)
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8082)
    transfer = commands.add_parser("transfer")
    transfer.add_argument("--sizes", type=int, nargs="+", default=[0, 1024, 16384, 65536])
    memory = commands.add_parser("memory")
    memory.add_argument("--interval", type=float, default=0.5)
    for command in (transfer, memory):
        command.add_argument("--url", required=True)
        command.add_argument("--reps", type=int, default=10)
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "serve":
        serve(args)
        return
    if args.reps < 1:
        parser.error("repetitions must be positive")
    if args.command == "transfer" and any(not 0 <= s <= MAX_BYTES for s in args.sizes):
        parser.error("payload sizes must be between 0 and 1048576 bytes")
    if args.command == "memory" and (not math.isfinite(args.interval) or args.interval <= 0):
        parser.error("memory sampling interval must be finite and positive")
    sample(args)


if __name__ == "__main__":
    main()
