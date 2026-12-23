"""Check greedy Neo DFlash2 + suffix replies against plain decode and time both."""
import argparse
import http.client
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time


PROMPTS = {
    "warmup": "Hello",
    "code": "Write a Python function to merge two sorted lists in linear time. Include tests and explain the complexity.",
    "math": "A cyclist rides 30 km uphill at 15 km/h and returns at 45 km/h. Explain the average speed calculation step by step.",
    "story": "Write a short story about a lighthouse keeper who hears an unfamiliar ship on the radio.",
}


HOLDOUT = {
    "cache": "Implement a least recently used cache with get and put in JavaScript. Explain its time and space complexity.",
    "squares": "List the first twenty square numbers with each equation on its own line. Then explain how the differences change.",
    "train": "Write the opening of a mystery set aboard an overnight train in the Alps.",
}


def measure_first_text(port, idle, mode):
    """Time to first nonempty text delta, excluding role and empty chunks."""
    time.sleep(idle)
    for name in ("code", "story"):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
        body = dict(model="neo", messages=[dict(role="user", content=PROMPTS[name])],
                    temperature=0, max_tokens=4, stream=True)
        try:
            start = time.monotonic()
            conn.request("POST", "/v1/chat/completions", json.dumps(body),
                         {"Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(response.read())
            for line in response:
                if not line.startswith(b"data: {"):
                    continue
                delta = json.loads(line[6:])["choices"][0]["delta"]
                if delta.get("content") or delta.get("reasoning_content"):
                    elapsed = time.monotonic() - start
                    print(f"{mode} {name} first text in {elapsed:.3f}s", flush=True)
                    response.read()
                    break
            else:
                raise RuntimeError("Stream ended without text")
        finally:
            conn.close()


def report_acceptance(lines):
    # Exclude warmup. Tree rows include unselected siblings, so report both
    # selected rows per proposal and how often the walk advances at all.
    samples = []
    branches = []
    for line in lines[1:]:
        match = re.search(r"dflash2 (\d+)/(\d+) acc, (\d+)/(\d+) first hits, lookup (\d+)/(\d+) acc", line)
        if match:
            samples.append(tuple(map(int, match.groups())))
        root = re.search(r"root alternatives (\d+)/(\d+) hit, (\d+) omitted matches", line)
        if root:
            branches.append(tuple(map(int, root.groups())))
    if not samples:
        return
    accepted, drafted, hits, passes, copies, lookups = map(sum, zip(*samples))
    if passes and drafted:
        print(f"DFlash2 accepted {accepted}/{drafted} rows ({accepted / drafted:.1%}), "
              f"advanced on {hits}/{passes} passes ({hits / passes:.1%}), "
              f"{accepted / passes:.2f} accepted tokens per draft verification")
    if branches:
        recovered, checked, omitted = map(sum, zip(*branches))
        print(f"Alternate first tokens matched on {recovered} of {checked} verified branches. "
              f"Unverified alternatives matched on {omitted} missed passes.")
    if lookups:
        print(f"Lookup accepted {copies}/{lookups} rows ({copies / lookups:.1%})")


def run(args, draft, mode, server):
    cmd = [server, args.model, "--name", "neo", "--ctx", "4096", "--slots", "1",
           "--host", "127.0.0.1", "--port", "0"]
    if draft:
        cmd.extend(["--dflash", draft])
    env = {k: v for k, v in os.environ.items() if not k.startswith("INK_")}
    if args.ram_mb:
        env["INK_RAM_MB"] = str(args.ram_mb)
    replies = {}
    durations = []
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "server.log"
        with log.open("w") as out:
            launch = time.monotonic()
            proc = subprocess.Popen(cmd, stderr=out, env=env)
        try:
            deadline = time.monotonic() + 120
            while True:
                text = log.read_text()
                match = re.search(r"listening on http://127\.0\.0\.1:(\d+)", text)
                if match:
                    break
                if proc.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(text or "Server startup timed out")
                time.sleep(0.05)
            if draft and "suffix+dflash2" not in text:
                raise RuntimeError(text)
            if args.ttft_idle is not None:
                print(f"{mode} listening after {time.monotonic() - launch:.3f}s", flush=True)
                measure_first_text(int(match[1]), args.ttft_idle, mode)
                return
            prompts = {"warmup": PROMPTS["warmup"], **HOLDOUT} if args.holdout else PROMPTS
            for name, prompt in prompts.items():
                conn = http.client.HTTPConnection("127.0.0.1", int(match[1]), timeout=120)
                body = dict(model="neo", messages=[dict(role="user", content=prompt)],
                            temperature=0, max_tokens=8 if name == "warmup" else args.tokens)
                try:
                    start = time.monotonic()
                    conn.request("POST", "/v1/chat/completions", json.dumps(body),
                                 {"Content-Type": "application/json"})
                    response = conn.getresponse()
                    data = json.loads(response.read())
                    wall = time.monotonic() - start
                finally:
                    conn.close()
                if response.status != 200:
                    raise RuntimeError(data)
                count = data["usage"]["completion_tokens"]
                replies[name] = (count, data["choices"])
                if name != "warmup":
                    durations.append(wall)
                print(f"{mode} {name} {count} tokens in {wall:.3f}s including prefill", flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        lines = [line for line in log.read_text().splitlines() if "generated in" in line]
        for line in lines:
            print(line)
        if len(lines) != len(replies):
            raise RuntimeError(f"Expected {len(replies)} generation records, got {len(lines)}")
        records = [re.search(r"(\d+) generated in ([0-9.]+)s", line) for line in lines[1:]]
        if not all(records):
            raise RuntimeError("Missing server decode timing")
        tokens = sum(int(record[1]) for record in records)
        decode = sum(float(record[2]) for record in records)
        elapsed = sum(durations)
        if any(float(record[2]) > wall + 0.1 for record, wall in zip(records, durations)):
            # On macOS the server clock can include sleep while Python's
            # monotonic clock excludes it. Keep checking replies in either case.
            print(f"{mode} server timing exceeds client duration, skipping decode rate. "
                  f"Client measured {tokens / elapsed:.2f} tok/s including prefill")
        elif decode > 0:
            print(f"{mode} aggregate {tokens / decode:.2f} decode tok/s, "
                  f"{tokens / elapsed:.2f} tok/s including prefill")
        if draft:
            report_acceptance(lines)
    return replies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("draft", type=Path)
    parser.add_argument("--server", type=Path, default=Path(".build/release/ink-server"))
    parser.add_argument("--baseline-server", type=Path,
                        help="Compare against this hybrid server instead of plain decode")
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--ram-mb", type=int, help="Stream experts under this INK_RAM_MB budget")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--holdout", action="store_true", help="Use the second set of decode prompts")
    mode.add_argument("--ttft-idle", type=float, metavar="SECONDS",
                        help="Measure streamed hybrid TTFT only, after this idle interval")
    args = parser.parse_args()
    if args.ttft_idle is not None:
        if args.ttft_idle < 0:
            parser.error("--ttft-idle must be nonnegative")
        if args.baseline_server:
            parser.error("--baseline-server requires a decode run")
        run(args, args.draft, "hybrid", args.server)
        return
    if args.baseline_server:
        # Running both sets gives baseline/candidate then candidate/baseline.
        runs = [("baseline", args.baseline_server), ("candidate", args.server)]
        if args.holdout:
            runs.reverse()
        first, second = [run(args, args.draft, mode, server) for mode, server in runs]
    else:
        first = run(args, None, "plain", args.server)
        second = run(args, args.draft, "hybrid", args.server)
    mismatches = [name for name in first if first[name] != second[name]]
    if mismatches:
        raise SystemExit("Greedy response mismatch in " + ", ".join(mismatches))
    print("All response choices and completion token counts match.")


if __name__ == "__main__":
    main()
