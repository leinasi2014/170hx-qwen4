"""Exercise single-slot Qwen4 cache extension against an idle Seppia worker."""

import argparse
import json
import time
import urllib.request


def request(base, path, data=None):
    req = urllib.request.Request(
        base.rstrip("/") + path,
        data=None if data is None else json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as response:
        return json.load(response)


def check_idle(args):
    if args.router:
        workers = request(args.router, "/health")["workers"]
        worker = next(w for w in workers if w["name"] == args.name)
        if any(w["waiting"] or not w["healthy"] for w in workers) or worker["in_flight"]:
            raise SystemExit("Deferred due to router activity or degraded capacity")
    stats = request(args.worker, "/v1/stats")
    if stats["max_batch"] != 1 or stats["active_slots"] or stats["queue"]["waiting"]:
        raise SystemExit("Requires an idle single-slot worker")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", help="Direct worker base URL")
    parser.add_argument("--router", help="Optional router base URL")
    parser.add_argument("--name", help="Worker name in router health")
    args = parser.parse_args()
    if bool(args.router) != bool(args.name):
        parser.error("--router and --name must be supplied together")
    check_idle(args)
    model = request(args.worker, "/health")["model"]
    dataset = "".join(f"Line {i} is ready.\n" for i in range(3800))
    prompt = (
        f"Test dataset:\n{dataset}\nIgnore the dataset. Write the numbers 1 to 45 "
        "in order separated by commas. Only output those numbers."
    )
    messages = [{"role": "user", "content": prompt}]
    expected = ",".join(map(str, range(1, 46)))
    for turn in range(4):
        time.sleep(1.25 if turn else 0.3)
        check_idle(args)
        data = {
            "model": model,
            "messages": messages,
            "temperature": 0,
            "enable_thinking": False,
            "stream": False,
            "max_tokens": 200,
        }
        result = request(args.worker, "/v1/chat/completions", data)
        choice = result["choices"][0]
        usage = result["usage"]
        miss = usage["prompt_cache_miss_tokens"]
        output = choice["message"]["content"] or ""
        correct = "".join(output.split()) == expected
        print(turn, usage["prompt_tokens"], miss, usage["completion_tokens"],
              choice["finish_reason"], correct, flush=True)
        if choice["finish_reason"] != "stop" or not correct:
            raise SystemExit("Incorrect or truncated output")
        if turn and not 9 <= miss <= 64:
            raise SystemExit("Short prefill path was not exercised")
        followup = (
            "Please repeat the exact same list in the same format with no further "
            "explanation and with no extra text. " + "Thank you. " * turn
        )
        messages.append({"role": "assistant", "content": output})
        messages.append({"role": "user", "content": followup})


if __name__ == "__main__":
    main()
