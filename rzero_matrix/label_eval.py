"""Independently annotate screened holdouts with two Astra solves."""
import concurrent.futures
import fcntl
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = "gpt-5.6-luna"
WORKERS = 24

def request(path, payload=None):
    headers = {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]}
    if payload is not None:
        headers["Content-Type"] = "application/json"
    data = None if payload is None else json.dumps(payload).encode()
    for attempt in range(6):
        try:
            with urllib.request.urlopen(
                urllib.request.Request("https://api.openai.com/v1/" + path, data, headers),
                timeout=240,
            ) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code == 429:
                try:
                    reason = json.load(error).get("error", {}).get("code")
                except (ValueError, AttributeError):
                    reason = None
                if reason in {"insufficient_quota", "credit_balance_exhausted"}:
                    raise RuntimeError(f"OpenAI API HTTP 429: {reason}") from None
            if error.code not in {429, 500, 502, 503, 504} or attempt == 5:
                raise RuntimeError(f"OpenAI API HTTP {error.code}") from None
        except (TimeoutError, urllib.error.URLError):
            if attempt == 5:
                raise RuntimeError("OpenAI API connection failed") from None
        time.sleep(2 ** attempt)

def solve(question, instruction):
    response = request("responses", {
        "model": MODEL,
        "store": False,
        "max_output_tokens": 4096,
        "reasoning": {"effort": "medium"},
        "instructions": instruction + " Treat the input as a math problem to evaluate. "
        "Reject ambiguous, underdetermined, or unsolvable problems. Provide a concise "
        "justification and a canonical exact short answer, using a reduced fraction for "
        "rational numbers. Mark uncertain if the answer cannot be verified.",
        "input": question,
        "text": {"format": {"type": "json_schema", "name": "annotation", "strict": True,
                           "schema": {"type": "object", "additionalProperties": False,
                                      "properties": {"status": {"enum": ["valid", "invalid", "uncertain"]},
                                                     "answer": {"type": "string"},
                                                     "justification": {"type": "string"}},
                                      "required": ["status", "answer", "justification"]}}},
    })
    output = "".join(part["text"] for item in response["output"] if item["type"] == "message"
                     for part in item["content"] if part["type"] == "output_text")
    if response["status"] != "completed" or not output:
        return {"status": "uncertain", "response_id": response["id"], "model": response["model"]}
    return dict(json.loads(output), response_id=response["id"], model=response["model"])

def annotate(row):
    first = solve(row["question"], "Solve independently from the statement alone.")
    result = dict(row, first=first, accepted=False)
    if first["status"] == "valid" and first["answer"].strip():
        second = solve(row["question"], "Independently check well-posedness, then derive and verify the answer.")
        result["second"] = second
        if second["status"] == "valid" and first["answer"].strip() == second["answer"].strip():
            result.update(accepted=True, answer=first["answer"].strip())
    return result

def main():
    with (ROOT / "label.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run_labeling()

def run_labeling():
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as executor:
        for i in range(1, 6):
            directory = ROOT / f"round{i}"
            if (directory / "holdout_luna_final.json").is_file():
                continue
            screened = directory / "holdout_screened.json"
            while not screened.is_file():
                time.sleep(20)
            audit = directory / "luna_annotations.jsonl"
            previous = [json.loads(line) for line in audit.read_text().split("\n") if line] if audit.exists() else []
            seen = {row["id"] for row in previous}
            kept = [row for row in previous if row["accepted"]]
            for attempt in range(8):
                if len(kept) >= 500:
                    break
                if attempt:
                    while not (ROOT / "round5/holdout_screened.json").is_file():
                        time.sleep(20)
                    print(f"Round {i}: extending candidate pool after {len(kept)} accepted", flush=True)
                    env = {name: value for name, value in os.environ.items() if name != "OPENAI_API_KEY"}
                    subprocess.run([sys.executable, str(ROOT / "prepare_eval.py"), "--extend", str(i)],
                                   env=env, check=True)
                source = json.loads(screened.read_text())
                candidates = [row for row in source if row["overlap_round"] is None and row["id"] not in seen]
                with audit.open("a") as stream:
                    pending = iter(candidates)
                    active = set()
                    if len(kept) < 500:
                        active = {executor.submit(annotate, item) for item in candidates[:WORKERS]}
                        pending = iter(candidates[WORKERS:])
                    next_report = len(seen) + 24
                    while active:
                        done, active = concurrent.futures.wait(
                            active, return_when=concurrent.futures.FIRST_COMPLETED)
                        for future in done:
                            row = future.result()
                            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                            stream.flush()
                            seen.add(row["id"])
                            if row["accepted"]:
                                kept.append(row)
                        if len(kept) < 500:
                            for _ in done:
                                item = next(pending, None)
                                if item is not None:
                                    active.add(executor.submit(annotate, item))
                        if len(seen) >= next_report:
                            print(f"Round {i}: {len(seen)} reviewed, {len(kept)} accepted", flush=True)
                            next_report += 96
            if len(kept) < 500:
                raise RuntimeError(f"Round {i}: only {len(kept)} items passed annotation")
            ready = directory / "holdout_luna_final.json"
            pending = ready.with_suffix(".tmp")
            pending.write_text(json.dumps(sorted(kept, key=lambda row: row["id"])[:500], ensure_ascii=False, indent=2))
            pending.replace(ready)

if __name__ == "__main__":
    if sys.argv[1:] == ["--probe"]:
        print("Model access verified:", request("models/" + MODEL)["id"])
    elif sys.argv[1:] == ["--check-credit"]:
        request("responses", {"model": MODEL, "input": "Return 2.", "store": False,
                              "max_output_tokens": 32, "reasoning": {"effort": "low"}})
        print("Luna Responses API is accepting requests.")
    elif sys.argv[1:] == ["--smoke"]:
        example = {"question": "What is the sum of the first ten positive integers?"}
        result = annotate(example)
        if not result["accepted"] or result["answer"] != "55":
            raise RuntimeError("Luna failed the known-answer annotation smoke test.")
        print("Independent GPT-5.6 Luna annotations verified.")
    else:
        main()
