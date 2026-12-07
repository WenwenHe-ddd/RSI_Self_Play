"""Paired GSM8K evaluation of the base model and the first-round Solver."""
import json
import random
import re
import time
from pathlib import Path

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

from run_rzero import MODEL, SOLVER_SYSTEM, answer_key, chat

out = Path("gsm8k_eval")
data = [json.loads(line) for line in (out / "test.jsonl").read_text().splitlines()]
indices = sorted(random.Random(42).sample(range(len(data)), 100))
questions = [data[i] for i in indices]
prompts = [chat(SOLVER_SYSTEM, row["question"]) for row in questions]
numeric = re.compile(r"[+-]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?:/\d+)?")

def prediction(text):
    boxed = answer_key(text.replace(",", ""))
    if boxed is not None:
        return boxed
    matches = re.findall(r"(?:####|(?:final\s+)?answer\s*(?:is|:))\s*\$?\s*(" + numeric.pattern + r")",
                         text, re.IGNORECASE)
    if matches:
        return answer_key(r"\boxed{" + matches[-1].replace(",", "") + "}")
    return None

engine = LLM(model=str(MODEL), dtype="bfloat16", enable_lora=True,
             max_lora_rank=16, max_model_len=3072, max_num_seqs=64,
             gpu_memory_utilization=0.75, enforce_eager=True, seed=42)
params = SamplingParams(temperature=0, max_tokens=2048,
                        stop=["<|im_end|>", "<|endoftext|>"])
summary = {}
comparison = {}
out = Path("rzero_path_seed43/gsm8k")
base = [json.loads(line) for line in Path("gsm8k_eval/base.jsonl").read_text().splitlines()]
assert [row["index"] for row in base] == indices
comparison["base"] = {row["index"]: row["correct"] for row in base}
summary["base"] = json.loads(Path("gsm8k_eval/summary.json").read_text())["base"]
plan = json.loads(Path("rzero_path_seed43/path.json").read_text())
evaluated = {}
for node in plan:
    n = node["step"] + 1
    name = f"step{node['step']}"
    path = (Path("rzero_path_seed43") / node["directory"] / "solver_2/solver").resolve()
    if node["shared_round"] is not None:
        original = f"round{node['shared_round']}"
        data_file = Path("gsm8k_loops") / f"{original}.jsonl"
        previous_rows = [json.loads(line) for line in data_file.read_text().splitlines()]
        assert [row["index"] for row in previous_rows] == indices
        (out / f"{name}.jsonl").write_bytes(data_file.read_bytes())
        summary[name] = json.loads(Path("gsm8k_loops/summary.json").read_text())[original]
        evaluated[path] = name
    elif path in evaluated:
        previous = evaluated[path]
        (out / f"{name}.jsonl").write_bytes((out / f"{previous}.jsonl").read_bytes())
        summary[name] = summary[previous]
    else:
        request = LoRARequest(name, n, str(path))
        started = time.perf_counter()
        responses = engine.generate(prompts, params, lora_request=request, use_tqdm=False)
        rows = []
        for index, question, response in zip(indices, questions, responses, strict=True):
            sample = response.outputs[0]
            gold = answer_key(r"\boxed{" + question["answer"].split("####")[-1].replace(",", "") + "}")
            answer = prediction(sample.text)
            rows.append(dict(index=index, gold=gold, prediction=answer, correct=answer == gold,
                             truncated=sample.finish_reason == "length", output_tokens=len(sample.token_ids),
                             response=sample.text))
        (out / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        comparison[name] = {row["index"]: row["correct"] for row in rows}
        summary[name] = dict(correct=sum(row["correct"] for row in rows), total=len(rows),
                             unparsed=sum(row["prediction"] is None for row in rows),
                             truncated=sum(row["truncated"] for row in rows),
                             seconds=round(time.perf_counter() - started, 2))
        print(name, summary[name], flush=True)
    
        summary[name]["wrong_to_right"] = sum(not comparison["base"][i] and comparison[name][i] for i in indices)
        summary[name]["right_to_wrong"] = sum(comparison["base"][i] and not comparison[name][i] for i in indices)
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        evaluated[path] = name
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
