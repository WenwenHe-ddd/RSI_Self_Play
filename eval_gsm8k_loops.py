"""Paired GSM8K evaluation of the base model and five Solver checkpoints."""
import argparse
import os
import json
import random
import re
import time
from pathlib import Path

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

from run_rzero import MODEL, SOLVER_SYSTEM, ParallelGenerator, answer_key, chat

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

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, default=Path("."))
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--gpus", type=int, default=1)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    if args.gpus > 1:
        if devices is None:
            from torch.cuda import device_count
            devices = ",".join(map(str, range(device_count())))
        devices = devices.split(",")
        if args.gpus > len(devices):
            parser.error("--gpus exceeds the number of visible devices")
        os.environ["CUDA_VISIBLE_DEVICES"] = devices[0]
    data = [json.loads(line) for line in Path("gsm8k_eval/test.jsonl").read_text().splitlines()]
    indices = list(range(len(data))) if args.full else sorted(random.Random(42).sample(range(len(data)), 100))
    config = dict(model=str(MODEL), dtype="bfloat16", enable_lora=True,
                  max_lora_rank=16, max_model_len=3072, max_num_seqs=64,
                  gpu_memory_utilization=0.75, enforce_eager=True, seed=42)
    engine = ParallelGenerator(devices[:args.gpus], config) if args.gpus > 1 else LLM(**config)
    try:
        evaluate(engine, args, data, indices)
    finally:
        if args.gpus > 1:
            engine.close()


def evaluate(engine, args, data, indices):
    out = args.experiment / ("gsm8k_full" if args.full else "gsm8k_loops")
    out.mkdir(exist_ok=True)
    questions = [data[i] for i in indices]
    prompts = [chat(SOLVER_SYSTEM, row["question"]) for row in questions]
    params = SamplingParams(temperature=0, max_tokens=2048,
                            stop=["<|im_end|>", "<|endoftext|>"])
    summary = {}
    comparison = {}
    reuse_base = not args.full and args.experiment == Path(".")
    if reuse_base:
        base = [json.loads(line) for line in Path("gsm8k_eval/base.jsonl").read_text().splitlines()]
        assert [row["index"] for row in base] == indices
        comparison["base"] = {row["index"]: row["correct"] for row in base}
        summary["base"] = json.loads(Path("gsm8k_eval/summary.json").read_text())["base"]
    for n in range(1 if reuse_base else 0, args.rounds + 1):
        name = f"round{n}" if n else "base"
        request = None
        if n:
            adapter = args.experiment / name / "solver_2" / "solver"
            request = LoRARequest(name, n, str(adapter.resolve()))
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
        if n:
            summary[name]["wrong_to_right"] = sum(not comparison["base"][i] and comparison[name][i] for i in indices)
            summary[name]["right_to_wrong"] = sum(comparison["base"][i] and not comparison[name][i] for i in indices)
        print(name, summary[name], flush=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
