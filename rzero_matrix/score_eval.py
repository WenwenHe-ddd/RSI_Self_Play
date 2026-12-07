"""Score all five Solvers on identical questions in each Challenger row."""
import argparse
import json
from pathlib import Path

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

import run_rzero as train

root = Path(__file__).resolve().parent
rounds = range(1, 6)
parser = argparse.ArgumentParser()
parser.add_argument("--available", action="store_true", help="Score only rows with finished Luna labels")
args = parser.parse_args()
engine = LLM(model=str(train.MODEL), dtype="bfloat16", enable_lora=True, max_lora_rank=16,
             max_model_len=3072, max_num_seqs=64, gpu_memory_utilization=0.75,
             enforce_eager=True, seed=8242)
greedy = SamplingParams(temperature=0, max_tokens=train.MAX_ANSWER,
                        stop=["<|im_end|>", "<|endoftext|>"])
requests = {i: LoRARequest(f"solver_{i}", i, str(root / f"round{i}/solver_2/solver")) for i in rounds}
for i in rounds:
    directory = root / f"round{i}"
    ready = directory / "holdout_luna_scored.json"
    if ready.is_file():
        continue
    labels = directory / "holdout_luna_final.json"
    if args.available and not labels.is_file():
        continue
    train.OUT = directory
    rows = json.loads(labels.read_text())
    prompts = [train.chat(train.SOLVER_SYSTEM, row["question"]) for row in rows]
    for row in rows:
        row["solvers"] = {}
    for j in rounds:
        results = engine.generate(prompts, greedy, lora_request=requests[j])
        for row, result in zip(rows, results, strict=True):
            output = result.outputs[0].text
            key = train.answer_key(output)
            target = train.answer_key(r"\boxed{" + row["answer"] + "}")
            row["solvers"][str(j)] = dict(output=output, answer=key, correct=bool(key and key == target))
    pending = ready.with_suffix(".tmp")
    pending.write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    pending.replace(ready)
