"""Measure vote agreement of the post-update pair at each visited coordinate."""
import json
from collections import Counter
from pathlib import Path

from vllm import LLM
from vllm.lora.request import LoRARequest

import run_rzero as train

root = Path(__file__).resolve().parent / "diagonal"
root.mkdir(exist_ok=True)
train.OUT = root
plan = [dict(step=i, challenger=i, solver=i, directory=f"round{i+1}") for i in range(5)]
engine = LLM(model=str(train.MODEL), dtype="bfloat16", enable_lora=True,
             max_lora_rank=16, max_model_len=3072, max_num_seqs=64,
             gpu_memory_utilization=0.75, enforce_eager=True, seed=1042)
prompt = train.chat(train.CHALLENGER_SYSTEM, "Generate one new math question now.")
requests = {}
question_pools = {}
summary = []
for node in plan:
    step = node["step"]
    directory = root.parent.parent / node["directory"]
    for role in ("challenger", "solver"):
        path = (directory / f"{role}_2" / role).resolve()
        if path not in requests:
            number = len(requests) + 1
            requests[path] = LoRARequest(f"observed_{number}", number, str(path))
    challenger = (directory / "challenger_2" / "challenger").resolve()
    solver = (directory / "solver_2" / "solver").resolve()
    if challenger not in question_pools:
        _, pool = train.collect_questions(engine, prompt, 20, f"observation_questions_{step}",
                                          requests[challenger])
        question_pools[challenger] = [q for _, q in pool]
    questions = question_pools[challenger]
    responses = train.rollout(engine, [train.chat(train.SOLVER_SYSTEM, q) for q in questions],
                              f"observation_votes_{step}", requests[solver], n=train.VOTES)
    rows = []
    for question, item in zip(questions, responses, strict=True):
        label, votes = train.consensus(item.outputs)
        rows.append(dict(question=question, label=label, votes=votes, retained=3 <= votes <= 7))
    (root / f"step{step}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    summary.append(dict(**node, candidates=len(rows),
                        modal_agreement=sum(r["votes"] for r in rows)/(len(rows)*train.VOTES),
                        pass_rate=sum(r["retained"] for r in rows)/len(rows),
                        votes=dict(Counter(r["votes"] for r in rows))))
    (root / "observation.json").write_text(json.dumps(summary, indent=2))
