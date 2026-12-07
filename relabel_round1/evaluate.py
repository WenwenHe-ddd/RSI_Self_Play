import json
from collections import Counter
from pathlib import Path

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

from run_rzero import MODEL, SOLVER_SYSTEM, chat, consensus

out = Path("relabel_round1")
items = [(i, row) for i, row in enumerate(
    json.loads(Path("round1/candidates.json").read_text()), 1) if row["retained"]]
assert len(items) == 36
prompts = [chat(SOLVER_SYSTEM, row["question"]) for _, row in items]
engine = LLM(model=str(MODEL), dtype="bfloat16", enable_lora=True, max_lora_rank=16,
             max_model_len=3072, max_num_seqs=64, gpu_memory_utilization=0.75,
             enforce_eager=True, seed=42)
params = SamplingParams(n=10, temperature=1, top_p=0.99, max_tokens=2048,
                        stop=["<|im_end|>", "<|endoftext|>"], seed=42)
summary = {}
for number in range(6):
    name = "base_repeat" if number == 0 else f"round{number}"
    request = None if number == 0 else LoRARequest(name, number, str(
        Path(f"round{number}/solver_2/solver").resolve()))
    outputs = engine.generate(prompts, params, lora_request=request, use_tqdm=False)
    rows = []
    from run_rzero import answer_key
    for (i, original), response in zip(items, outputs, strict=True):
        assert len(response.outputs) == 10
        label, votes = consensus(response.outputs)
        all_votes = Counter(key for sample in response.outputs if (key := answer_key(sample.text)))
        rows.append(dict(index=i, question=original["question"], original_label=original["label"],
                         original_votes=original["votes"], label=label, votes=votes, counts=dict(all_votes),
                         tied=sum(count == votes for count in all_votes.values()) > 1,
                         retained=3 <= votes <= 7))
    (out / f"{name}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    summary[name] = dict(same=sum(r["label"]==r["original_label"] for r in rows),
                         changed=sum(r["label"] is not None and r["label"]!=r["original_label"] for r in rows),
                         no_label=sum(r["label"] is None for r in rows),
                         ties=sum(r["tied"] for r in rows),
                         retained=sum(r["retained"] for r in rows),
                         changed_retained=sum(r["retained"] and r["label"]!=r["original_label"] for r in rows),
                         mean_votes=sum(r["votes"] for r in rows)/len(rows))
    print(name, summary[name], flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
