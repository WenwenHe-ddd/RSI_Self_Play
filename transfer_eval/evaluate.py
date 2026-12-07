import json
import time
from pathlib import Path

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

from run_rzero import MODEL, SOLVER_SYSTEM, answer_key, chat

out = Path("transfer_eval")
engine = LLM(model=str(MODEL), dtype="bfloat16", enable_lora=True,
             max_lora_rank=16, max_model_len=3072, max_num_seqs=64,
             gpu_memory_utilization=0.75, enforce_eager=True, seed=42)
params = SamplingParams(temperature=0, max_tokens=2048,
                        stop=["<|im_end|>", "<|endoftext|>"])
summary = {"1": json.loads(Path("round1_transfer_eval/summary.json").read_text())}
for source, expected in [(2, 38), (3, 25), (4, 36)]:
    data = json.loads(Path(f"round{source}/candidates.json").read_text())
    items = [(index, row) for index, row in enumerate(data, 1) if row["retained"]]
    assert len(items) == expected and all(row["label"] for _, row in items)
    prompts = [chat(SOLVER_SYSTEM, row["question"]) for _, row in items]
    summary[str(source)] = {}
    for number in range(source + 1, 6):
        start = time.perf_counter()
        path = Path(f"round{number}/solver_2/solver").resolve()
        request = LoRARequest(f"round{number}", number, str(path))
        outputs = engine.generate(prompts, params, lora_request=request, use_tqdm=False)
        results = []
        for (index, item), output in zip(items, outputs, strict=True):
            sample = output.outputs[0]
            prediction = answer_key(sample.text)
            results.append(dict(candidate_index=index, question=item["question"],
                                pseudo_label=item["label"], original_votes=item["votes"],
                                prediction=prediction, match=prediction == item["label"],
                                truncated=sample.finish_reason == "length", response=sample.text))
        (out / f"round{source}_to_{number}.jsonl").write_text("".join(
            json.dumps(row, ensure_ascii=False) + "\n" for row in results))
        matches = sum(row["match"] for row in results)
        summary[str(source)][f"round{number}"] = dict(matches=matches, total=len(results),
                                        match_rate=matches/len(results),
                                        unparsed=sum(row["prediction"] is None for row in results),
                                        truncated=sum(row["truncated"] for row in results),
                                        seconds=round(time.perf_counter()-start, 2))
        print(source, number, summary[str(source)][f"round{number}"], flush=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
