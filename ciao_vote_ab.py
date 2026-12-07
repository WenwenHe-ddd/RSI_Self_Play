"""Compare Solver and Challenger pseudo-label votes on a fixed CIAO round."""
import argparse
import json
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM
from vllm import SamplingParams
from vllm.lora.request import LoRARequest

import run_rzero as rz

SOURCE = Path("rzero500_4gpu").resolve()
ROOT = Path("ciao_vote_ab").resolve()
OUT = ROOT
ARMS = ("solver_vote", "challenger_vote")
SEED = 42
STOP = ["<|im_end|>", "<|endoftext|>"]


def save(name, data):
    path = OUT / name
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def load(path):
    return json.loads(path.read_text())


def prompts(rows):
    return [rz.chat(rz.SOLVER_SYSTEM, row["question"]) for row in rows]


def sample(engine, rows, request, seed):
    params = SamplingParams(n=rz.VOTES, temperature=1, top_p=0.99,
                            max_tokens=rz.MAX_ANSWER, stop=STOP, seed=seed)
    return engine.generate(prompts(rows), params, lora_request=request)


def checkpoint_request(arm, checkpoint, index):
    return LoRARequest(arm, index, str(checkpoint))


def label(engine, round_number, previous):
    path = OUT / "labels.json"
    if path.exists():
        return load(path)
    candidates = load(SOURCE / f"round{round_number}/candidates.json")
    rows = [dict(row, candidate_index=i) for i, row in enumerate(candidates) if row["retained"]]
    if previous:
        print(f"Control Solver voting: {len(rows)} questions × {rz.VOTES} samples", flush=True)
        solver = checkpoint_request("previous_solver_vote", previous["solver_vote"], 2)
        items = sample(engine, rows, solver, SEED + round_number - 1)
        for row, item in zip(rows, items, strict=True):
            row["solver_vote"], row["solver_votes"] = rz.consensus(item.outputs)
    else:
        for row in rows:
            row["solver_vote"], row["solver_votes"] = row["label"], row["votes"]
    challenger = checkpoint_request(
        f"C{round_number}", SOURCE / f"round{round_number}/challenger_2/challenger", 1,
    )
    print(f"C{round_number} voting: {len(rows)} questions × {rz.VOTES} samples", flush=True)
    items = sample(engine, rows, challenger, SEED + round_number - 1)
    for row, item in zip(rows, items, strict=True):
        answer, votes = rz.consensus(item.outputs)
        row.update(challenger_vote=answer, challenger_votes=votes,
                   challenger_answers=[rz.answer_key(completion.text) for completion in item.outputs])
    save("labels.json", rows)
    return rows


def train(engine, rows, round_number, previous, arms=ARMS, adapter_offset=0):
    requests = {}
    initial = None
    for arm_index, arm in enumerate(arms, start=adapter_offset):
        final_path = OUT / f"{arm}_2" / arm
        adapter_id = 10 + 2 * arm_index
        if (final_path / "adapter_model.safetensors").is_file():
            requests[arm] = LoRARequest(arm, adapter_id + 2, str(final_path))
            continue
        torch.manual_seed(SEED + round_number - 1)
        base = AutoModelForCausalLM.from_pretrained(
            rz.MODEL, torch_dtype=torch.bfloat16, local_files_only=True,
            attn_implementation="sdpa",
        ).to("cuda")
        config = LoraConfig(r=16, lora_alpha=32, target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
        ], task_type="CAUSAL_LM")
        if previous:
            model = PeftModel.from_pretrained(base, previous[arm], adapter_name=arm, is_trainable=True)
            model.load_adapter(previous[arm], adapter_name="reference")
            model.set_adapter(arm)
        else:
            model = get_peft_model(base, config, adapter_name=arm)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                      lr=rz.LR, weight_decay=0.01)
        request = checkpoint_request(f"previous_{arm}", previous[arm], 2 + arm_index) if previous else None
        for step in range(1, rz.STEPS + 1):
            batch = rows[step - 1::rz.STEPS]
            if step == 1 and previous is None:
                if initial is None:
                    initial = sample(engine, batch, None, SEED + step)
                items = initial
            else:
                items = sample(engine, batch, request, SEED + round_number - 1 + step)
            groups = [
                (item, [float(rz.answer_key(completion.text) == row[arm])
                        for completion in item.outputs])
                for row, item in zip(batch, items, strict=True)
            ]
            rz.record(f"{arm}_rewards_{step}", time.perf_counter(),
                      questions=len(groups),
                      mixed_rewards=sum(any(rewards) and not all(rewards) for _, rewards in groups))
            rz.train_step(model, optimizer, groups, f"{arm}_train_{step}", "reference" if previous else None)
            request = rz.publish(model, arm, step, adapter_id + step)
        requests[arm] = request
        del optimizer, model, base
        torch.cuda.empty_cache()
    return requests


def evaluate(engine, requests):
    directory = SOURCE / "crossplay"
    baseline = load(directory / "ciao.json")
    gold = {}
    for line in (directory / "scored.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["solver"] == "S0":
            gold[row["id"]] = row["gold"]
    params = SamplingParams(temperature=0, max_tokens=rz.MAX_ANSWER, stop=STOP)
    correct = [baseline["correct"][0]]
    for arm, request in requests.items():
        counts = []
        for column in baseline["challenger_columns"]:
            name = f"{column}_{arm}.json"
            path = OUT / name
            if path.exists():
                results = load(path)
            else:
                rows = [row for row in load(directory / f"{column}_screened.json") if row["id"] in gold]
                print(f"CIAO {column}/{arm}: {len(rows)} questions", flush=True)
                items = engine.generate(prompts(rows), params, lora_request=request)
                results = []
                for row, item in zip(rows, items, strict=True):
                    key = row["id"]
                    prediction = rz.answer_key(item.outputs[0].text.replace(",", ""))
                    results.append(dict(id=key, gold=gold[key], prediction=prediction,
                                        correct=prediction == gold[key]))
                save(name, results)
            assert len(results) == baseline["graded_per_challenger"][len(counts)]
            counts.append(sum(row["correct"] for row in results))
        correct.append(counts)
    return baseline, correct


def render(baseline, correct, round_number=1):
    sizes = baseline["graded_per_challenger"]
    accuracy = 100 * np.asarray(correct) / np.asarray(sizes)
    delta = accuracy[2] - accuracy[1]
    columns = baseline["challenger_columns"]
    names = ["S0 (Base)", f"S{round_number} (Solver vote)", f"S{round_number} (Challenger vote)"]
    save("ciao.json", dict(challenger_columns=columns, solver_rows=names,
                           graded_per_challenger=sizes, correct=correct,
                           accuracy_percent=accuracy.tolist(),
                           challenger_minus_solver_pp=delta.tolist(),
                           macro_average_percent=accuracy.mean(axis=1).tolist()))
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 5), layout="constrained",
                                      height_ratios=[3, 1])
    image = top.imshow(accuracy, cmap="Blues", aspect="auto")
    top.set_title("CIAO · Source of pseudo-label votes", loc="left", fontweight="bold")
    top.set_yticks(range(3), names)
    top.set_xticks(range(len(columns)), [])
    for i, j in np.ndindex(accuracy.shape):
        top.text(j, i, f"{accuracy[i, j]:.1f}%", ha="center", va="center",
                 color="white" if image.norm(accuracy[i, j]) > .55 else "#13283d")
    span = max(1, np.abs(delta).max())
    difference = bottom.imshow(delta[None, :], cmap="RdBu", aspect="auto", vmin=-span, vmax=span)
    bottom.set_yticks([0], ["Challenger − Solver"])
    bottom.set_xticks(range(len(columns)), [f"{c}\nn={n}" for c, n in zip(columns, sizes)])
    for j, value in enumerate(delta):
        bottom.text(j, 0, f"{value:+.1f}", ha="center", va="center",
                    color="white" if abs(value) / span > .65 else "#13283d")
    fig.colorbar(image, ax=top, label="Accuracy (%)")
    fig.colorbar(difference, ax=bottom, label="Difference (pp)")
    fig.savefig(OUT / "ciao.png", dpi=220)
    fig.savefig(OUT / "ciao.pdf")
    plt.close(fig)


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, choices=range(1, 6), default=1)
    args = parser.parse_args()
    round_number = args.round
    previous = None
    if round_number > 1:
        OUT = ROOT / f"round{round_number}"
        previous_dir = ROOT if round_number == 2 else ROOT / f"round{round_number - 1}"
        previous = {arm: previous_dir / f"{arm}_2" / arm for arm in ARMS}
        for path in previous.values():
            if not (path / "adapter_model.safetensors").is_file():
                raise FileNotFoundError(path)
    OUT.mkdir(exist_ok=True)
    rz.OUT = OUT
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    os.environ["CUDA_VISIBLE_DEVICES"] = devices[0]
    config = dict(model=str(rz.MODEL), dtype="bfloat16", enable_lora=True, max_loras=2,
                  max_lora_rank=16, max_model_len=3072, gpu_memory_utilization=0.43,
                  max_num_seqs=64, enforce_eager=True, seed=SEED)
    engine = rz.ParallelGenerator(devices, config)
    try:
        labels = label(engine, round_number, previous)
        rows = [row for row in labels if all(row[arm] is not None for arm in ARMS)]
        if len(rows) < rz.STEPS:
            raise RuntimeError("Insufficient questions with labels from both voters")
        save("pairing.json", dict(candidates=500, solver_filter_passed=len(labels),
                                  paired=len(rows), votes_per_model=rz.VOTES,
                                  agreed=sum(row["solver_vote"] == row["challenger_vote"] for row in rows),
                                  challenger_checkpoint=str(SOURCE / f"round{round_number}/challenger_2/challenger"),
                                  previous={arm: str(path) for arm, path in (previous or {}).items()}))
        requests = train(engine, rows, round_number, previous)
        render(*evaluate(engine, requests), round_number)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
