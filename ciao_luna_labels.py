"""Train a five-round Solver branch with independent Luna pseudo-labels."""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import ciao_vote_ab as ab
from rzero_matrix.label_eval import MODEL, solve

ROOT = Path("ciao_luna_labels").resolve()
ARM = "luna_label"
INSTRUCTION = (
    "Solve independently from the question alone. Give only the canonical final answer "
    "in the answer field, without a box, units, or prose."
)


def annotate(rows, workers):
    audit = ab.OUT / "luna_annotations.jsonl"
    with audit.open("a+") as stream, ThreadPoolExecutor(max_workers=workers) as pool:
        stream.seek(0)
        cached = {row["candidate_index"]: row for line in stream if (row := json.loads(line))}
        pending = []
        for row in rows:
            index = row["candidate_index"]
            if index in cached:
                if cached[index]["question"] != row["question"]:
                    raise ValueError(f"Cached Luna question changed at index {index}")
            else:
                pending.append(row)
        for offset in range(0, len(pending), workers):
            batch = pending[offset:offset + workers]
            futures = [pool.submit(solve, row["question"], INSTRUCTION) for row in batch]
            for row, future in zip(batch, futures, strict=True):
                annotation = future.result()
                answer = annotation.get("answer", "").strip()
                label = None
                if annotation["status"] == "valid" and answer:
                    if not answer.startswith(r"\boxed{"):
                        answer = r"\boxed{" + answer + "}"
                    label = ab.rz.answer_key(answer)
                item = dict(row, annotation=annotation, luna_label=label)
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
                stream.flush()
                cached[row["candidate_index"]] = item
            print(f"Luna: {len(cached)}/{len(rows)} annotations", flush=True)
    return [cached[row["candidate_index"]] for row in rows]


def run(round_number, workers):
    reference = ab.ROOT if round_number == 1 else ab.ROOT / f"round{round_number}"
    ab.OUT = ROOT / f"round{round_number}"
    ab.OUT.mkdir(parents=True, exist_ok=True)
    ab.rz.OUT = ab.OUT
    previous = None
    if round_number > 1:
        checkpoint = ROOT / f"round{round_number - 1}" / f"{ARM}_2" / ARM
        if not (checkpoint / "adapter_model.safetensors").is_file():
            raise FileNotFoundError(checkpoint)
        previous = {ARM: checkpoint}
    labels = ab.load(reference / "labels.json")
    shared = [row for row in labels if all(row[arm] is not None for arm in ab.ARMS)]
    annotated = annotate(shared, workers)
    training = [row for row in annotated if row[ARM] is not None]
    ab.save("pairing.json", dict(model=MODEL, shared_questions=len(shared), trained=len(training),
                                status_counts={status: sum(r["annotation"]["status"] == status
                                                           for r in annotated)
                                               for status in ("valid", "invalid", "uncertain")}))
    if len(training) < ab.rz.STEPS:
        raise RuntimeError("Insufficient usable Luna labels")
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",")
    os.environ["CUDA_VISIBLE_DEVICES"] = devices[0]
    config = dict(model=str(ab.rz.MODEL), dtype="bfloat16", enable_lora=True, max_loras=2,
                  max_lora_rank=16, max_model_len=3072, gpu_memory_utilization=0.43,
                  max_num_seqs=64, enforce_eager=True, seed=ab.SEED)
    engine = ab.rz.ParallelGenerator(devices, config)
    try:
        requests = ab.train(engine, training, round_number, previous, arms=(ARM,))
        baseline, counts = ab.evaluate(engine, requests)
    finally:
        engine.close()
    ab.save("ciao.json", dict(challenger_columns=baseline["challenger_columns"],
                              graded_per_challenger=baseline["graded_per_challenger"],
                              correct=counts, round=round_number))
    render()


def render():
    baseline = ab.load(ab.ROOT / "ciao_iterations.json")
    sizes = np.asarray(baseline["graded_per_challenger"])
    luna = [baseline["solver_vote_percent"][0]]
    sample_counts = []
    for i in range(1, 6):
        directory = ROOT / f"round{i}"
        path = directory / "ciao.json"
        if not path.exists():
            break
        result = ab.load(path)
        assert result["challenger_columns"] == baseline["challenger_columns"]
        assert result["graded_per_challenger"] == sizes.tolist()
        luna.append(100 * np.asarray(result["correct"][1]) / sizes)
        sample_counts.append(ab.load(directory / "pairing.json"))
    n = len(luna)
    matrices = np.asarray([baseline["solver_vote_percent"][:n],
                           baseline["challenger_vote_percent"][:n], luna])
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained", sharey=True)
    ticks = [f"{name}\nn={size}" for name, size in
             zip(baseline["challenger_columns"], sizes, strict=True)]
    for ax, matrix, title in zip(axes, matrices, ("Solver vote", "Challenger vote", "Luna labels"),
                                 strict=True):
        image = ax.imshow(matrix, aspect="auto", cmap="Blues",
                          vmin=matrices.min(), vmax=matrices.max())
        ax.set_title(title)
        ax.set_xticks(range(len(ticks)), ticks)
        ax.set_yticks(range(n), baseline["solver_rows"][:n])
        for i, j in np.ndindex(matrix.shape):
            value = matrix[i, j]
            ax.text(j, i, f"{value:.1f}%", ha="center", va="center",
                    color="white" if image.norm(value) > .55 else "#13283d")
    fig.colorbar(image, ax=axes, label="Accuracy (%)")
    fig.suptitle("CIAO · Pseudo-label sources", fontweight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / f"ciao_iterations.{ext}", dpi=220)
    plt.close(fig)
    (ROOT / "ciao_iterations.json").write_text(json.dumps(dict(
        challenger_columns=baseline["challenger_columns"],
        graded_per_challenger=sizes.tolist(), solver_rows=baseline["solver_rows"][:n],
        solver_vote_percent=matrices[0].tolist(), challenger_vote_percent=matrices[1].tolist(),
        luna_label_percent=matrices[2].tolist(),
        luna_minus_solver_pp=(matrices[2] - matrices[0]).tolist(),
        luna_minus_challenger_pp=(matrices[2] - matrices[1]).tolist(),
        training_sample_counts=sample_counts,
    ), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", required=True, type=int, choices=range(1, 6))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    run(args.round, args.workers)
