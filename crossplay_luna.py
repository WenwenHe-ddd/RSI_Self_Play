"""Label locally accepted questions and render the complete CIAO matrix."""
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rzero_matrix.label_eval import solve, request, MODEL

OUT = Path("rzero500_4gpu/crossplay").resolve()


def load(name):
    return json.loads((OUT / name).read_text())


def label(row):
    annotation = solve(row["question"], "Solve the problem independently and verify the final answer.")
    return dict(id=row["id"], **annotation)


def annotate():
    with ThreadPoolExecutor(max_workers=32) as executor:
        for i in range(6):
            path = OUT / f"C{i}_luna.jsonl"
            with path.open("a+") as stream:
                stream.seek(0)
                seen = {json.loads(line)["id"] for line in stream}
                while True:
                    screened = OUT / f"C{i}_screened.json"
                    rows = json.loads(screened.read_text()) if screened.exists() else []
                    pending = [row for row in rows if row["status"] == "valid" and row["id"] not in seen]
                    for result in executor.map(label, pending):
                        stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                        stream.flush()
                        seen.add(result["id"])
                    if pending:
                        print(f"C{i}: {len(seen)} Luna annotations", flush=True)
                    if len(rows) == 1000:
                        break
                    time.sleep(15)


def render():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    import numpy as np
    from run_rzero import answer_key

    counts = np.zeros((6, 6), dtype=int)
    sizes = []
    screening = []
    details = []
    for c in range(6):
        annotations = [json.loads(line) for line in (OUT / f"C{c}_luna.jsonl").read_text().split("\n") if line]
        golds = {}
        for item in annotations:
            if item["status"] == "valid" and item["answer"].strip():
                answer = answer_key(r"\boxed{" + item["answer"].strip().replace(",", "") + "}")
                if answer is not None:
                    golds[item["id"]] = answer
        if not golds:
            raise RuntimeError(f"C{c} has no gradable Luna labels")
        sizes.append(len(golds))
        rows = load(f"C{c}_screened.json")
        screening.append({status: sum(row["status"] == status for row in rows)
                          for status in sorted({row["status"] for row in rows})})
        for s in range(6):
            predictions = {row["id"]: row for row in load(f"C{c}_S{s}.json")}
            for item, gold in golds.items():
                prediction = answer_key(predictions[item]["raw"].replace(",", ""))
                correct = prediction == gold
                counts[s, c] += correct
                details.append(dict(id=item, solver=f"S{s}", gold=gold,
                                    prediction=prediction, correct=correct))
    percent = 100 * counts / np.asarray(sizes)
    matrix = dict(label_model=MODEL, challenger_columns=[f"C{i}" for i in range(6)],
                  solver_rows=[f"S{i}" for i in range(6)], graded_per_challenger=sizes,
                  local_screening=screening, correct=counts.tolist(), accuracy_percent=percent.tolist(),
                  mean_accuracy_percent=percent.mean(axis=1).tolist())
    (OUT / "ciao.json").write_text(json.dumps(matrix, indent=2) + "\n")
    (OUT / "scored.jsonl").write_text("".join(json.dumps(row) + "\n" for row in details))
    with (OUT / "ciao.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Solver", *matrix["challenger_columns"], "Mean"])
        for i, row in enumerate(percent):
            writer.writerow([f"S{i}", *[f"{value:.2f}" for value in row], f"{row.mean():.2f}"])
    fig, ax = plt.subplots(figsize=(8.3, 7.2), layout="constrained")
    image = ax.imshow(percent, cmap="Blues")
    ax.set_title("R-Zero CIAO · 500-candidate training run", loc="left", fontweight="bold")
    ax.set_xlabel("Challenger checkpoint and graded question count")
    ax.set_ylabel("Solver checkpoint")
    ax.set_xticks(range(6), [f"C{i}\nn={n}" for i, n in enumerate(sizes)])
    ax.set_yticks(range(6), ["S0 (Base)", "S1", "S2", "S3", "S4", "S5"])
    for s, c in np.ndindex(percent.shape):
        value = percent[s, c]
        ax.text(c, s, f"{value:.1f}%", ha="center", va="center",
                color="white" if image.norm(value) > .55 else "#13283d",
                fontweight="bold" if s == c else "normal")
        if s == c:
            ax.add_patch(Rectangle((c - .46, s - .46), .92, .92, fill=False,
                                   edgecolor="#e29c36", linewidth=2))
    fig.colorbar(image, ax=ax, label="Solver accuracy (%)")
    fig.savefig(OUT / "ciao.png", dpi=220)
    fig.savefig(OUT / "ciao.pdf")


if __name__ == "__main__":
    if sys.argv[1:] == ["--probe"]:
        print(request("models/" + MODEL)["id"], flush=True)
        print(label(dict(id="probe", question="What is the sum of the first 10 positive integers?"))["answer"], flush=True)
    else:
        annotate()
        while not (OUT / "local.complete").exists():
            time.sleep(15)
        render()
        (OUT / "ciao.complete").touch()
