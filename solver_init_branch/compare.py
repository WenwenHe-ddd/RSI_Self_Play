import csv
import json
from pathlib import Path

root = Path("solver_init_branch")
orig = json.loads(Path("gsm8k_loops/summary.json").read_text())
branch = json.loads((root / "gsm8k/summary.json").read_text())
original_solver = Path("round1/solver_2/solver").resolve()
rows = []
for i in range(2, 6):
    name = f"round{i}"
    new = root / name
    config = json.loads((new / "config.json").read_text())
    expected = original_solver if i == 2 else (root / f"round{i-1}" / "solver_2/solver").resolve()
    assert Path(config["challenger_init"]) == Path(config["solver_init"]) == expected
    def metrics(directory):
        return {r["stage"]: r for r in map(json.loads, (directory / "metrics.jsonl").read_text().splitlines())}
    a, b = metrics(Path(name)), metrics(new)
    assert "round_total" in a and "round_total" in b
    left = [json.loads(line) for line in (Path("gsm8k_loops") / f"{name}.jsonl").read_text().splitlines()]
    right = [json.loads(line) for line in (root / "gsm8k" / f"{name}.jsonl").read_text().splitlines()]
    assert len(left) == len(right) == 100
    assert [(r["index"], r["gold"]) for r in left] == [(r["index"], r["gold"]) for r in right]
    assert sum(r["correct"] for r in left) == orig[name]["correct"]
    assert sum(r["correct"] for r in right) == branch[name]["correct"]
    rows.append(dict(round=i, original_gsm8k_correct=orig[name]["correct"],
                     branch_gsm8k_correct=branch[name]["correct"], gsm8k_total=100,
                     original_retained=a["filter"]["retained"], branch_retained=b["filter"]["retained"],
                     candidates=b["filter"]["candidates"],
                     branch_seconds=b["round_total"]["seconds"]))
with (root / "comparison.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(json.dumps(rows, indent=2))
