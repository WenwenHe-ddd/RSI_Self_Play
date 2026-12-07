"""Train and record a four-move, monotone R-Zero path."""
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MOVES = {"right": (0, 1, "solver"), "down": (1, 0, "challenger"),
         "diagonal": (1, 1, "both")}
PLAN = ROOT / "path.json"


def make_plan():
    rng = random.Random(42)
    i = j = 0
    nodes = [dict(step=0, challenger=i, solver=j, move="origin", update="both")]
    for step in range(1, 5):
        move = rng.choice(tuple(MOVES))
        down, right, role = MOVES[move]
        i, j = i + down, j + right
        nodes.append(dict(step=step, challenger=i, solver=j, move=move, update=role))
    for node in nodes:
        node["directory"] = f"step{node['step']}_{node['challenger']}_{node['solver']}"
    return nodes


def complete(directory):
    metrics = directory / "metrics.jsonl"
    if not metrics.is_file():
        return False
    return any(json.loads(line)["stage"] == "round_total" for line in metrics.read_text().splitlines())


nodes = make_plan()
if PLAN.exists():
    assert json.loads(PLAN.read_text()) == nodes
else:
    PLAN.write_text(json.dumps(nodes, indent=2) + "\n")

if "--plan-only" in sys.argv:
    print(PLAN.read_text())
    raise SystemExit(0)

previous = None
for node in nodes:
    directory = ROOT / node["directory"]
    if not complete(directory):
        command = [sys.executable, "-u", "run_rzero.py", "--task", "math",
                   "--round", str(node["step"] + 1), "--update", node["update"],
                   "--output", str(directory)]
        if previous:
            command += ["--previous-dir", str(previous)]
        if directory.exists():
            raise RuntimeError(f"Unfinished run exists at {directory}; inspect its log before retrying.")
        print(f"Training {node}", flush=True)
        with directory.with_suffix(".log").open("a") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    assert complete(directory)
    previous = directory
