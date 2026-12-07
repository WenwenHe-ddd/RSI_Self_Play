"""Summarize the measured round and project five equal-cost rounds."""
import json
from pathlib import Path

path = Path("round1/metrics.jsonl")
stages = {row["stage"]: row for row in map(json.loads, path.read_text().splitlines())}
if "round_total" not in stages:
    raise SystemExit("Round incomplete; view round1/metrics.jsonl for completed stages.")

groups = {
    "initialize": ["initialize"],
    "challenger_generation": [f"challenger_generate_{step}" for step in (1, 2)],
    "challenger_scoring": [f"challenger_score_{step}" for step in (1, 2)],
    "challenger_update": [
        f"{prefix}_{step}" for step in (1, 2)
        for prefix in ("challenger_rewards", "challenger_train", "save_challenger")
    ],
    "candidate_generation": ["candidate_generation"],
    "candidate_voting_and_filter": ["candidate_voting", "filter"],
    "solver_rollout": [f"solver_rollout_{step}" for step in (1, 2)],
    "solver_update": [f"{prefix}_{step}" for step in (1, 2)
                      for prefix in ("solver_train", "save_solver")],
}
summary = {}
for group, names in groups.items():
    rows = [stages[name] for name in names if name in stages]
    summary[group] = {
        key: round(sum(row.get(key, 0) for row in rows), 3)
        for key in ("seconds", "completions", "output_tokens", "truncated")
    }
    if summary[group]["completions"] == 0:
        summary[group] = {"seconds": summary[group]["seconds"]}

total = stages["round_total"]["seconds"]
init = stages["initialize"]["seconds"]
result = dict(
    phases=summary,
    filter=stages["filter"],
    first_round_seconds=total,
    five_rounds_with_persistent_models_seconds=round(init + 5 * (total - init), 3),
    remaining_four_rounds_seconds=round(4 * (total - init), 3),
    five_rounds_with_model_reload_seconds=round(5 * total, 3),
)
text = json.dumps(result, indent=2)
path.with_name("summary.json").write_text(text + "\n")
print(text)
