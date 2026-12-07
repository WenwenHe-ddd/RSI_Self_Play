"""Collect the same candidate-quality and workload measures for each round."""
import json
from pathlib import Path

results = []
for number in range(1, 6):
    directory = Path(f"round{number}")
    metrics = directory / "metrics.jsonl"
    if not metrics.exists():
        continue
    rows = {row["stage"]: row for row in map(json.loads, metrics.read_text().splitlines())}
    if "round_total" not in rows:
        continue
    candidates = json.loads((directory / "candidates.json").read_text())
    valid = [row for row in candidates if row["question"].strip().lower().strip("{}[]").strip()
             not in {"the full problem", "the full problem statement",
                     "the optimal format for problem space", "problem statement"}
             and not row["question"].strip().startswith("<!--")]
    generation = [stage for name, stage in rows.items()
                  if name.startswith("challenger_generate_") or name == "candidate_generation"]
    answers = [stage for name, stage in rows.items() if name.startswith(
        ("challenger_score_", "candidate_voting", "solver_rollout_"))]
    results.append(dict(
        round=number,
        seconds=rows["round_total"]["seconds"],
        question_outputs=sum(row["completions"] for row in generation),
        candidates=len(candidates),
        obvious_placeholder_candidates=len(candidates) - len(valid),
        distinct_candidate_texts=len({" ".join(row["question"].split()).casefold()
                                      for row in candidates}),
        retained=rows["filter"]["retained"],
        pass_rate=rows["filter"]["pass_rate"],
        vote_histogram=rows["filter"]["vote_histogram"],
        answer_completions=sum(row["completions"] for row in answers),
        answer_output_tokens=sum(row["output_tokens"] for row in answers),
    ))

report = dict(completed_rounds=len(results), seconds=sum(row["seconds"] for row in results),
              rounds=results)
Path("rzero_loops_summary.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
