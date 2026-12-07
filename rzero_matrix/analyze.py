"""Estimate matrix structure and test Nash mixtures on held-out question folds."""
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.special import expit

root = Path(__file__).resolve().parent
rows = [json.loads((root / f"round{i}/holdout_luna_scored.json").read_text()) for i in range(1, 6)]
data = np.asarray([[[r["solvers"][str(j)]["correct"] for j in range(1, 6)] for r in row] for row in rows])
rng = np.random.default_rng(90210)
edges = list(itertools.combinations(range(5), 2))
incidence = np.asarray([np.eye(5)[a] - np.eye(5)[b] for a, b in edges])
triangles = list(itertools.combinations(range(5), 3))

def fit(matrix):
    def loss(x):
        logits = x[:5, None] + np.r_[x[5:], 0][None, :]
        return np.sum(np.logaddexp(0, logits) - matrix * logits)
    x = minimize(loss, np.zeros(9), method="L-BFGS-B", bounds=[(-15, 15)] * 9).x
    return expit(x[:5, None] + np.r_[x[5:], 0][None, :])

def statistics(dataset):
    matrix = dataset.mean(axis=1)
    fitted = fit(matrix)
    signs = np.asarray([np.sign(matrix[:, a] - matrix[:, b]).mean() for a, b in edges])
    residual = signs - incidence @ np.linalg.lstsq(incidence, signs, rcond=None)[0]
    energy = signs @ signs
    total = np.sum((matrix - matrix.mean()) ** 2)
    return matrix, fitted, float(residual @ residual / energy) if energy else 0., float(np.sum((matrix - fitted)**2) / total) if total else 0.

def compare(training, heldout):
    result = linprog([0] * 5 + [-1], A_ub=np.c_[-training, np.ones(5)], b_ub=np.zeros(5),
                    A_eq=[[1] * 5 + [0]], b_eq=[1], bounds=[(0, 1)] * 6, method="highs")
    if not result.success:
        raise RuntimeError(result.message)
    pure = training.min(axis=0).argmax()
    mixture = heldout @ result.x[:5]
    single = heldout[:, pure]
    return np.array([mixture.min() - single.min(), mixture.mean() - single.mean()]), result.x[:5], int(pure + 1)

folds = np.asarray([rng.permutation(data.shape[1]).reshape(5, -1) for _ in range(5)])
round_ids = np.arange(5)[:, None]

def cross_validate(dataset, resample=False):
    scores, weights, pure, loss_deltas = [], [], [], []
    for k in range(5):
        train_ids = np.delete(folds, k, axis=1).reshape(5, -1)
        test_ids = folds[:, k]
        if resample:
            train_ids = train_ids[round_ids, rng.integers(train_ids.shape[1], size=train_ids.shape)]
            test_ids = test_ids[round_ids, rng.integers(test_ids.shape[1], size=test_ids.shape)]
        training = dataset[round_ids, train_ids].mean(axis=1)
        heldout = dataset[round_ids, test_ids].mean(axis=1)
        score, weight, sol = compare(training, heldout)
        scores.append(score)
        weights.append(weight)
        pure.append(sol)
        additive = fit(training)
        saturated = (training * train_ids.shape[1] + .5) / (train_ids.shape[1] + 1)
        def log_loss(pred):
            return np.mean(-heldout * np.log(pred) - (1 - heldout) * np.log1p(-pred))
        loss_deltas.append(log_loss(additive) - log_loss(saturated))
    return np.mean(scores, axis=0), weights, pure, float(np.mean(loss_deltas))

matrix, fitted, cycle, interaction = statistics(data)
gain, weights, pure, cv_delta = cross_validate(data)
matrix_samples, cycle_samples, interaction_samples, gain_samples, regret_samples = [], [], [], [], []
regret = matrix.max(axis=1) - matrix.diagonal()
for _ in range(400):
    indices = rng.integers(data.shape[1], size=data.shape[:2])
    sampled, _, c, interaction_sample = statistics(data[round_ids, indices])
    matrix_samples.append(sampled)
    cycle_samples.append(c)
    interaction_samples.append(interaction_sample)
    gain_samples.append(cross_validate(data, resample=True)[0])
    regret_samples.append(sampled.max(axis=1) - sampled.diagonal())

def interval(values):
    return np.quantile(values, [.025, .975], axis=0).tolist()

pairwise = {f"{a+1},{b+1}": (matrix[:, a] - matrix[:, b]).tolist() for a, b in edges}
samples = np.asarray(matrix_samples)
pairwise_ci = {f"{a+1},{b+1}": interval(samples[:, :, a] - samples[:, :, b]) for a, b in edges}
wins = np.sign(matrix[:, :, None] - matrix[:, None, :]).mean(axis=0)
cycles = []
for a, b, c in triangles:
    for x, y, z in ((a, b, c), (a, c, b)):
        if min(wins[x, y], wins[y, z], wins[z, x]) > 0:
            cycles.append([x + 1, y + 1, z + 1])
result = dict(matrix=matrix.tolist(), matrix_ci=interval(matrix_samples),
              transitive_fit=fitted.tolist(), interaction_share=interaction,
              interaction_ci=interval(interaction_samples),
              interaction_share_bootstrap_bias_corrected=float(np.clip(
                  2 * interaction - np.mean(interaction_samples), 0, 1)),
              additive_minus_interaction_cv_log_loss=cv_delta,
              cycle_share=cycle, cycle_ci=interval(cycle_samples), majority_triangles=cycles,
              pairwise_accuracy_differences=pairwise, pairwise_accuracy_differences_ci=pairwise_ci, diagonal_regret=regret.tolist(),
              diagonal_regret_ci=interval(regret_samples), heldout_nash_gain_worst_mean=gain.tolist(),
              heldout_nash_gain_ci=interval(gain_samples), fold_nash_weights=np.asarray(weights).tolist(),
              fold_best_pure=pure)
(root / "luna_analysis.json").write_text(json.dumps(result, indent=2))

def percent(value):
    return f"{value:.1%}"

def points(value):
    return f"{value * 100:+.2f} pp"

def table(values):
    lines = ["| Challenger | S1 | S2 | S3 | S4 | S5 |",
             "|---|---:|---:|---:|---:|---:|"]
    for i, cells in enumerate(values, 1):
        lines.append(f"| C{i} | " + " | ".join(map(percent, cells)) + " |")
    return "\n".join(lines)

gain_ci = result["heldout_nash_gain_ci"]
report = [
    "# Five-round R-Zero cross-play",
    "",
    "Each row contains 500 questions independently labeled by GPT-5.6 Luna. "
    "All five Solvers received the same questions within each row.",
    "",
    "## Observed accuracy",
    "",
    table(matrix),
    "",
    "## Transitive logistic fit",
    "",
    table(fitted),
    "",
    f"- Mean diagonal accuracy: {percent(matrix.diagonal().mean())}.",
    f"- Per-row diagonal regret: {', '.join(map(points, regret))}.",
    f"- Interaction share: {percent(interaction)} "
    f"(bootstrap bias-corrected {percent(result['interaction_share_bootstrap_bias_corrected'])}).",
    f"- Held-out log-loss improvement from adding interactions: {cv_delta:+.5f}.",
    f"- Hodge cycle share: {percent(cycle)} "
    f"(95% interval {percent(result['cycle_ci'][0])} to {percent(result['cycle_ci'][1])}).",
    f"- Majority cycles among Solver indices: {cycles}.",
    "",
    "## Held-out Nash gain over the best pure Solver",
    "",
    f"- Worst Challenger: {points(gain[0])} "
    f"(95% interval {points(gain_ci[0][0])} to {points(gain_ci[1][0])}).",
    f"- Mean across Challengers: {points(gain[1])} "
    f"(95% interval {points(gain_ci[0][1])} to {points(gain_ci[1][1])}).",
    "",
    "Intervals reflect question sampling within this training trajectory.",
    "",
    "## Evaluation screening",
    "",
    "| Challenger | Format-valid candidates | Training overlaps | Luna reviewed | Luna accepted | Scored |",
    "|---|---:|---:|---:|---:|---:|",
]
for i in range(1, 6):
    directory = root / f"round{i}"
    screened = json.loads((directory / "holdout_screened.json").read_text())
    audit = [json.loads(line) for line in (directory / "luna_annotations.jsonl").read_text().split("\n") if line]
    fields = (len(screened), sum(r["overlap_round"] is not None for r in screened), len(audit),
              sum(r["accepted"] for r in audit), len(rows[i - 1]))
    report.append(f"| C{i} | " + " | ".join(map(str, fields)) + " |")
(root / "luna_report.md").write_text("\n".join(report) + "\n")
