"""Compare one-round transfer from C5-only and balanced C0–C5 training."""
import json
import os
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

import ciao_vote_ab as ab
import matplotlib.pyplot as plt
import numpy as np
from rzero_matrix.label_eval import solve
from vllm import SamplingParams

OUT = Path("ciao_transfer").resolve()
S4 = ab.SOURCE / "round4/solver_2/solver"
ARMS = ("c5_only", "mixed")
PER_SOURCE = 10
PILOT_SAMPLES = 5
SEED = 7391
TOPICS = (
    "polynomial identities", "integer divisibility", "finite probability",
    "counting under constraints", "Euclidean geometry", "recurrence relations",
    "inequalities", "modular arithmetic", "sequences and series",
    "discrete optimization", "coordinate geometry", "rational equations",
)


def tokens(question):
    return re.findall(r"\w+|[^\s\w]", unicodedata.normalize("NFKC", question).casefold())


def shingles(question):
    words = tokens(question)
    return set(zip(words, words[1:], words[2:])) or {tuple(words)}


def duplicate(signature, signatures):
    return any(len(signature & other) / len(signature | other) >= .75 for other in signatures)


def candidates(engine):
    signatures = []
    for column in range(6):
        screened = ab.load(ab.SOURCE / f"crossplay/C{column}_screened.json")
        signatures.extend(shingles(row["question"]) for row in screened if row["status"] == "valid")
    for iteration in range(1, 5):
        rows = ab.load(ab.SOURCE / f"round{iteration}/candidates.json")
        signatures.extend(shingles(row["question"]) for row in rows if row["retained"])
    for c in range(6):
        path = OUT / f"C{c}_pool.json"
        if path.exists():
            rows = ab.load(path)
        else:
            request = None
            if c:
                request = ab.checkpoint_request(
                    f"C{c}", ab.SOURCE / f"round{c}/challenger_2/challenger", 30 + c,
                )
            target = 180 if c == 5 else 30
            partial = OUT / f"C{c}_pool_partial.json"
            saved = ab.load(partial) if partial.exists() else {"rows": [], "next_draw": 0}
            rows = saved["rows"]
            signatures.extend(shingles(row["question"]) for row in rows)
            for draw in range(saved["next_draw"], 48):
                if len(rows) == target:
                    break
                topic = TOPICS[draw % len(TOPICS)]
                prompt = ab.rz.chat(ab.rz.CHALLENGER_SYSTEM,
                                    f"Generate a new math question about {topic}. "
                                    "Use a concrete, original problem and give enough information to solve it.")
                params = SamplingParams(n=96, temperature=1, top_p=.99, max_tokens=512,
                                        stop=ab.STOP, seed=SEED + 100 * c + draw)
                result = engine.generate([prompt], params, lora_request=request)[0]
                for sample in result.outputs:
                    question = ab.rz.question_text(sample.text)
                    if not question:
                        continue
                    signature = shingles(question)
                    if duplicate(signature, signatures):
                        continue
                    signatures.append(signature)
                    rows.append(dict(question=question, source=c, candidate_index=1000 * c + len(rows)))
                    if len(rows) == target:
                        break
                ab.save(partial.name, dict(rows=rows, next_draw=draw + 1))
                if len(rows) == target:
                    break
            if len(rows) != target:
                raise RuntimeError(f"C{c}: only {len(rows)} distinct questions of {target}")
            ab.save(path.name, rows)
            print(f"C{c}: generated {len(rows)} independent training candidates", flush=True)
        signatures.extend(shingles(row["question"]) for row in rows)
        yield from rows


def labels(rows):
    from concurrent.futures import ThreadPoolExecutor
    from ciao_luna_labels import annotate

    first = annotate(rows, 16)
    path = OUT / "verified.jsonl"
    with path.open("a+") as stream, ThreadPoolExecutor(max_workers=16) as pool:
        stream.seek(0)
        cached = {r["candidate_index"]: r for line in stream if (r := json.loads(line))}
        pending = [r for r in first if r["luna_label"] is not None and r["candidate_index"] not in cached]
        for offset in range(0, len(pending), 16):
            batch = pending[offset:offset + 16]
            questions = [r["question"] for r in batch]
            results = pool.map(lambda q: solve(q, "Independently derive and check the answer. "
                                                "Give only the exact canonical answer without units or prose."), questions)
            for row, result in zip(batch, results, strict=True):
                answer = result.get("answer", "").strip()
                if answer and not answer.startswith(r"\boxed{"):
                    answer = r"\boxed{" + answer + "}"
                verified = result["status"] == "valid" and ab.rz.answer_key(answer) == row["luna_label"]
                item = dict(row, verification=result, verified=verified)
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
                stream.flush()
                cached[row["candidate_index"]] = item
            print(f"Independent verification: {len(cached)} annotations", flush=True)
    return [r for r in cached.values() if r["verified"]]


def select(engine, rows):
    path = OUT / "training_sets.json"
    if path.exists():
        return ab.load(path)
    pilot = OUT / "pilot.json"
    if pilot.exists():
        rows = ab.load(pilot)
    else:
        params = SamplingParams(n=PILOT_SAMPLES, temperature=1, top_p=.99,
                                max_tokens=ab.rz.MAX_ANSWER, stop=ab.STOP, seed=SEED)
        request = ab.checkpoint_request("S4", S4, 20)
        for offset in range(0, len(rows), 60):
            batch = rows[offset:offset + 60]
            results = engine.generate(ab.prompts(batch), params, lora_request=request)
            for row, result in zip(batch, results, strict=True):
                row["s4_correct_samples"] = sum(ab.rz.answer_key(s.text) == row["luna_label"]
                                                for s in result.outputs)
            print(f"S4 pilot: {offset + len(batch)}/{len(rows)}", flush=True)
        ab.save(pilot.name, rows)
    rng = random.Random(SEED)
    rng.shuffle(rows)
    pools = [[r for r in rows if r["source"] == c] for c in range(6)]
    budget = min(PER_SOURCE, min(map(len, pools)), len(pools[5]) // 7)
    if budget < 5:
        raise RuntimeError(f"Insufficient independently verified questions: {[len(p) for p in pools]}")
    # Prefer a mix of solvable and challenging questions using the frozen S4 rollouts.
    def signal(row):
        return 0 < row["s4_correct_samples"] < PILOT_SAMPLES

    for pool in pools:
        pool.sort(key=signal, reverse=True)
    mixed = [r for pool in pools for r in pool[:budget]]
    available = pools[5][budget:]
    only = []
    for row in mixed:
        index = min(range(len(available)), key=lambda i: (
            abs(available[i]["s4_correct_samples"] - row["s4_correct_samples"]), not signal(available[i]),
        ))
        only.append(available.pop(index))
    # The same order of target pilot counts aligns difficulty across each of the two updates.
    sets = {arm: [dict(row, **{arm: row["luna_label"]}) for row in selected]
            for arm, selected in zip(ARMS, (only, mixed), strict=True)}
    ab.save(path.name, sets)
    for arm, training in sets.items():
        print(arm, len(training), "source counts", dict(Counter(r["source"] for r in training)),
              "S4 pilot", dict(Counter(r["s4_correct_samples"] for r in training)), flush=True)
    return sets


def render(baseline, counts, training):
    sizes = np.array(baseline["graded_per_challenger"])
    accuracy = 100 * np.array(counts[1:]) / sizes
    gain = accuracy[1:] - accuracy[0]
    rng = np.random.default_rng(SEED)
    intervals = {}
    for arm in ARMS:
        boot = []
        for column in baseline["challenger_columns"]:
            before = ab.load(OUT / f"{column}_s4.json")
            after = ab.load(OUT / f"{column}_{arm}.json")
            pairs = []
            for a, b in zip(before, after, strict=True):
                assert (a["id"], a["gold"]) == (b["id"], b["gold"])
                pairs.append(int(b["correct"]) - int(a["correct"]))
            boot.append(100 * rng.choice(pairs, size=(10000, len(pairs))).mean(axis=1))
        intervals[arm] = dict(c5=np.quantile(boot[5], [.025, .975]).tolist(),
                              c0_c4=np.quantile(np.mean(boot[:5], axis=0), [.025, .975]).tolist())
    ab.save("ciao_gain.json", dict(
        columns=baseline["challenger_columns"], graded=sizes.tolist(), correct=counts[1:],
        arms=list(ARMS), accuracy_percent=accuracy.tolist(), gain_pp=gain.tolist(),
        c0_c4_mean_gain_pp=gain[:, :5].mean(axis=1).tolist(),
        c5_gain_pp=gain[:, 5].tolist(), worst_column_gain_pp=gain.min(axis=1).tolist(),
        paired_bootstrap_95_pp=intervals, questions_per_arm=len(training[ARMS[0]]),
    ))
    fig, ax = plt.subplots(figsize=(9, 3.6), layout="constrained")
    span = max(1, np.abs(gain).max())
    image = ax.imshow(gain, cmap="RdBu", vmin=-span, vmax=span, aspect="auto")
    ax.set_title("CIAO gains after one update round from S4", loc="left", fontweight="bold")
    ax.set_xticks(range(6), [f"{c}\nn={n}" for c, n in zip(baseline["challenger_columns"], sizes)])
    ax.set_yticks(range(2), ["C5 only", "C0–C5 mixed"])
    for i, j in np.ndindex(gain.shape):
        ax.text(j, i, f"{gain[i, j]:+.2f}", ha="center", va="center",
                color="white" if abs(gain[i, j]) / span > .7 else "#13283d")
    fig.colorbar(image, ax=ax, label="Gain over S4 (pp)")
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"ciao_gain.{ext}", dpi=220)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    ab.OUT = ab.rz.OUT = OUT
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",")
    os.environ["CUDA_VISIBLE_DEVICES"] = devices[0]
    config = dict(model=str(ab.rz.MODEL), dtype="bfloat16", enable_lora=True, max_loras=2,
                  max_lora_rank=16, max_model_len=3072, gpu_memory_utilization=.43,
                  max_num_seqs=64, enforce_eager=True, seed=SEED)
    engine = ab.rz.ParallelGenerator(devices, config)
    try:
        training_path = OUT / "training_sets.json"
        training = ab.load(training_path) if training_path.exists() else select(engine, labels(list(candidates(engine))))
        requests = {"s4": ab.checkpoint_request("S4", S4, 20)}
        for index, arm in enumerate(ARMS):
            requests.update(ab.train(engine, training[arm], 5, {arm: S4}, arms=(arm,), adapter_offset=index))
        render(*ab.evaluate(engine, requests), training)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
