"""Generate independent holdouts and screen them against all five training rounds."""
import argparse
import json
import random
import unicodedata
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from vllm import LLM
from vllm.lora.request import LoRARequest

import run_rzero as train

root = Path(__file__).resolve().parent
rounds = range(1, 6)
parser = argparse.ArgumentParser()
parser.add_argument("--extend", type=int, choices=rounds)
parser.add_argument("--batches", type=int, default=3)
parser.add_argument("--recover", action="store_true")
args = parser.parse_args()
if not (root / "training_complete").is_file():
    raise RuntimeError("Wait for all five training rounds before generating holdouts.")

training = []
for i in rounds:
    directory = root / f"round{i}"
    for name in ("challenger_scores_1.json", "challenger_scores_2.json", "candidates.json"):
        for row in json.loads((directory / name).read_text()):
            if row.get("retained", True):
                training.append((i, row["question"]))

def normalize(question):
    return " ".join(unicodedata.normalize("NFKC", question).casefold().split())

reference = [normalize(question) for _, question in training]
exact = {question: i for (i, _), question in zip(training, reference, strict=True)}
vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5))
reference_vectors = vectorizer.fit_transform(reference)
engine = None if args.recover else LLM(model=str(train.MODEL), dtype="bfloat16", enable_lora=True,
             max_lora_rank=16, max_model_len=3072, max_num_seqs=64,
             gpu_memory_utilization=0.75, enforce_eager=True,
             seed=7142 if args.extend is None else 7142 + len(json.loads(
                 (root / f"round{args.extend}/holdout_screened.json").read_text())))
prompt = train.chat(train.CHALLENGER_SYSTEM, "Generate one new math question now.")
for i in rounds if args.extend is None else (args.extend,):
    directory = root / f"round{i}"
    ready = directory / "holdout_screened.json"
    if args.extend is None and ready.exists():
        continue
    previous = json.loads(ready.read_text()) if args.extend is not None else []
    train.OUT = directory
    request = LoRARequest(f"challenger_{i}", i, str(directory / "challenger_2/challenger"))
    questions = []
    if args.recover:
        if args.extend is None:
            parser.error("--recover requires --extend")
        batches = sorted(directory.glob("holdout_*_outputs.jsonl"))
        for path in batches[len(previous) // 100:]:
            samples = [json.loads(line) for line in path.read_text().split("\n") if line]
            valid = [row["question"] for row in samples if row["question"]]
            if len(valid) >= 100:
                questions.extend(valid[:100])
    else:
        for batch in range(15 if args.extend is None else args.batches):
            _, valid = train.collect_questions(engine, prompt, 100, f"holdout_{len(previous) // 100 + batch:02d}", request)
            questions.extend(question for _, question in valid)
    random.Random(7142 + i + len(previous)).shuffle(questions)
    normalized = [normalize(question) for question in questions]
    similarity = (vectorizer.transform(normalized) @ reference_vectors.T).toarray()
    rows = list(previous)
    for j, (question, key) in enumerate(zip(questions, normalized, strict=True)):
        nearest = int(similarity[j].argmax())
        score = float(similarity[j, nearest])
        match_round = exact.get(key)
        if match_round is None and score >= 0.85:
            match_round = training[nearest][0]
        rows.append(dict(id=f"C{i}-{len(previous) + j:04d}", question=question, overlap_round=match_round,
                         nearest_training_similarity=score))
    pending = ready.with_suffix(".tmp")
    pending.write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    pending.replace(ready)
