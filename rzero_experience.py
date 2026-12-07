"""Extract reusable math experience from the Solver's inquiry rollouts."""

import json
import re
from collections import Counter

import numpy as np
import torch
from sklearn.cluster import AgglomerativeClustering
from transformers import AutoTokenizer

SEMANTIC_WEIGHT = 0.3
REVIEW_THRESHOLD = 0.8
CLUSTER_DISTANCE = 0.35
EXPERIENCE_TOKENS = 384
MAX_MODEL_TOKENS = 3072


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def embeddings(model, tokenizer, texts):
    vectors = []
    with model.disable_adapter(), torch.inference_mode():
        backbone = model.get_base_model().model
        for start in range(0, len(texts), 8):
            batch = tokenizer(texts[start:start + 8], padding=True, truncation=True,
                              max_length=512, return_tensors="pt").to(model.device)
            hidden = backbone(**batch, use_cache=False).last_hidden_state.float()
            mask = batch.attention_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
            vectors.append(torch.nn.functional.normalize(pooled, dim=-1).cpu().numpy())
    return np.concatenate(vectors)


def cluster_questions(semantic, reasoning):
    similarity = SEMANTIC_WEIGHT * (semantic @ semantic.T)
    similarity += (1 - SEMANTIC_WEIGHT) * (reasoning @ reasoning.T)
    distance = np.clip(1 - similarity, 0, 2)
    np.fill_diagonal(distance, 0)
    labels = np.zeros(len(distance), dtype=int)
    if len(distance) > 1:
        labels = AgglomerativeClustering(
            metric="precomputed", linkage="complete", n_clusters=None,
            distance_threshold=CLUSTER_DISTANCE,
        ).fit_predict(distance)
    clusters = []
    for label in sorted(set(labels)):
        members = np.flatnonzero(labels == label)
        scores = distance[np.ix_(members, members)].mean(axis=1)
        clusters.append(members[np.argsort(scores, kind="stable")].tolist())
    return sorted(clusters, key=lambda members: (-len(members), members[0]))


# Each method needs both a cue in the problem and evidence in agreeing solutions.
METHODS = {
    "additive_integer_argument": (
        r"f\(x\s*\+\s*y\)\s*=\s*f\(x\)\s*\+\s*f\(y\)",
        r"additiv|repeated|induction|f\(1\).{0,100}f\(1\)|累加|归纳",
        "For an additive function, obtain its value at positive integer multiples of an "
        "argument by repeated addition or induction. No linearity assumption on all real inputs is needed.",
    ),
    "disjoint_forbidden_pairs": (
        r"subset.{0,180}(?:two numbers|two elements).{0,80}sum",
        r"one.{0,40}each pair|disjoint pairs|complementary pairs|每对",
        "If all forbidden pairs are disjoint, a valid subset contains at most one element "
        "from each pair. Construct a selection reaching this bound and include any unpaired elements.",
    ),
    "circle_complete_squares": (
        r"(?:circle|x\^2.{0,20}y\^2)", r"complet.{0,30}square|配方",
        "For a circle described by a quadratic equation, complete the square in both coordinates "
        "to find the squared radius. Check that it is positive before computing the enclosed area.",
    ),
    "uniform_segment_probability": (
        r"randomly.{0,50}(?:line segment|segment).{0,90}probability",
        r"midpoint|uniform|length.{0,50}divided by|中点",
        "For a point sampled uniformly on a segment, translate the event into intervals of "
        "positions. Divide their total length by the length of the segment.",
    ),
    "least_common_multiple": (
        r"(?:smallest|least).{0,140}(?:divisible by|common multiple)",
        r"least common multiple|lowest common multiple|\bLCM\b|最小公倍数",
        "For the smallest positive integer divisible by several integers, take their least "
        "common multiple. In prime factorizations, include the largest required exponent of each prime.",
    ),
    "distinct_prime_divisors": (
        r"(?:distinct.{0,30}prime|divisors.{0,60}prime)", r"prime factori[sz]ation|prime factors|质因数",
        "To find distinct prime divisors, factor the integer and list each prime base once. "
        "Use the exponents only when the problem asks about multiplicities or all divisors.",
    ),
    "distinct_integer_minimum": (
        r"distinct positive integers.{0,180}(?:smallest|minimum)",
        r"lower bound|smallest possible|smallest positive integers|最小值|最小的可能值",
        "For a minimum sum of distinct positive integers, order the variables to get a lower "
        "bound from the smallest allowed values. Check whether the tuple attaining that bound "
        "also satisfies the equation.",
    ),
    "square_prime_parity": (
        r"perfect square", r"prime factori[sz]ation|odd exponents|exponents.{0,60}even",
        "For a minimum multiplier that makes a positive integer a square, factor the integer "
        "and multiply once by each prime with an odd exponent. Verify all resulting exponents are even.",
    ),
    "floor_ceiling": (
        r"floor|ceiling|\\lfloor|\\lceil", r"greatest integer|smallest integer|least integer",
        "For floor and ceiling, locate the input between consecutive integers. Floor takes the "
        "lower bound and ceiling the upper bound. At an integer both return that integer.",
    ),
    "nested_evaluation": (
        r"\b([a-z])\s*\(\s*\1\s*\(", r"substitut|evaluate.{0,45}first|first.{0,45}compute|iterativ|compute.{0,30}f\(",
        "For a composed function, evaluate the innermost input first and substitute the result "
        "into the outer function. Check each intermediate input is in its domain.",
    ),
    "geometric_sequence": (
        r"geometric|multiplying.{0,65}constant|common ratio", r"common ratio|geometric sequence",
        "For a geometric sequence, express each term as the first term times a power of the common "
        "ratio. Solve for all allowable ratios and check whether the target term depends on the choice.",
    ),
    "negative_exponents": (
        r"\^\s*\{\s*-\d", r"reciprocal|negative exponent|inverse",
        "Evaluate nested expressions from the inside out. A negative exponent on a nonzero "
        "quantity takes the reciprocal of the corresponding positive power.",
    ),
    "modular_powers": (
        r"(?=.*(?:remainder|modulo|divisible by))(?=.*\d\s*\^\s*\{?[a-z0-9])", r"modular arithmetic|powers.{0,60}cycl|equiv|\\mod",
        "For powers modulo a divisor, reduce the bases first. Find a repeat cycle when needed, "
        "then combine the residues and reduce the final result.",
    ),
    "recurrence_threshold": (
        r"smallest.{0,80}exceeds|first.{0,80}exceeds", r"first few terms|recursion step|for n =",
        "For the first threshold crossing of a recurrence, start at the given initial index "
        "and iterate in order. Check the crossing term and all earlier terms.",
    ),
    "recurrence_invariant": (
        r"recurr|sequence", r"fixed point|remain.{0,30}constant|every term|all subsequent terms|all terms|remains the same|will always be|constant modulo|保持不变|remains.{0,25}for all",
        "For a long recurrence, test whether the initial value is a fixed point. Verify by "
        "substitution that the update returns the same value and conclude by induction.",
    ),
    "trig_composition": (
        r"cos.{0,90}cos", r"double.angle|chebyshev|theta.{0,30}pi|cos.{0,10}pi",
        "For an identity of the form f(cos(theta)) = g(theta), choose an angle that gives the "
        "required input to f. Substitute it directly when the identity holds for that angle.",
    ),
    "sum_of_squares": (
        r"squares|\^2.{0,45}\^2", r"identity|2ab|square of the sum",
        "When a sum and a sum of squares are known, square the sum and subtract the sum "
        "of squares. Divide by two for two variables to obtain their product.",
    ),
    "indeterminate_limit": (
        r"limit|\\lim", r"indeterminate|l.h.pital|small.angle|taylor",
        "Try direct substitution before evaluating a quotient limit. For a zero-over-zero "
        "form, compare the first nonzero terms or check the conditions for L’Hôpital’s rule.",
    ),
    "inclusion_exclusion": (
        r"number of|how many|probability", r"inclusion.exclusion",
        "For the size of a union of overlapping cases, add individual counts, subtract "
        "pairwise intersections, then alternate signs for higher intersections.",
    ),
    "polynomial_root_coefficients": (
        r"roots", r"vieta|match.{0,45}coefficient|compar.{0,45}coefficient|韦达",
        "For polynomial root constraints, use Viète’s relations or expand the product of linear "
        "factors and compare coefficients. Check the leading coefficient, signs, and root multiplicities.",
    ),
}


def reasoning_methods(row):
    agreeing = [sample["text"] for sample in row["samples"] if sample["answer"] == row["label"]]
    matches = Counter()
    for name, (question_pattern, solution_pattern, _) in METHODS.items():
        if re.search(question_pattern, row["question"], re.IGNORECASE | re.DOTALL):
            matches[name] = sum(bool(re.search(solution_pattern, text, re.IGNORECASE | re.DOTALL))
                                for text in agreeing)
    return [name for name, count in matches.items() if count >= max(2, (len(agreeing) + 1) // 2)]


def experience_clusters(model, tokenizer, output, inquiries):
    easy = [dict(row, methods=reasoning_methods(row)) for row in inquiries if 8 <= row["votes"] <= 10]
    write_json(output / "experience_sources.json", easy)
    usable = [row for row in easy if row["methods"]]
    if not usable:
        write_json(output / "experience_clusters.json", [])
        return []

    semantic = embeddings(model, tokenizer, [row["question"] for row in usable])
    reasoning = np.array([[name in row["methods"] for name in METHODS] for row in usable],
                         dtype=np.float32)
    reasoning /= np.linalg.norm(reasoning, axis=1, keepdims=True)
    entries = []
    for members in cluster_questions(semantic, reasoning):
        common = set.intersection(*(set(usable[i]["methods"]) for i in members))
        method = next((name for name in METHODS if name in common), None)
        experience = METHODS[method][2] if method else ""
        entries.append(dict(inquiries=[usable[i]["id"] for i in members],
                            method=method, experience=experience, usable=bool(method),
                            representative_question=usable[members[0]]["question"]))
    write_json(output / "experience_clusters.json", entries)
    return entries


def review_entries(model, model_path, output, round_number, inquiries, *, current_only):
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    clusters = experience_clusters(model, tokenizer, output, inquiries)
    current = [dict(cluster, id=f"r{round_number}-c{index}", round=round_number)
               for index, cluster in enumerate(clusters) if cluster["usable"]]
    if current_only:
        write_json(output / "review_experience.json", current)
        return tokenizer, current

    path = output.parent / "experience_memory.json"
    existing = json.loads(path.read_text()) if path.exists() else []
    memory = [entry for entry in existing if entry["round"] != round_number] + current
    temporary = path.with_suffix(".json.tmp")
    write_json(temporary, memory)
    temporary.replace(path)
    return tokenizer, [entry for entry in memory if entry["round"] <= round_number]


def review_matches(model, tokenizer, candidates, memory):
    if not memory or not candidates:
        return [None] * len(candidates)
    queries = embeddings(model, tokenizer, [row["question"] for row in candidates])
    references = embeddings(model, tokenizer, [entry["representative_question"] for entry in memory])
    semantics = np.clip(queries @ references.T, -1, 1)
    matches = []
    for row, semantic_scores in zip(candidates, semantics, strict=True):
        methods = set(reasoning_methods(row))
        # Each memory entry represents one verified method.
        method_norm = len(methods) ** 0.5 if methods else 1.0
        reasoning_scores = [float(entry["method"] in methods) / method_norm for entry in memory]
        scores = [SEMANTIC_WEIGHT * float(semantic) + (1 - SEMANTIC_WEIGHT) * reasoning
                  for semantic, reasoning in zip(semantic_scores, reasoning_scores, strict=True)]
        best = max(range(len(memory)), key=scores.__getitem__)
        entry = memory[best]
        matches.append(dict(experience_id=entry["id"], source_round=entry["round"],
                            semantic=float(semantic_scores[best]), reasoning=reasoning_scores[best],
                            score=scores[best], methods=sorted(methods),
                            experience=entry["experience"]))
    return matches


def extract_experience(model, model_path, output, inquiries):
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    entries = experience_clusters(model, tokenizer, output, inquiries)
    selected = []
    for rule in dict.fromkeys(row["experience"] for row in entries if row["usable"]):
        proposed = "\n".join(f"- {entry}" for entry in [*selected, rule])
        if len(tokenizer.encode(proposed, add_special_tokens=False)) <= EXPERIENCE_TOKENS:
            selected.append(rule)
    if not selected:
        raise RuntimeError("Experience extraction produced no reusable rules")
    knowledge = "\n".join(f"- {entry}" for entry in selected)
    (output / "easy_knowledge.txt").write_text(knowledge + "\n")
    return tokenizer, knowledge


def labeling_prompt(chat, tokenizer, system, question, knowledge, answer_tokens, heading="Easy knowledge"):
    prompt = chat(
        f"{system}\n\n{heading} from earlier problems. Use it only where applicable:\n{knowledge}",
        question,
    )
    if len(tokenizer.encode(prompt, add_special_tokens=False)) + answer_tokens > MAX_MODEL_TOKENS:
        raise ValueError("Experience labeling prompt exceeds the model context budget")
    return prompt
