"""Single-GPU, one-round R-Zero timing experiment for Qwen3-4B-Base."""
import argparse
import json
import math
import multiprocessing as mp
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from collections import Counter
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import torch
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from peft import LoraConfig, PeftModel, get_peft_model
from sklearn.cluster import AgglomerativeClustering
from transformers import AutoModelForCausalLM
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

MODEL = Path("model").resolve()
OUT = Path("round1").resolve()
QUESTIONS = 100
VOTES = 10
STEPS = 2
MAX_ANSWER = 2048
LR = 1e-6
BETA = 0.01
CHALLENGER_SYSTEM = (
    "You are an expert competition-math problem setter. Create a new non-trivial "
    "competition problem with a unique short answer. Vary the math field and avoid "
    "famous textbook problems. Output only <question>the full problem</question> "
    "followed by a final answer in \\boxed{}."
)
SOLVER_SYSTEM = r"Please reason step by step, and put your final answer within \boxed{}."
AGRICULTURE_CHALLENGER_SYSTEM = r"""You write quantitative problems about crop nutrition and plant dry matter.
Create a new, self-contained problem about nutrient formulation, dry-weight estimation, or a calculation linking the two.
Vary the crop, scenario, and calculation. Examples of topics are fertilizer blending, nutrient-solution dilution,
nutrient uptake from tissue concentration, dry matter from fresh mass and moisture, and scaling a dried subsample.
Provide every coefficient and assumption needed. State whether percentages use a wet-mass or dry-mass basis when relevant.
Ask for exactly one numeric quantity, specify its unit in the question, and choose values with an exact rational answer.
Output only <question>the full problem</question> followed by the numeric answer in \boxed{} with no unit inside the box."""
AGRICULTURE_SOLVER_SYSTEM = (
    SOLVER_SYSTEM + " Use the requested unit and put only the exact number, without its unit, in the box."
)


def chat(system, user):
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
    )


def answer_key(text):
    start = text.rfind(r"\boxed{")
    if start == -1:
        return None
    start += len(r"\boxed{")
    depth = 1
    for end in range(start, len(text)):
        depth += (text[end] == "{") - (text[end] == "}")
        if depth == 0:
            break
    else:
        return None
    value = re.sub(r"\s+|\\(?:left|right|,|!)", "", text[start:end])
    value = re.sub(r"\\(?:dfrac|tfrac)", r"\\frac", value)
    value = re.sub(r"^\\frac\{([+-]?\d+)\}\{([+-]?\d+)\}$", r"\1/\2", value)
    try:
        return str(Fraction(value))
    except (ValueError, ZeroDivisionError):
        return value or None


QUESTION_PATTERN = re.compile(r"<question>\s*(.+?)\s*</question>", re.DOTALL)


def question_text(text):
    match = QUESTION_PATTERN.search(text)
    return match[1] if match else None


def consensus(samples):
    counts = Counter(key for sample in samples if (key := answer_key(sample.text)))
    return counts.most_common(1)[0] if counts else (None, 0)


def repetition_penalties(questions, batch_size):
    if len(questions) < 2:
        return [1 / batch_size] * len(questions)
    tokens = [question.split() for question in questions]
    smooth = SmoothingFunction().method1
    distances = [[0.0] * len(questions) for _ in questions]
    for i, left in enumerate(tokens):
        for j, right in enumerate(tokens[:i]):
            score = (sentence_bleu([left], right, smoothing_function=smooth)
                     + sentence_bleu([right], left, smoothing_function=smooth)) / 2
            distances[i][j] = distances[j][i] = 1 - score
    clusters = AgglomerativeClustering(
        metric="precomputed", linkage="average", n_clusters=None, distance_threshold=0.5
    ).fit_predict(distances)
    sizes = Counter(clusters)
    return [sizes[cluster] / batch_size for cluster in clusters]


def record(stage, started, **fields):
    row = dict(stage=stage, seconds=round(time.perf_counter() - started, 3), **fields)
    with (OUT / "metrics.jsonl").open("a") as stream:
        stream.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)



def generation_worker(device, config):
    global worker_engine
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    worker_engine = LLM(**config)


def generate_shard(prompts, params, request):
    return worker_engine.generate(prompts, params, lora_request=request, use_tqdm=False)


def close_generation_worker():
    worker_engine.llm_engine.engine_core.shutdown()


class ParallelGenerator:
    def __init__(self, devices, config):
        self.workers = []
        self.local = None
        try:
            for rank, device in enumerate(devices[1:], start=1):
                worker = ProcessPoolExecutor(
                    max_workers=1, mp_context=mp.get_context("spawn"),
                    initializer=generation_worker,
                    initargs=(device, dict(config, seed=config["seed"] + rank)),
                )
                self.workers.append(worker)
            # Start all inference replicas concurrently with the local engine.
            ready = [worker.submit(generate_shard, [], SamplingParams(), None) for worker in self.workers]
            self.local = LLM(**config)
            for future in ready:
                future.result()
        except BaseException:
            self.close()
            raise

    def close(self):
        try:
            closing = [worker.submit(close_generation_worker) for worker in self.workers]
            if self.local is not None:
                self.local.llm_engine.engine_core.shutdown()
            for future in closing:
                future.result()
        finally:
            for worker in self.workers:
                worker.shutdown(cancel_futures=True)

    def generate(self, prompts, params, lora_request=None, use_tqdm=False):
        ranks = min(len(self.workers) + 1, len(prompts) if len(prompts) != 1 else params.n)
        if ranks <= 1:
            return self.local.generate(prompts, params, lora_request=lora_request, use_tqdm=use_tqdm)
        split_samples = len(prompts) == 1
        if split_samples:
            shards = []
            for rank in range(ranks):
                shard_params = params.clone()
                shard_params.n = len(range(rank, params.n, ranks))
                shards.append((prompts, shard_params))
        else:
            shards = [(prompts[rank::ranks], params) for rank in range(ranks)]
        futures = [worker.submit(generate_shard, *shard, lora_request)
                   for worker, shard in zip(self.workers, shards[1:])]
        local = self.local.generate(*shards[0], lora_request=lora_request, use_tqdm=use_tqdm)
        results = [local, *(future.result() for future in futures)]
        if split_samples:
            local[0].outputs = list(chain.from_iterable(shard[0].outputs for shard in results))
            for index, sample in enumerate(local[0].outputs):
                sample.index = index
            return local
        return [results[index % ranks][index // ranks] for index in range(len(prompts))]

def rollout(engine, prompts, stage, request=None, n=1, limit=MAX_ANSWER):
    if not prompts:
        return []
    if stage:
        print(f"{stage}: generating {len(prompts) * n} completions", flush=True)
    started = time.perf_counter()
    items = engine.generate(
        prompts,
        SamplingParams(n=n, temperature=1, top_p=0.99, max_tokens=limit,
                       stop=["<|im_end|>", "<|endoftext|>"]),
        lora_request=request,
        use_tqdm=False,
    )
    samples = [sample for item in items for sample in item.outputs]
    if stage:
        record(stage, started, prompts=len(prompts), completions=len(samples),
               output_tokens=sum(len(sample.token_ids) for sample in samples),
               truncated=sum(sample.finish_reason == "length" for sample in samples))
    return items


def collect_questions(engine, prompt, count, stage, request):
    print(f"{stage}: collecting {count} format-valid questions", flush=True)
    started = time.perf_counter()
    observations = []
    selected = []
    valid = []
    for _ in range(20):
        remaining = count - len(valid)
        if not remaining:
            break
        draw = min(128, max(remaining, math.ceil(remaining / 0.5)))
        result = rollout(engine, [prompt], None, request, n=draw, limit=512)[0]
        observations.extend(result.outputs)
        for sample in result.outputs:
            question = question_text(sample.text)
            if question and len(valid) >= count:
                continue
            if question:
                valid.append((len(selected), question))
            selected.append(sample)
    record(stage, started, prompts=1, completions=len(observations),
           output_tokens=sum(len(sample.token_ids) for sample in observations),
           truncated=sum(sample.finish_reason == "length" for sample in observations),
           format_valid=sum(question_text(sample.text) is not None for sample in observations),
           selected_questions=len(valid))
    (OUT / f"{stage}_outputs.jsonl").write_text("".join(
        json.dumps(dict(text=sample.text, question=question_text(sample.text),
                        finish_reason=sample.finish_reason), ensure_ascii=False) + "\n"
        for sample in observations
    ))
    if len(valid) != count:
        raise RuntimeError(f"{stage}: could not collect {count} format-valid questions")
    return SimpleNamespace(prompt_token_ids=result.prompt_token_ids, outputs=selected), valid


def response_logps(model, prompt, completion):
    ids = torch.tensor([list(prompt) + list(completion)], device="cuda")
    logits = model(input_ids=ids, use_cache=False, logits_to_keep=len(completion) + 1).logits
    logits = logits[:, :-1].float()
    target = ids[:, -len(completion):]
    return logits.gather(-1, target.unsqueeze(-1)).squeeze(-1) - logits.logsumexp(-1)


def train_step(model, optimizer, groups, stage, reference_adapter=None):
    print(f"{stage}: running one optimizer update", flush=True)
    started = time.perf_counter()
    # One on-policy update per fresh batch. At the sampling policy, the PPO
    # ratio is 1 and clipping is inactive, so the detached logp is sufficient.
    examples = []
    for item, rewards in groups:
        mean = sum(rewards) / len(rewards)
        std = math.sqrt(sum((reward - mean) ** 2 for reward in rewards) / len(rewards))
        for sample, reward in zip(item.outputs, rewards):
            if sample.token_ids:
                examples.append((item.prompt_token_ids, sample.token_ids,
                                 (reward - mean) / (std + 1e-6)))
    if not any(advantage for _, _, advantage in examples):
        raise RuntimeError(f"{stage}: no completions with a nonzero training signal")
    optimizer.zero_grad(set_to_none=True)
    loss_total = 0.0
    used = 0
    first_step = stage.endswith("_1")
    for prompt, completion, advantage in examples:
        if first_step and not advantage:
            continue
        if not first_step:
            with torch.no_grad():
                if reference_adapter is None:
                    with model.disable_adapter():
                        ref = response_logps(model, prompt, completion)
                else:
                    actor_adapter = model.active_adapter
                    model.set_adapter(reference_adapter)
                    ref = response_logps(model, prompt, completion)
                    model.set_adapter(actor_adapter)
        logp = response_logps(model, prompt, completion)
        loss = -torch.exp(logp - logp.detach()) * advantage
        if not first_step:
            difference = ref - logp
            loss = loss + BETA * (torch.expm1(difference) - difference)
        loss = loss.mean()
        used += 1
        (loss / len(examples)).backward()
        loss_total += loss.detach().item() / len(examples)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    if not torch.isfinite(norm):
        raise RuntimeError(f"{stage}: nonfinite gradient")
    optimizer.step()
    torch.cuda.synchronize()
    record(stage, started, sequences=len(examples), sequences_backpropagated=used, loss=loss_total,
           grad_norm=norm.item())


def publish(model, name, step, index):
    started = time.perf_counter()
    destination = OUT / f"{name}_{step}"
    model.save_pretrained(destination, selected_adapters=[name], save_embedding_layers=False)
    if name != "default":
        destination /= name
    request = LoRARequest(f"{name}_{step}", index, str(destination))
    record(f"save_{name}_{step}", started)
    return request


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=int, default=QUESTIONS)
    parser.add_argument("--solver-label-source", choices=("solver", "challenger"), default="solver",
                        help="Choose the reward label source. Candidate filtering still uses Solver votes.")
    parser.add_argument("--resume-experience", action="store_true",
                        help="Resume experience labeling from saved inquiry and baseline votes")
    review = parser.add_mutually_exclusive_group()
    review.add_argument("--round-review", action="store_true",
                        help="Retrieve experience only from this round's freshly screened candidates")
    review.add_argument("--review-memory", action="store_true",
                        help="Train Solver first from Base and reuse retrieved experience in labeling and training")
    parser.add_argument("--experience-labels", action="store_true",
                        help="Extract inquiry experience and use it only for pseudo-labeling")
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--previous-dir", type=Path)
    parser.add_argument("--update", choices=("both", "challenger", "solver"), default="both")
    parser.add_argument("--task", choices=("math", "agriculture"), default="math")
    parser.add_argument("--resume-solver", action="store_true",
                        help="Resume the second Solver update from an existing run directory")
    parser.add_argument("--challenger-init", choices=("challenger", "solver"), default="challenger")
    args = parser.parse_args()
    args.review = args.review_memory or args.round_review
    args.experience_labels = args.experience_labels or args.review
    devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = devices.split(",") if devices is not None else [str(i) for i in range(torch.cuda.device_count())]
    if not 1 <= args.gpus <= len(devices):
        parser.error("--gpus must be between one and the number of visible CUDA devices")
    if args.candidates < STEPS:
        parser.error("--candidates must be at least the number of Solver updates")
    if args.gpus > 1:
        os.environ["CUDA_VISIBLE_DEVICES"] = devices[0]
    round_number = args.round
    if round_number < 1:
        parser.error("--round must be positive")
    previous = None
    if round_number > 1:
        previous_dir = (args.previous_dir or Path(f"round{round_number - 1}")).resolve()
        previous = {
            role: previous_dir / f"{role}_{STEPS}" / role
            for role in ("challenger", "solver")
        }
        for path in previous.values():
            if not (path / "adapter_model.safetensors").is_file():
                raise FileNotFoundError(path)
    if args.challenger_init == "solver" and previous is None:
        parser.error("solver initialization requires an earlier round")
    if args.solver_label_source == "challenger" and args.update != "both":
        parser.error("Challenger labels require an updated Challenger in the same round")
    if args.experience_labels and (args.solver_label_source != "solver" or args.update != "both"):
        parser.error("experience labeling requires both roles to update and Solver vote labels")
    if args.update != "both" and (previous is None or args.resume_solver):
        parser.error("single-role updates require a previous checkpoint and a fresh output")
    challenger_init = previous[args.challenger_init] if previous else None
    if args.task == "agriculture":
        challenger_prompt = chat(AGRICULTURE_CHALLENGER_SYSTEM, "Generate one new agriculture question now.")
        solver_system = AGRICULTURE_SOLVER_SYSTEM
    else:
        challenger_prompt = chat(CHALLENGER_SYSTEM, "Generate one new math question now.")
        solver_system = SOLVER_SYSTEM
    OUT = (args.output or Path(f"round{round_number}")).resolve()
    resume = args.resume_solver
    if args.resume_experience:
        if resume or not args.experience_labels:
            parser.error("experience resume requires --experience-labels and a separate resume mode")
        saved_config = json.loads((OUT / "config.json").read_text())
        if (not saved_config.get("experience_labels")
                or saved_config.get("round_review", False) != args.round_review
                or saved_config.get("review_memory", False) != args.review_memory
                or saved_config["round"] != round_number
                or saved_config["candidates"] != args.candidates
                or saved_config["task"] != args.task
                or saved_config["solver_init"] != (str(previous["solver"]) if previous else None)
                or not (OUT / f"challenger_{STEPS}/challenger/adapter_model.safetensors").is_file()
                or not (OUT / "candidate_baseline_votes.jsonl").is_file()
                or (OUT / "solver_1").exists()):
            parser.error("experience resume requires matching config, saved Challenger and baseline votes, and no Solver update")
    kept = solver_checkpoint = metrics = None
    if resume:
        saved_config = json.loads((OUT / "config.json").read_text())
        if (saved_config["task"], saved_config["round"], saved_config["solver_init"]) != (
            args.task, round_number, str(previous["solver"]) if previous else None
        ):
            parser.error("resume arguments must match the saved run configuration")
        if saved_config.get("solver_label_source", "solver") != args.solver_label_source:
            parser.error("resume label source must match the saved run configuration")
        if (saved_config.get("experience_labels", False) != args.experience_labels
                or saved_config.get("round_review", False) != args.round_review
                or saved_config.get("review_memory", False) != args.review_memory):
            parser.error("resume experience setting must match the saved run configuration")
        metrics = [json.loads(line) for line in (OUT / "metrics.jsonl").read_text().splitlines()]
        stages = {row["stage"] for row in metrics}
        if "save_solver_1" not in stages or "save_solver_2" in stages or "round_total" in stages:
            parser.error("resume requires a completed first Solver update and an unfinished second update")
        solver_checkpoint = OUT / "solver_1" / "solver"
        kept = [row for row in json.loads((OUT / "candidates.json").read_text()) if row["retained"]]
        if not (solver_checkpoint / "adapter_model.safetensors").is_file() or len(kept) < STEPS:
            parser.error("resume requires the first Solver adapter and retained candidates")
    elif not args.resume_experience:
        OUT.mkdir(exist_ok=False)
    round_start = time.perf_counter()
    if not resume and not args.resume_experience:
        (OUT / "config.json").write_text(json.dumps(dict(
            model="Qwen/Qwen3-4B-Base", revision="906bfd4b4dc7f14ee4320094d8b41684abff8539",
            candidates=args.candidates, challenger_questions=QUESTIONS, generation_gpus=args.gpus, samples_per_question=VOTES,
            steps_per_role=STEPS, max_answer_tokens=MAX_ANSWER, lora_rank=16, seed=41 + round_number, round=round_number,
            task=args.task, update=args.update, solver_label_source=args.solver_label_source,
            experience_labels=args.experience_labels, review_memory=args.review_memory,
            round_review=args.round_review,
            reference="previous-round checkpoint" if previous else "base model",
            refill_format_invalid_questions=True,
            challenger_init=str(challenger_init) if challenger_init else None,
            solver_init=str(previous["solver"]) if previous else None,
        ), indent=2))
    started = time.perf_counter()
    engine_config = dict(
        model=str(MODEL), dtype="bfloat16", enable_lora=True, max_loras=2,
        max_lora_rank=16, max_model_len=3072, gpu_memory_utilization=0.43,
        max_num_seqs=64, enforce_eager=True, seed=41 + round_number,
    )
    if args.gpus > 1:
        engine = ParallelGenerator(devices[:args.gpus], engine_config)
        try:
            run_round(args, round_start, started, engine, previous, challenger_init,
                      challenger_prompt, solver_system, resume, kept,
                      solver_checkpoint, metrics)
        finally:
            engine.close()
    else:
        run_round(args, round_start, started, LLM(**engine_config), previous, challenger_init,
                  challenger_prompt, solver_system, resume, kept,
                  solver_checkpoint, metrics)


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def vote_samples(item):
    return [dict(text=sample.text, answer=answer_key(sample.text),
                 finish_reason=sample.finish_reason) for sample in item.outputs]


def relabel_with_experience(model, engine, solver_system, solver_request, inquiries, rows):
    from rzero_experience import extract_experience, labeling_prompt

    tokenizer, knowledge = extract_experience(model, MODEL, OUT, inquiries)
    selected = [(index, row) for index, row in enumerate(rows) if row["retained"]]
    prompts = [
        labeling_prompt(chat, tokenizer, solver_system, row["question"], knowledge, MAX_ANSWER)
        for _, row in selected
    ]
    results = rollout(engine, prompts, "experience_candidate_voting", solver_request, n=VOTES)
    with (OUT / "candidate_experience_votes.jsonl").open("w") as stream:
        for (index, row), item in zip(selected, results, strict=True):
            label, votes = consensus(item.outputs)
            row.update(baseline_label=row["label"], baseline_votes=row["votes"],
                       solver_filter_passed=True, label=label, votes=votes,
                       retained=label is not None)
            stream.write(json.dumps(dict(id=index, **row, samples=vote_samples(item)),
                                    ensure_ascii=False) + "\n")


def relabel_with_review(model, engine, solver_system, solver_request, round_number, baseline, rows, *, current_only):
    from rzero_experience import REVIEW_THRESHOLD, labeling_prompt, review_matches, review_entries

    sources = [dict(row, id=f"candidate-{row['id']}") for row in baseline if 8 <= row["votes"] <= 10]
    tokenizer, entries = review_entries(model, MODEL, OUT, round_number, sources, current_only=current_only)
    screened = [row for row in baseline if row["retained"]]
    matches = review_matches(model, tokenizer, screened, entries)
    prompts = []
    records = []
    for original, match in zip(screened, matches, strict=True):
        row = rows[original["id"]]
        row.update(baseline_label=row["label"], baseline_votes=row["votes"], solver_filter_passed=True)
        matched = match is not None and match["score"] >= REVIEW_THRESHOLD
        if matched:
            row["review_prompt"] = labeling_prompt(
                chat, tokenizer, solver_system, row["question"], match["experience"],
                MAX_ANSWER, heading="Review experience",
            )
            prompts.append(row["review_prompt"])
        records.append((original["id"], row, match, matched))

    results = iter(rollout(engine, prompts, "review_candidate_voting", solver_request, n=VOTES))
    with (OUT / "candidate_experience_votes.jsonl").open("w") as stream:
        for index, row, match, matched in records:
            samples = None
            label, votes = None, None
            if matched:
                item = next(results)
                label, votes = consensus(item.outputs)
                samples = vote_samples(item)
                if label is not None:
                    row.update(label=label, votes=votes)
                else:
                    # Use the original prompt with its original label if the new vote is unparseable.
                    del row["review_prompt"]
            stream.write(json.dumps(dict(id=index, **row, match=match,
                                         threshold=REVIEW_THRESHOLD, repolled=matched,
                                         review_label=label, review_votes=votes, samples=samples),
                                    ensure_ascii=False) + "\n")
    record("round_review" if current_only else "review_memory", time.perf_counter(),
           entries=len(entries), screened=len(screened), threshold=REVIEW_THRESHOLD,
           repolled=len(prompts), older_matches=sum(matched and match["source_round"] < round_number
                                                  for _, _, match, matched in records))


def run_round(args, round_start, started, engine, previous, challenger_init,
              challenger_prompt, solver_system, resume, kept, solver_checkpoint, metrics):
    round_number = args.round
    torch.manual_seed(41 + round_number)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, local_files_only=True,
        attn_implementation="sdpa",
    ).to("cuda")
    config = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "k_proj",
                       "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                        task_type="CAUSAL_LM")
    challenge_request = solver_request = None
    if resume:
        model = PeftModel.from_pretrained(base, solver_checkpoint, adapter_name="solver", is_trainable=True)
        if previous:
            model.load_adapter(previous["solver"], adapter_name="frozen_b")
        solver_request = LoRARequest("solver_1", STEPS + 1, str(solver_checkpoint))
    elif previous is None:
        model = get_peft_model(base, config, adapter_name="challenger")
        model.add_adapter("solver", config)
    else:
        model = PeftModel.from_pretrained(base, challenger_init,
                                         adapter_name="challenger", is_trainable=True)
        model.load_adapter(previous["solver"], adapter_name="solver", is_trainable=True)
        model.load_adapter(challenger_init, adapter_name="frozen_a")
        model.load_adapter(previous["solver"], adapter_name="frozen_b")
        challenge_request = LoRARequest("previous_challenger", 11, str(challenger_init))
        solver_request = LoRARequest("previous_solver", 12, str(previous["solver"]))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    record("resume_solver_initialize" if resume else "initialize", started)
    inquiries = []
    if args.review_memory and previous is None and not resume and not args.resume_experience:
        publish(model, "challenger", STEPS, STEPS)
    elif not resume and not args.resume_experience and args.update != "solver":
        model.set_adapter("challenger")
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                      lr=LR, weight_decay=0.01)
        for step in range(1, STEPS + 1):
            generated, valid = collect_questions(engine, challenger_prompt, QUESTIONS // STEPS,
                                                  f"challenger_generate_{step}", challenge_request)
            judged = rollout(engine, [chat(solver_system, q) for _, q in valid],
                             f"challenger_score_{step}", solver_request, n=VOTES)
            started = time.perf_counter()
            penalties = repetition_penalties([q for _, q in valid], len(generated.outputs))
            rewards = [0.0] * len(generated.outputs)
            question_scores = []
            for (index, question), item, penalty in zip(valid, judged, penalties):
                label, votes = consensus(item.outputs)
                rewards[index] = max(0.0, 1 - 2 * abs(votes / VOTES - 0.5) - penalty)
                question_scores.append(dict(question=question, label=label, votes=votes,
                                            penalty=penalty, reward=rewards[index]))
            (OUT / f"challenger_scores_{step}.json").write_text(json.dumps(question_scores, indent=2))
            if args.experience_labels:
                traces = [
                    dict(row, id=f"{step}-{index}", samples=vote_samples(item))
                    for (index, _), row, item in zip(valid, question_scores, judged, strict=True)
                ]
                (OUT / f"challenger_solver_rollouts_{step}.jsonl").write_text(
                    "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in traces)
                )
                inquiries.extend(row for row in traces if 8 <= row["votes"] <= 10)
            record(f"challenger_rewards_{step}", started, valid_questions=len(valid),
                   positive_rewards=sum(reward > 0 for reward in rewards))
            train_step(model, optimizer, [(generated, rewards)], f"challenger_train_{step}",
                       "frozen_a" if previous else None)
            challenge_request = publish(model, "challenger", step, step)
        del optimizer

    elif not resume and not args.resume_experience:
        (OUT / f"challenger_{STEPS}").symlink_to(previous["challenger"].parent, target_is_directory=True)

    if args.update == "challenger":
        (OUT / f"solver_{STEPS}").symlink_to(previous["solver"].parent, target_is_directory=True)
        record("round_total", round_start)
        return

    saved_candidates = OUT / "candidates.json"
    if args.resume_experience and saved_candidates.is_file():
        rows = json.loads(saved_candidates.read_text())
        votes = read_jsonl(OUT / "candidate_experience_votes.jsonl")
        if len(rows) != args.candidates or not votes or any(
            (row["question"], row["label"], row["votes"], row["retained"]) !=
            tuple(rows[row["id"]][key] for key in ("question", "label", "votes", "retained"))
            for row in votes
        ) or {row["id"] for row in votes} != {
            index for index, row in enumerate(rows) if row.get("solver_filter_passed")
        }:
            raise RuntimeError("Saved candidates do not match experience votes")
        kept = [row for row in rows if row["retained"]]
        if len(kept) < STEPS:
            raise RuntimeError("Insufficient saved labeled candidates for Solver updates")
        record("resume_experience_labels", time.perf_counter(), retained=len(kept))
    elif not resume:
        if args.resume_experience:
            inquiries = [
                row for step in range(1, STEPS + 1)
                for row in read_jsonl(OUT / f"challenger_solver_rollouts_{step}.jsonl")
                if 8 <= row["votes"] <= 10
            ] if not args.review else []
            baseline = read_jsonl(OUT / "candidate_baseline_votes.jsonl")
            if len(baseline) != args.candidates or any(
                row["id"] != index for index, row in enumerate(baseline)
            ):
                raise RuntimeError("Saved baseline votes do not match the candidate count and order")
            rows = [{key: row[key] for key in ("question", "label", "votes", "retained")}
                    for row in baseline]
            started = time.perf_counter()
        else:
            generated, candidates = collect_questions(engine, challenger_prompt, args.candidates,
                                              "candidate_generation", challenge_request)
            valid = [question for _, question in candidates]
            voted = rollout(engine, [chat(solver_system, q) for q in valid], "candidate_voting", solver_request, n=VOTES)
            started = time.perf_counter()
            rows = [dict(question=q, label=label, votes=count, retained=3 <= count <= 7)
                    for q, item in zip(valid, voted)
                    for label, count in [consensus(item.outputs)]]
            if args.solver_label_source == "challenger":
                for row, (index, _) in zip(rows, candidates, strict=True):
                    completion = generated.outputs[index].text
                    question_end = QUESTION_PATTERN.search(completion).end()
                    challenger_label = answer_key(completion[question_end:])
                    row.update(solver_label=row["label"], challenger_label=challenger_label,
                               solver_filter_passed=row["retained"])
                    row["label"] = challenger_label
                    row["retained"] = row["retained"] and challenger_label is not None
                record("challenger_labels", started,
                       labeled=sum(row["challenger_label"] is not None for row in rows),
                       missing_after_solver_filter=sum(
                           row["solver_filter_passed"] and row["challenger_label"] is None for row in rows),
                       comparable=sum(row["retained"] for row in rows),
                       agreed=sum(row["retained"] and row["challenger_label"] == row["solver_label"]
                                  for row in rows))
            if args.experience_labels:
                with (OUT / "candidate_baseline_votes.jsonl").open("w") as stream:
                    for index, (row, item) in enumerate(zip(rows, voted, strict=True)):
                        stream.write(json.dumps(dict(id=index, **row, samples=vote_samples(item)),
                                                ensure_ascii=False) + "\n")
        if args.review:
            if not args.resume_experience:
                baseline = read_jsonl(OUT / "candidate_baseline_votes.jsonl")
            relabel_with_review(model, engine, solver_system, solver_request, round_number, baseline, rows,
                                current_only=args.round_review)
        elif args.experience_labels:
            relabel_with_experience(model, engine, solver_system, solver_request, inquiries, rows)

        kept = [row for row in rows if row["retained"]]
        (OUT / "candidates.json").write_text(json.dumps(rows, indent=2))
        record("filter", started, candidates=args.candidates, valid_questions=len(rows),
               retained=len(kept), pass_rate=len(kept) / args.candidates,
               vote_histogram=dict(Counter(row["votes"] for row in rows)))
        if len(kept) < STEPS:
            raise RuntimeError("Insufficient retained questions for two Solver steps")

    model.set_adapter("solver")
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=LR, weight_decay=0.01)
    if resume:
        optimizer_state = OUT / "solver_1" / "optimizer.pt"
        if optimizer_state.is_file():
            optimizer.load_state_dict(torch.load(optimizer_state, map_location="cpu", weights_only=True))
        else:
            print("Solver optimizer state was not saved. Reinitializing AdamW.", flush=True)
    for step in range(2 if resume else 1, STEPS + 1):
        batch = kept[step - 1::STEPS]
        prompts = [row.get("review_prompt") or chat(solver_system, row["question"]) for row in batch]
        sampled = rollout(engine, prompts,
                          f"solver_rollout_{step}", solver_request, n=VOTES)
        groups = [(item, [float(answer_key(sample.text) == row["label"])
                          for sample in item.outputs]) for item, row in zip(sampled, batch)]
        if args.solver_label_source == "challenger":
            record(f"solver_label_rewards_{step}", time.perf_counter(), questions=len(groups),
                   any_match=sum(any(rewards) for _, rewards in groups),
                   mixed_rewards=sum(any(rewards) and not all(rewards) for _, rewards in groups))
        train_step(model, optimizer, groups, f"solver_train_{step}",
                   "frozen_b" if previous else None)
        if step == 1:
            checkpoint = OUT / "solver_1"
            checkpoint.mkdir(exist_ok=True)
            torch.save(optimizer.state_dict(), checkpoint / "optimizer.pt")
        solver_request = publish(model, "solver", step, STEPS + step)
    if resume:
        elapsed_before_resume = sum(row["seconds"] for row in metrics)
        record("round_total", round_start - elapsed_before_resume, resumed=True)
    else:
        record("round_total", round_start)


if __name__ == "__main__":
    main()
