"""Single-L20 port of R-Zero's full-parameter GRPO training loop."""
import argparse
import gc
import json
import math
import multiprocessing as mp
import time
import traceback
from collections import Counter
from pathlib import Path

import psutil
import torch
from transformers import AutoModelForCausalLM
from vllm import LLM

import run_rzero as shared

OUT = Path("full_round1").resolve()
CLIP_NORM = 1.0
CHUNK = 8_388_608


def record(stage, started, **fields):
    shared.record(stage, started, **fields)


def load_model(path):
    return AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.bfloat16, local_files_only=True,
        attn_implementation="sdpa",
    ).cuda()


class OffloadedAdamW:
    """Keep FP32 master weights and moments on CPU, update bounded GPU chunks."""

    def __init__(self, actor):
        self.master = {}
        self.first = {}
        self.second = {}
        self.steps = 0
        for name, param in actor.named_parameters():
            self.master[name] = param.detach().to(device="cpu", dtype=torch.float32)
            self.first[name] = torch.zeros_like(self.master[name])
            self.second[name] = torch.zeros_like(self.master[name])

    @torch.no_grad()
    def step(self, actor, gradients):
        self.steps += 1
        step = torch.tensor(float(self.steps), device="cuda")
        for name, param in actor.named_parameters():
            cpu_weight = self.master[name].view(-1)
            cpu_first = self.first[name].view(-1)
            cpu_second = self.second[name].view(-1)
            weight = param.view(-1)
            grad = gradients.pop(name).view(-1)
            for start in range(0, weight.numel(), CHUNK):
                part = slice(start, start + CHUNK)
                w = cpu_weight[part].cuda()
                m = cpu_first[part].cuda()
                v = cpu_second[part].cuda()
                g = grad[part]
                # The official worker uses PyTorch's fused AdamW kernel.
                torch._fused_adamw_(
                    [w], [g], [m], [v], [], [step], amsgrad=False,
                    lr=shared.LR, beta1=0.9, beta2=0.999, weight_decay=0.01,
                    eps=1e-8, maximize=False,
                )
                cpu_weight[part].copy_(w)
                cpu_first[part].copy_(m)
                cpu_second[part].copy_(v)
                weight[part].copy_(w)


def measure_memory():
    gib = 1024 ** 3
    return dict(
        peak_allocated_gib=round(torch.cuda.max_memory_allocated() / gib, 3),
        peak_reserved_gib=round(torch.cuda.max_memory_reserved() / gib, 3),
        host_rss_gib=round(psutil.Process().memory_info().rss / gib, 3),
        host_available_gib=round(psutil.virtual_memory().available / gib, 3),
    )


def clear_cuda():
    gc.collect()
    torch.cuda.empty_cache()


def inference_worker(connection, path, operations):
    try:
        shared.OUT = OUT
        started = time.perf_counter()
        engine = LLM(
            model=str(path), dtype="bfloat16", max_model_len=3072,
            gpu_memory_utilization=0.75, max_num_seqs=64, enforce_eager=True,
            seed=42,
        )
        record(operations[0][1] + "_engine_load", started)
        results = []
        for kind, name, prompts, count in operations:
            if kind == "questions":
                results.append(shared.collect_questions(engine, prompts[0], count, name, None))
            else:
                results.append(shared.rollout(engine, prompts, name, n=count))
        connection.send((True, results))
    except BaseException:
        connection.send((False, traceback.format_exc()))
    finally:
        connection.close()


def infer(path, *operations):
    ctx = mp.get_context("spawn")
    receiver, sender = ctx.Pipe(duplex=False)
    process = ctx.Process(target=inference_worker, args=(sender, path, operations))
    process.start()
    sender.close()
    try:
        ok, result = receiver.recv()
        if not ok:
            raise RuntimeError(result)
        return result
    finally:
        receiver.close()
        process.join(20)
        if process.is_alive():
            process.terminate()
            process.join()
        if process.exitcode and process.exitcode != -15:
            raise RuntimeError(f"Inference process exited with {process.exitcode}")


def train(actor_path, ref_path, optimizer, groups, stage, save_path=None):
    started = time.perf_counter()
    print(f"{stage}: loading actor and frozen reference", flush=True)
    torch.cuda.reset_peak_memory_stats()
    actor = load_model(actor_path).train()
    actor.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    if optimizer is None:
        optimizer = OffloadedAdamW(actor)
    if optimizer.steps:
        with torch.no_grad():
            for name, param in actor.named_parameters():
                param.copy_(optimizer.master[name])
    reference = load_model(ref_path).eval().requires_grad_(False)
    examples = []
    for item, rewards in groups:
        mean = sum(rewards) / len(rewards)
        std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / max(len(rewards) - 1, 1))
        examples.extend((item.prompt_token_ids, sample.token_ids, (reward - mean) / (std + 1e-6))
                        for sample, reward in zip(item.outputs, rewards) if sample.token_ids)
    if not any(adv for _, _, adv in examples):
        raise RuntimeError(f"{stage}: no nonzero GRPO advantages")
    tokens = sum(len(completion) for _, completion, _ in examples)
    gradients = {}

    def accumulate(name):
        def hook(param):
            if name in gradients:
                gradients[name].add_(param.grad)
            else:
                gradients[name] = param.grad.float()
            param.grad = None
        return hook

    hooks = [param.register_post_accumulate_grad_hook(accumulate(name))
             for name, param in actor.named_parameters()]
    actor_seconds = time.perf_counter()
    for index, (prompt, completion, advantage) in enumerate(examples, 1):
        with torch.no_grad():
            ref = shared.response_logps(reference, prompt, completion)
            old = shared.response_logps(actor, prompt, completion)
        logp = shared.response_logps(actor, prompt, completion)
        ratio = (logp - old).exp()
        unclipped = -advantage * ratio
        clipped = -advantage * ratio.clamp(0.8, 1.3)
        policy = torch.maximum(unclipped, clipped)
        if advantage < 0:
            policy = policy.clamp(max=-3.0 * advantage)
        difference = ref - logp
        kl = (torch.expm1(difference) - difference).clamp(-10, 10)
        ((policy + shared.BETA * kl).mean() / len(examples)).backward()
        if index % 50 == 0:
            print(f"{stage}: gradients {index}/{len(examples)}", flush=True)
    for hook in hooks:
        hook.remove()
    norm = torch.stack([g.norm() for g in gradients.values()]).norm()
    scale = (CLIP_NORM / (norm + 1e-6)).clamp(max=1)
    torch._foreach_mul_(list(gradients.values()), scale)
    if not torch.isfinite(norm):
        raise RuntimeError(f"{stage}: nonfinite gradient")
    del reference
    clear_cuda()
    optimizer_started = time.perf_counter()
    optimizer.step(actor, gradients)
    torch.cuda.synchronize()
    record(stage, started, sequences=len(examples), output_tokens=tokens,
           grad_norm=float(norm), backward_seconds=round(optimizer_started - actor_seconds, 3),
           adamw_seconds=round(time.perf_counter() - optimizer_started, 3), **measure_memory())
    if save_path is not None:
        started_save = time.perf_counter()
        actor.save_pretrained(save_path, state_dict=optimizer.master, max_shard_size="4GB")
        for name in ("tokenizer.json", "tokenizer_config.json"):
            (save_path / name).hardlink_to(shared.MODEL / name)
        record(stage + "_save", started_save)
    del actor
    clear_cuda()
    return optimizer


def preflight():
    from types import SimpleNamespace
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(shared.MODEL, local_files_only=True)
    prompt = tok.encode(shared.chat(shared.SOLVER_SYSTEM, "What is 1 + 1?"))
    ids = (tok.encode("Thus the answer is 2. ") * 2048)[:2048]
    item = SimpleNamespace(prompt_token_ids=prompt,
                           outputs=[SimpleNamespace(token_ids=ids),
                                    SimpleNamespace(token_ids=ids[:-1])])
    optimizer = train(shared.MODEL, shared.MODEL, None, [(item, [1, 0])], "preflight",
                      OUT / "checkpoint")
    assert optimizer.steps == 1
    assert any(moment.view(-1).abs().max().item() > 0 for moment in optimizer.first.values())


def run():
    round_start = time.perf_counter()
    configuration = dict(
        model="Qwen/Qwen3-4B-Base", challenger_questions=100, candidates=100,
        samples_per_question=10, steps_per_role=2, max_answer_tokens=2048,
        all_actor_parameters_trainable=True, bf16_compute=True,
        fp32_gradient_accumulation=True, fp32_master_and_adamw_moments="CPU", reference="round-start snapshot",
        official_commit="5699329d018d79535b7910abdedf5a6eebf355fd",
    )
    (OUT / "config.json").write_text(json.dumps(configuration, indent=2))
    base = shared.MODEL
    challenge_path = base
    optimizer = None
    ch_prompt = shared.chat(shared.CHALLENGER_SYSTEM, "Generate one new math question now.")
    for step in (1, 2):
        generation = ("questions", f"challenger_generate_{step}", [ch_prompt], 50)
        (generated, valid), = infer(challenge_path, generation)
        score = ("answers", f"challenger_score_{step}",
                 [shared.chat(shared.SOLVER_SYSTEM, q) for _, q in valid], shared.VOTES)
        judged, = infer(base, score)
        started = time.perf_counter()
        penalties = shared.repetition_penalties([q for _, q in valid], len(generated.outputs))
        rewards = [0.0] * len(generated.outputs)
        for (index, _), item, penalty in zip(valid, judged, penalties):
            _, votes = shared.consensus(item.outputs)
            rewards[index] = max(0.0, 1 - 2 * abs(votes / shared.VOTES - 0.5) - penalty)
        record(f"challenger_rewards_{step}", started, positive_rewards=sum(r > 0 for r in rewards))
        new_path = OUT / f"challenger_{step}"
        optimizer = train(challenge_path, base, optimizer, [(generated, rewards)],
                          f"challenger_train_{step}", new_path)
        challenge_path = new_path
    del optimizer
    gc.collect()

    (_, candidates), = infer(challenge_path, ("questions", "candidate_generation", [ch_prompt], 100))
    valid = [q for _, q in candidates]
    voted, = infer(base, ("answers", "candidate_voting",
                          [shared.chat(shared.SOLVER_SYSTEM, q) for q in valid], shared.VOTES))
    started = time.perf_counter()
    rows = [dict(question=q, label=label, votes=count, retained=3 <= count <= 7)
            for q, item in zip(valid, voted)
            for label, count in [shared.consensus(item.outputs)]]
    kept = [row for row in rows if row["retained"]]
    (OUT / "candidates.json").write_text(json.dumps(rows, indent=2))
    record("filter", started, candidates=100, retained=len(kept), pass_rate=len(kept) / 100,
           vote_histogram=dict(Counter(row["votes"] for row in rows)))
    if len(kept) < 2:
        raise RuntimeError("Insufficient retained questions for two Solver updates")
    optimizer = None
    solver_path = base
    for step in (1, 2):
        batch = kept[step - 1::2]
        sampled, = infer(solver_path, ("answers", f"solver_rollout_{step}",
                                      [shared.chat(shared.SOLVER_SYSTEM, row["question"])
                                       for row in batch], shared.VOTES))
        groups = [(item, [float(shared.answer_key(s.text) == row["label"]) for s in item.outputs])
                  for item, row in zip(sampled, batch)]
        new_path = OUT / f"solver_{step}"
        optimizer = train(solver_path, base, optimizer, groups, f"solver_train_{step}", new_path)
        solver_path = new_path
    record("round_total", round_start)
    total = time.perf_counter() - round_start
    (OUT / "estimate.json").write_text(json.dumps(
        dict(round_seconds=total, five_rounds_seconds=5 * total, remaining_four_seconds=4 * total),
        indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(6)
    torch.manual_seed(42)
    if args.preflight:
        OUT = Path("full_preflight").resolve()
    OUT.mkdir(exist_ok=False)
    shared.OUT = OUT
    (preflight if args.preflight else run)()
