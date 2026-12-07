"""Evaluate the base model on the frozen Luna holdouts with the original scoring rule."""
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from vllm import LLM, SamplingParams

import run_rzero as train

ROOT = Path(__file__).resolve().parent


def write_json(path, value):
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    pending.replace(path)


def main():
    todo = []
    for i in range(1, 6):
        directory = ROOT / f'round{i}'
        labels = json.loads((directory / 'holdout_luna_final.json').read_text())
        source = directory / 'holdout_luna_scored.json'
        rows = json.loads(source.read_text())
        assert len(rows) == len(labels) == 500
        assert len({row['id'] for row in rows}) == 500
        for row, label in zip(rows, labels, strict=True):
            assert (row['id'], row['question'], row['answer']) == (
                label['id'], label['question'], label['answer'])
            assert set(row['solvers']) == {'1', '2', '3', '4', '5'}
        destination = directory / 'holdout_luna_scored_with_s0.json'
        if destination.exists():
            saved = json.loads(destination.read_text())
            assert len(saved) == len(rows)
            for old, new in zip(rows, saved, strict=True):
                assert (old['id'], old['question'], old['answer']) == (
                    new['id'], new['question'], new['answer'])
                assert set(new['solvers']) == {'0', '1', '2', '3', '4', '5'}
                assert all(new['solvers'][str(j)] == old['solvers'][str(j)] for j in range(1, 6))
            print(f'C{i} already complete', flush=True)
        else:
            todo.append((i, source, rows, destination))
    if not todo:
        return

    model_config = json.loads((ROOT / 'round1/config.json').read_text())
    write_json(ROOT / 's0_eval_config.json', dict(
        model=model_config['model'], revision=model_config['revision'],
        model_path=str(train.MODEL), adapter=None, temperature=0,
        max_output_tokens=train.MAX_ANSWER, max_model_len=3072,
        dtype='bfloat16', seed=8242, max_num_seqs=64,
        gpu_memory_utilization=0.75, enable_lora=True, max_lora_rank=16,
        system_prompt=train.SOLVER_SYSTEM,
        stop=['<|im_end|>', '<|endoftext|>'],
        scoring_function='run_rzero.answer_key; exact equality after normalization',
        source_label_model='gpt-5.6-luna', questions_per_challenger=500,
    ))
    engine = LLM(model=str(train.MODEL), dtype='bfloat16', enable_lora=True,
                 max_lora_rank=16, max_model_len=3072, max_num_seqs=64,
                 gpu_memory_utilization=0.75, enforce_eager=True, seed=8242)
    greedy = SamplingParams(temperature=0, max_tokens=train.MAX_ANSWER,
                            stop=['<|im_end|>', '<|endoftext|>'])
    for i, source, rows, destination in todo:
        started = time.perf_counter()
        print(f'S0 x C{i}: starting 500 frozen holdout questions', flush=True)
        prompts = [train.chat(train.SOLVER_SYSTEM, row['question']) for row in rows]
        results = engine.generate(prompts, greedy, lora_request=None, use_tqdm=True)
        for row, result in zip(rows, results, strict=True):
            sample = result.outputs[0]
            answer = train.answer_key(sample.text)
            target = train.answer_key(r'\boxed{' + row['answer'] + '}')
            row['solvers']['0'] = dict(
                output=sample.text, answer=answer, correct=bool(answer and answer == target),
                finish_reason=sample.finish_reason, output_tokens=len(sample.token_ids))
        write_json(destination, rows)
        metrics = dict(challenger=i, solver=0, questions=len(rows),
                       correct=sum(row['solvers']['0']['correct'] for row in rows),
                       seconds=round(time.perf_counter() - started, 3),
                       truncated=sum(row['solvers']['0']['finish_reason'] == 'length' for row in rows),
                       source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                       completed_at=datetime.now(timezone.utc).isoformat())
        write_json(destination.with_name('s0_eval_metrics.json'), metrics)
        print(json.dumps(metrics), flush=True)


if __name__ == '__main__':
    main()
