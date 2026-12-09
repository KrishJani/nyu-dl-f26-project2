"""Rejection sampling on TRAIN questions, to build an SFT warm start (src/sft_warmstart.py).

For every train.csv question of the chosen templates, sample K completions (the same GenerationConfig fields
TRL's GRPOTrainer uses for sampling), score them with the starter's arithmetic_reward (unchanged) and keep those
scoring 1.0 that parse_answer accepts and that ended with EOS (not cut off at max_new_tokens). Exact duplicates
per question are dropped.

Sampler (rs.source / --source):
  base+prompt  (default) the BASE model with rs.prompt_version (default p8); temperature from rs, repetition
               penalty / top-p / top-k from the config's grpo: section (or the CLI)
  adapter      a finished run's adapter (rs.from_run, rs.select) with that run's prompt and sampling settings
rs.require_split / --require-split: for NN*NN-NN rows whose factors aren't tens multiples, also require the
tens/ones split in the text (src/split_detect.py, regex only). Other templates: correct is enough.

  python src/rs_collect.py --config configs/grpo_v3_rs.yaml          # settings from the config's rs: section
  python src/rs_collect.py --source adapter --from-run results/grpo_v2b --templates NN*NN-NN --k 8 --out-dir results/x/rs
  python src/rs_collect.py --source base+prompt --prompt-version p8 --require-split --out-dir results/x/rs

Labels: only train.csv answers are read (asserted), and only through arithmetic_reward. No
arithmetic is computed here; the model's own sampled working is what gets kept.

Outputs in --out-dir:
  rs.jsonl    one line per question: id, expression, template, difficulty, gold, n_sampled, n_correct,
              n_correct_truncated, n_correct_split, split_required, n_kept (unique), kept (completion texts)
  stats.json  settings, adapter, totals and acceptance per template (no per-question data)
"""
import inference  # noqa: F401  (sets CUBLAS_WORKSPACE_CONFIG before torch loads)

import argparse
import csv
import json
import sys
import time
from pathlib import Path

from analyze import TEMPLATES, template_of
from common import DATA, INVALID, REPO, parse_answer, reward
from inference import load_base, lora_param_count, set_determinism
from prompts import build_messages, versions
from split_detect import split_applicable, uses_split


SAMPLING_DEFAULTS = {'temperature': 1.0, 'top_p': 1.0, 'top_k': None, 'repetition_penalty': 1.1}


def resolve_base(a, grpo):
    """Base model + a prompt version; sampling settings from the CLI, else the config's grpo: section."""
    s = dict(source='base+prompt', adapter=None, from_run=None, select=None, selected_step=None,
             prompt_version=a.prompt_version or 'p8')
    for k, d in SAMPLING_DEFAULTS.items():
        v = getattr(a, k)
        s[k] = grpo.get(k, d) if v is None else v
    return s


def resolve(a):
    """Adapter, prompt version and sampling settings from a train_grpo.py run (unless given explicitly)."""
    run = a.from_run if a.from_run.is_absolute() else REPO / a.from_run
    cfg = json.loads((run / 'run_config.json').read_text())
    stats = json.loads((run / 'stats.json').read_text())
    step = stats['best_val_step'] if a.select == 'best' else stats['steps']
    adapter = run / (f'adapters/step_{step:05d}' if a.select == 'best' else 'adapter')
    g = cfg['grpo']
    if a.prompt_version and a.prompt_version != cfg['prompt_version']:
        sys.exit(f"--prompt-version {a.prompt_version} != run prompt_version {cfg['prompt_version']}")
    s = dict(source='adapter', adapter=str(adapter), from_run=str(a.from_run), select=a.select, selected_step=step,
             prompt_version=cfg['prompt_version'])
    for k in ('temperature', 'top_p', 'top_k', 'repetition_penalty'):   # same as the run's training sampling
        v = getattr(a, k)
        s[k] = g.get(k, {'temperature': 1.0, 'top_p': 1.0, 'top_k': None, 'repetition_penalty': 1.0}[k]) if v is None else v
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=None, help='take defaults from this YAML\'s rs: section')
    ap.add_argument('--source', choices=['base+prompt', 'adapter'], default=None, help='default base+prompt')
    ap.add_argument('--require-split', action='store_true', default=None,
                    help='NN*NN-NN: keep only completions that use the tens/ones split (regex)')
    ap.add_argument('--from-run', type=Path, default=None, help='adapter source: run dir (default results/grpo_v2b)')
    ap.add_argument('--select', choices=['best', 'final'], default=None)
    ap.add_argument('--prompt-version', default=None, choices=versions(),
                    help='base+prompt: the prompt (default p8); adapter: must equal the run\'s (checked)')
    ap.add_argument('--templates', nargs='+', default=None, help='template names (analyze.py) or "all"; default NN*NN-NN')
    ap.add_argument('--k', type=int, default=None, help='samples per question (default 8)')
    ap.add_argument('--temperature', type=float, default=None, help='default: the run\'s grpo.temperature')
    ap.add_argument('--top-p', dest='top_p', type=float, default=None)
    ap.add_argument('--top-k', dest='top_k', type=int, default=None)
    ap.add_argument('--repetition-penalty', type=float, default=None, help='default: the run\'s grpo.repetition_penalty')
    ap.add_argument('--max-new-tokens', type=int, default=None, help='default 128 (competition limit)')
    ap.add_argument('--batch', type=int, default=8, help='questions per generate() call (x K sequences)')
    ap.add_argument('--data', type=Path, default=DATA / 'train.csv')
    ap.add_argument('--out-dir', type=Path, default=None)
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--limit', type=int, default=0, help='dry runs only: first N selected questions')
    ap.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    a = ap.parse_args()

    rs, grpo = {}, {}
    if a.config:
        sys.path.insert(0, str(REPO / 'src'))
        from train_grpo import load_config
        cfg = load_config(a.config, [])
        rs, grpo = cfg.get('rs', {}), cfg.get('grpo', {})
        a.seed = cfg.get('seed', 42) if a.seed is None else a.seed
    pick = lambda name, default: getattr(a, name) if getattr(a, name) is not None else rs.get(name, default)
    a.from_run = Path(pick('from_run', 'results/grpo_v2b'))
    a.select = pick('select', 'best')
    a.source = pick('source', 'base+prompt')
    a.require_split = bool(pick('require_split', False))
    if a.source == 'base+prompt':   # rs.prompt_version is the sampling prompt for the base model only
        a.prompt_version = pick('prompt_version', None)
    a.templates = pick('templates', ['NN*NN-NN'])
    a.k = int(pick('k', 8))
    a.max_new_tokens = int(pick('max_new_tokens', 128))
    a.out_dir = Path(pick('out_dir', None) or sys.exit('--out-dir (or rs.out_dir in the config) is required'))
    a.seed = 42 if a.seed is None else a.seed
    for k in SAMPLING_DEFAULTS:
        if getattr(a, k) is None and k in rs:
            setattr(a, k, rs[k])
    assert a.max_new_tokens <= 128, 'max_new_tokens must be <= 128'
    names = [t for t, _ in TEMPLATES]
    templates = names if a.templates in (['all'], 'all') else list(a.templates)
    assert set(templates) <= set(names), f'unknown templates {set(templates) - set(names)}; known: {names}'
    s = resolve(a) if a.source == 'adapter' else resolve_base(a, grpo)

    # Labels from train.csv only.
    assert a.data.name == 'train.csv', 'rejection sampling may only use train.csv'
    with open(a.data, newline='') as f:
        rows = [r for r in csv.DictReader(f) if template_of(r['expression']) in templates]
    assert rows and all(r['id'].startswith('train') for r in rows), 'expected train.csv rows'
    if a.limit:
        rows = rows[:a.limit]
    print(f"{len(rows)} train questions ({', '.join(templates)}) x K={a.k} | source {s['source']} adapter {s['adapter']} | "
          f"prompt {s['prompt_version']} T={s['temperature']} top_p={s['top_p']} top_k={s['top_k']} "
          f"rep_penalty={s['repetition_penalty']} max_new_tokens={a.max_new_tokens} seed={a.seed} "
          f"require_split={a.require_split}")

    import torch
    from peft import PeftModel
    from transformers import GenerationConfig
    set_determinism(a.seed)
    t0 = time.monotonic()
    model, tok, dtype = load_base(a.device)
    if s['adapter']:
        model = PeftModel.from_pretrained(model, s['adapter'])
    n_lora = lora_param_count(model) if s['adapter'] else 0
    model.eval()
    # The fields TRL 0.18.1 GRPOTrainer puts in its sampling GenerationConfig.
    gen = GenerationConfig(max_new_tokens=a.max_new_tokens, do_sample=True, pad_token_id=tok.pad_token_id,
                           bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
                           temperature=s['temperature'], top_p=s['top_p'], top_k=s['top_k'],
                           repetition_penalty=s['repetition_penalty'], num_return_sequences=a.k)
    if a.device == 'cuda':
        torch.cuda.reset_peak_memory_stats()

    a.out_dir.mkdir(parents=True, exist_ok=True)
    per_q = []
    with (a.out_dir / 'rs.jsonl').open('w') as f:
        for i in range(0, len(rows), a.batch):
            chunk = rows[i:i + a.batch]
            prompts = [tok.apply_chat_template(build_messages(s['prompt_version'], r['expression']), tokenize=False,
                                               add_generation_prompt=True) for r in chunk]
            inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors='pt').to(a.device)
            with torch.inference_mode():
                ids = model.generate(**inputs, generation_config=gen)
            new = ids[:, inputs['input_ids'].shape[1]:]
            texts = tok.batch_decode(new, skip_special_tokens=True)
            ended = [(row == tok.eos_token_id).any().item() for row in new]
            for j, r in enumerate(chunk):
                ts, es = texts[j * a.k:(j + 1) * a.k], ended[j * a.k:(j + 1) * a.k]
                rewards = reward.arithmetic_reward(ts, answer=[r['answer']] * a.k)   # starter reward, unchanged
                ok = [rw == 1.0 and parse_answer(t) != INVALID for t, rw in zip(ts, rewards)]
                need_split = a.require_split and split_applicable(r['expression'])
                sp = [uses_split(t) for t in ts]
                keep = [o and e and (sp_ or not need_split) for o, e, sp_ in zip(ok, es, sp)]
                kept = list(dict.fromkeys(t for t, k_ in zip(ts, keep) if k_))  # dedupe, keep order
                q = {'id': r['id'], 'expression': r['expression'], 'template': template_of(r['expression']),
                     'difficulty': r['difficulty'], 'gold': int(r['answer']), 'n_sampled': a.k,
                     'n_correct': sum(ok), 'n_correct_truncated': sum(o and not e for o, e in zip(ok, es)),
                     'n_correct_split': sum(o and x for o, x in zip(ok, sp)), 'split_required': need_split,
                     'n_kept': len(kept), 'kept': kept}
                f.write(json.dumps(q) + '\n')
                per_q.append(q)
            print(f'  {min(i + a.batch, len(rows))}/{len(rows)} questions, '
                  f'{sum(q["n_kept"] for q in per_q)} kept so far', flush=True)

    by_t = {}
    for t in templates:
        qs = [q for q in per_q if q['template'] == t]
        if qs:
            by_t[t] = {'questions': len(qs), 'sampled': sum(q['n_sampled'] for q in qs),
                       'correct': sum(q['n_correct'] for q in qs), 'correct_with_split': sum(q['n_correct_split'] for q in qs),
                       'split_required_questions': sum(q['split_required'] for q in qs),
                       'kept_unique': sum(q['n_kept'] for q in qs),
                       'questions_with_none_kept': sum(q['n_kept'] == 0 for q in qs),
                       'pass_rate': sum(q['n_correct'] for q in qs) / sum(q['n_sampled'] for q in qs)}
    stats = {**s, 'k': a.k, 'max_new_tokens': a.max_new_tokens, 'seed': a.seed, 'templates': templates,
             'require_split': a.require_split,
             'data': str(a.data), 'lora_parameters': n_lora,
             'questions': len(per_q), 'sampled': sum(q['n_sampled'] for q in per_q),
             'correct': sum(q['n_correct'] for q in per_q), 'kept_unique': sum(q['n_kept'] for q in per_q),
             'questions_with_none_kept': sum(q['n_kept'] == 0 for q in per_q),
             'by_template': by_t, 'device': a.device, 'dtype': str(dtype).replace('torch.', ''),
             'gpu': torch.cuda.get_device_name() if a.device == 'cuda' else 'cpu',
             'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30 if a.device == 'cuda' else None,
             'total_seconds': time.monotonic() - t0}
    (a.out_dir / 'stats.json').write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: stats[k] for k in ('questions', 'sampled', 'correct', 'kept_unique',
                                            'questions_with_none_kept', 'by_template')}, indent=2))


if __name__ == '__main__':
    main()
