"""Deterministic greedy evaluation of the base model or a LoRA adapter.

Mirrors starter/baseline.py `predict` (same model load, dtype rule, chat
template, left padding, generate() call, decoding and parser) and adds:
configurable max_new_tokens / prompt version, per-row token counts, a
truncation flag, and a stats.json with GPU name, wall time and peak memory.

Usage:
  python src/eval.py --data data/validation.csv --out-dir results/base_val_t128
  python src/eval.py --data data/validation.csv --adapter results/starter_grpo_s42/adapter \
      --max-new-tokens 64 --out-dir results/starter_grpo_s42_val_t64

Rules this script respects: one greedy completion per question, the fixed
parser (starter/reward.py:parse_answer, imported), a prompt built from the
expression only. difficulty is read solely to print per-difficulty accuracy.
"""
import os

# Must be set before torch initialises cuBLAS, for run-to-run determinism.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

from common import DIFFICULTIES, INVALID, MODEL, PARAM_CAP, parse_answer
from prompts import PROMPTS, build_messages


def load_base(device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if device == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('No CUDA GPU visible. Use --device cpu only for smoke tests.')
        # Same rule as the starter: BF16 on Ampere+, FP16 on V100/T4.
        bf16 = torch.cuda.get_device_capability()[0] >= 8
        dtype = torch.bfloat16 if bf16 else torch.float16
    else:
        dtype = torch.float32
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side='left')
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype, attn_implementation='sdpa').to(device)
    return model, tok, dtype


def lora_param_count(model):
    return sum(p.numel() for n, p in model.named_parameters() if 'lora_' in n)


def eos_ids(model, tok):
    ids = model.generation_config.eos_token_id
    ids = set(ids if isinstance(ids, (list, tuple)) else [ids])
    ids.add(tok.eos_token_id)
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--adapter', type=Path, default=None)
    ap.add_argument('--max-new-tokens', type=int, default=128)
    ap.add_argument('--prompt-version', default='v0', choices=sorted(PROMPTS))
    ap.add_argument('--batch', type=int, default=8, help='8 matches starter predict; padding can change greedy outputs slightly, so keep it fixed when comparing runs.')
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--limit', type=int, default=0, help='debug only: first N rows')
    ap.add_argument('--device', default='cuda', choices=['cuda', 'cpu'], help='cpu is for smoke tests only')
    ap.add_argument('--seed', type=int, default=0, help='greedy decoding does not sample; seed only pins any residual RNG use')
    a = ap.parse_args()
    if a.max_new_tokens > 128:
        sys.exit('max_new_tokens must be <= 128 (competition rule).')

    import torch
    import transformers
    import peft
    torch.manual_seed(a.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    t_start = time.monotonic()
    model, tok, dtype = load_base(a.device)
    n_lora = None
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(a.adapter))
        n_lora = lora_param_count(model)
        print(f'Trainable parameters: {n_lora:,}')
        assert 0 < n_lora <= PARAM_CAP, f'adapter has {n_lora:,} params > cap {PARAM_CAP:,}'
    model.eval()
    model.config.use_cache = True
    stop_ids = eos_ids(model, tok)

    with open(a.data, newline='') as f:
        rows = list(csv.DictReader(f))
    if a.limit:
        rows = rows[:a.limit]
    labeled = bool(rows) and 'answer' in rows[0]

    if a.device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    t_gen = time.monotonic()
    records = []
    for i in range(0, len(rows), a.batch):
        batch = rows[i:i + a.batch]
        prompts = [tok.apply_chat_template(build_messages(a.prompt_version, r['expression']), tokenize=False, add_generation_prompt=True) for r in batch]
        inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors='pt').to(a.device)
        with torch.inference_mode():
            # Identical call to starter predict (inherits the model's generation_config).
            ids = model.generate(**inputs, max_new_tokens=a.max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id, use_cache=True)
        gen = ids[:, inputs['input_ids'].shape[1]:].tolist()
        texts = tok.batch_decode(ids[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        prompt_lens = inputs['attention_mask'].sum(1).tolist()
        for r, t, g, pl in zip(batch, texts, gen, prompt_lens):
            stop = next((j for j, x in enumerate(g) if x in stop_ids), None)
            pred = parse_answer(t)
            rec = {'id': r['id'], 'expression': r['expression'], 'difficulty': r.get('difficulty'),
                   'prediction': pred, 'completion': t,
                   'n_gen_tokens': stop if stop is not None else len(g),  # content tokens, excl. EOS
                   'hit_max': stop is None, 'prompt_tokens': pl}
            if labeled:
                rec['gold'] = int(r['answer'])
                rec['correct'] = pred == rec['gold']
            records.append(rec)
        print(f'  {min(i + a.batch, len(rows))}/{len(rows)}', flush=True)
    gen_seconds = time.monotonic() - t_gen

    a.out_dir.mkdir(parents=True, exist_ok=True)
    with (a.out_dir / 'predictions.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['id', 'answer'])
        w.writeheader()
        w.writerows({'id': r['id'], 'answer': r['prediction']} for r in records)
    with (a.out_dir / 'predictions.jsonl').open('w') as f:
        for r in records:
            f.write(json.dumps(r) + '\n')

    acc = {}
    if labeled:
        for level in ('all',) + DIFFICULTIES:
            sub = [r for r in records if level == 'all' or r['difficulty'] == level]
            if sub:
                acc[level] = {'acc': sum(r['correct'] for r in sub) / len(sub), 'n': len(sub)}
                # Same print format as starter/baseline.py predict.
                print(f"{level}: {acc[level]['acc']:.2%} (n={len(sub)})")

    n = max(len(records), 1)
    stats = {
        'data': str(a.data), 'adapter': str(a.adapter) if a.adapter else None,
        'max_new_tokens': a.max_new_tokens, 'prompt_version': a.prompt_version, 'batch': a.batch,
        'n_rows': len(records), 'accuracy': acc,
        'invalid_rate': sum(r['prediction'] == INVALID for r in records) / n,
        'truncated_rate': sum(r['hit_max'] for r in records) / n,
        'mean_gen_tokens': sum(r['n_gen_tokens'] for r in records) / n,
        'lora_parameters': n_lora,
        'device': a.device, 'dtype': str(dtype).replace('torch.', ''),
        'gpu': torch.cuda.get_device_name() if a.device == 'cuda' else platform.processor(),
        'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30 if a.device == 'cuda' else None,
        'generation_seconds': gen_seconds, 'total_seconds': time.monotonic() - t_start,
        'generation_config': {k: v for k, v in model.generation_config.to_dict().items()
                              if k in ('do_sample', 'temperature', 'top_p', 'top_k', 'repetition_penalty', 'eos_token_id', 'pad_token_id')},
        'versions': {'python': platform.python_version(), 'torch': torch.__version__, 'cuda': torch.version.cuda,
                     'transformers': transformers.__version__, 'peft': peft.__version__},
        'seed': a.seed,
    }
    (a.out_dir / 'stats.json').write_text(json.dumps(stats, indent=2))
    print(f"invalid={stats['invalid_rate']:.2%} truncated={stats['truncated_rate']:.2%} "
          f"mean_tokens={stats['mean_gen_tokens']:.1f} peak_gib={stats['peak_allocated_gib']} "
          f"gen_s={gen_seconds:.1f}")
    print(f'Saved {len(records)} predictions to {a.out_dir}')


if __name__ == '__main__':
    main()
