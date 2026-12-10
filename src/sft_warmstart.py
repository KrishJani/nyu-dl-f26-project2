"""SFT warm start on rejection-sampled completions (src/rs_collect.py), then a greedy validation eval.

Trains a NEW LoRA (same LoRA config as the GRPO run: the config's lora: section) on the base model,
on the kept completions only: prompt = the run's fixed prompt version built from the expression,
target = completion + <|im_end|>, loss on the target tokens only. The resulting adapter is
  1. the SFT-only result (evaluated on validation with eval.py: same greedy decoding, parser and
     repetition penalty as every other eval), and
  2. the starting point of GRPO: train_grpo.py loads it when the config sets init_adapter.

  python src/sft_warmstart.py --config configs/grpo_v3_rs.yaml

Config keys (sft: section): output_dir, data (rs.jsonl; default <rs.out_dir>/rs.jsonl), learning_rate,
epochs, batch_size, gradient_accumulation_steps, lr_scheduler_type, warmup_ratio, max_grad_norm,
max_per_question (cap on kept completions per question; null = all), prompt_distillation (allow completions
sampled with a different prompt than the run's prompt_version; the SFT prompt is always the run's).
Outputs in sft.output_dir: adapter/, train_log.csv, stats.json, val/ (eval.py output + analysis.md).
"""
import inference  # noqa: F401  (sets CUBLAS_WORKSPACE_CONFIG before torch loads)

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from common import DATA, PARAM_CAP, REPO
from inference import load_base, lora_param_count
from prompts import build_messages
from train_grpo import load_config, write_csv


def build_examples(tok, rs_path, pv, max_per_question=None, limit=0):
    """(input_ids, labels) per kept completion; labels are -100 on the prompt."""
    end = tok.convert_tokens_to_ids('<|im_end|>')
    assert end == tok.eos_token_id, 'expected <|im_end|> as EOS (Qwen2.5 Instruct)'
    qs = [json.loads(line) for line in open(rs_path)]
    assert all(q['id'].startswith('train') for q in qs), 'SFT data must come from train.csv'
    if limit:
        qs = qs[:limit]
    ex = []
    for q in qs:
        prompt = tok.apply_chat_template(build_messages(pv, q['expression']), tokenize=True, add_generation_prompt=True)
        for c in q['kept'][:max_per_question] if max_per_question else q['kept']:
            target = tok(c, add_special_tokens=False)['input_ids'] + [end]
            ex.append({'input_ids': prompt + target, 'labels': [-100] * len(prompt) + target})
    return ex, len(qs), sum(q['n_kept'] > 0 for q in qs)


def collate(pad_id):
    import torch

    def f(batch):
        n = max(len(b['input_ids']) for b in batch)
        ids = torch.full((len(batch), n), pad_id)
        lab = torch.full((len(batch), n), -100)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):   # right padding for training
            k = len(b['input_ids'])
            ids[i, :k], lab[i, :k], att[i, :k] = torch.tensor(b['input_ids']), torch.tensor(b['labels']), 1
        return {'input_ids': ids, 'labels': lab, 'attention_mask': att}
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--set', action='append', default=[], metavar='KEY=VALUE')
    ap.add_argument('--device', default='cuda', choices=['cuda', 'cpu'], help='cpu: dry runs only')
    ap.add_argument('--limit', type=int, default=0, help='dry runs only: first N questions of rs.jsonl')
    ap.add_argument('--no-eval', action='store_true')
    ap.add_argument('--eval-extra', default='', help='extra eval.py args (dry runs: "--limit 4")')
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    sc, lc, pv, seed = cfg['sft'], cfg['lora'], cfg['prompt_version'], int(cfg.get('seed', 42))
    out = REPO / sc['output_dir']
    rs_path = REPO / (sc.get('data') or f"{cfg['rs']['out_dir']}/rs.jsonl")
    rs_stats = json.loads((rs_path.parent / 'stats.json').read_text())
    if rs_stats['prompt_version'] != pv:
        # Prompt distillation: completions sampled with one prompt (e.g. base model + p8) are trained under the
        # run's prompt (e.g. p7), so the fixed train/inference prompt stays the run's. Must be asked for explicitly.
        assert sc.get('prompt_distillation'), (f"rs.jsonl was sampled with {rs_stats['prompt_version']} but the run "
                                               f"uses {pv}: set sft.prompt_distillation: true to train on it anyway")
        print(f"Prompt distillation: sampled with {rs_stats['prompt_version']}, SFT/GRPO/inference use {pv}")
    out.mkdir(parents=True, exist_ok=True)
    if cfg.get('status'):   # e.g. PENDING APPROVAL: in the log, the folder and stats.json
        print(f"##### {cfg['status']}")
        (out / 'PENDING_APPROVAL.txt' if 'PENDING' in cfg['status'] else out / 'STATUS.txt').write_text(cfg['status'] + '\n')
    (out / 'sft_config.json').write_text(json.dumps({'sft': sc, 'lora': lc, 'prompt_version': pv, 'seed': seed,
                                                     'rs': str(rs_path), 'rs_stats': rs_stats}, indent=2))

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainingArguments, set_seed
    set_seed(seed)
    t0 = time.monotonic()
    model, tok, dtype = load_base(a.device)
    ex, n_q, n_q_used = build_examples(tok, rs_path, pv, sc.get('max_per_question'), a.limit)
    assert ex, f'no kept completions in {rs_path}'
    print(f'SFT examples: {len(ex)} completions from {n_q_used}/{n_q} questions ({rs_path})')

    model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=lc['r'], lora_alpha=lc['alpha'],
                                             target_modules=lc['target_modules'], lora_dropout=lc.get('dropout', 0.0),
                                             bias='none'))
    for p in model.parameters():  # FP32 trainable adapters, as in train_grpo.py
        if p.requires_grad:
            p.data = p.data.float()
    n = lora_param_count(model)
    print(f'Trainable parameters: {n:,}')
    assert 0 < n <= PARAM_CAP and n == sum(p.numel() for p in model.parameters() if p.requires_grad)

    bf16 = dtype == torch.bfloat16
    args = TrainingArguments(
        output_dir=str(out / 'trainer'), seed=seed, num_train_epochs=float(sc.get('epochs', 2)),
        per_device_train_batch_size=int(sc.get('batch_size', 8)),
        gradient_accumulation_steps=int(sc.get('gradient_accumulation_steps', 1)),
        learning_rate=float(sc.get('learning_rate', 5e-5)), lr_scheduler_type=sc.get('lr_scheduler_type', 'linear'),
        warmup_ratio=float(sc.get('warmup_ratio', 0.0)), max_grad_norm=float(sc.get('max_grad_norm', 1.0)),
        weight_decay=0.0, bf16=bf16 and a.device == 'cuda', fp16=(not bf16) and a.device == 'cuda',
        use_cpu=a.device == 'cpu', logging_steps=1, save_strategy='no', report_to='none',
        remove_unused_columns=False, dataloader_drop_last=False)
    trainer = Trainer(model=model, args=args, train_dataset=Dataset.from_list(ex), data_collator=collate(tok.pad_token_id))
    if a.device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    trainer.train()
    model.save_pretrained(str(out / 'adapter'))
    tok.save_pretrained(str(out / 'adapter'))
    logs = [h for h in trainer.state.log_history if 'loss' in h]
    write_csv(out / 'train_log.csv', logs)
    stats = {'status': cfg.get('status'), 'kind': 'sft', 'trainable_parameters': n, 'examples': len(ex), 'questions': n_q,
             'questions_used': n_q_used, 'steps': trainer.state.global_step, 'epochs': args.num_train_epochs,
             'first_loss': logs[0]['loss'] if logs else None, 'last_loss': logs[-1]['loss'] if logs else None,
             'seed': seed, 'prompt_version': pv, 'rs': str(rs_path.relative_to(REPO)),
             'sampled_with': {k: rs_stats.get(k) for k in ('source', 'prompt_version', 'adapter', 'require_split')},
             'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30 if a.device == 'cuda' else None,
             'gpu': torch.cuda.get_device_name() if a.device == 'cuda' else 'cpu', 'seconds': time.monotonic() - t0}
    (out / 'stats.json').write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    del trainer, model
    if a.device == 'cuda':
        torch.cuda.empty_cache()

    if a.no_eval:
        return
    # SFT-only result: the standard eval.py path, with the GRPO run's prompt and inference penalty.
    val = DATA / 'validation.csv'
    cmd = [sys.executable, str(REPO / 'src/eval.py'), '--data', str(val), '--adapter', str(out / 'adapter'),
           '--prompt-version', pv, '--repetition-penalty', str(cfg['eval']['repetition_penalty']),
           '--batch', str(cfg['eval'].get('batch', 8)), '--max-new-tokens', str(cfg['eval'].get('max_new_tokens', 128)),
           '--device', a.device, '--out-dir', str(out / 'val')] + a.eval_extra.split()
    print('$', ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    subprocess.run([sys.executable, str(REPO / 'src/analyze.py'), str(out / 'val/predictions.jsonl'),
                    '--gold', str(val), '--md', str(out / 'val/analysis.md')], check=True, stdout=subprocess.DEVNULL)


if __name__ == '__main__':
    main()
