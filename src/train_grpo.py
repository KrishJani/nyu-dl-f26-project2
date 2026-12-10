"""LoRA + GRPO training (TRL 0.18.1 / PEFT 0.15.2), configured by a YAML in configs/.

  python src/train_grpo.py --config configs/grpo_v1.yaml
  python src/train_grpo.py --config configs/grpo_v1.yaml --set grpo.learning_rate=5e-5 --set name=lr5e-5

Rules enforced here:
  - trains ONLY on data/train.csv (asserted); validation.csv is only used for greedy
    evaluation every N steps (logging / model selection), never as training data.
  - reward = starter/reward.py:arithmetic_reward, passed to TRL unchanged (default), or with
    reward.partial_credit: true the starter reward + closeness credit for valid wrong answers (src/rewards.py).
  - one fixed prompt version for the whole run; prompts see the expression only.
    difficulty / template are used only to ORDER or OVERSAMPLE training rows.
  - <= 1,000,000 trainable LoRA parameters (asserted, printed).

Outputs in <output_dir>:
  run_config.json      resolved config (a resume refuses to continue if it changed)
  checkpoint-*/        HF checkpoints every checkpoint.save_steps (resume on requeue)
  adapters/step_*/     LoRA snapshot at every validation eval (for model selection)
  adapter/             final adapter
  train_log.csv        per-step reward, reward_std, frac_reward_zero_std, lengths, loss, lr ...
  val_log.csv          per-eval greedy validation accuracy: overall / difficulty / template, and NN*NN-NN
                       tens/ones split usage (split_rate, acc_with_split, acc_without_split; src/split_detect.py)
  val_step_*.jsonl     completions of each validation eval
  reward.svg           reward + zero-variance fraction + validation accuracy curves
  stats.json           params, time, peak memory, GPU, best validation step

Config option init_adapter: <path to a LoRA adapter dir>, or results/<run>@best|@final: start GRPO from that
adapter (same lora: config, asserted) instead of a fresh LoRA, e.g. the SFT warm start of src/sft_warmstart.py
(configs/grpo_v3_rs.yaml) or another run's best snapshot (configs/grpo_v7_round.yaml).
Config option data.difficulties: [medium, hard]: train only on rows of these difficulty levels.
Config option data.passrate: {file: <rs_collect.py rs.jsonl>, always_correct_frac: 0.1}: keep only train questions
the sampling policy solved sometimes but not always (0 < n_correct < K), plus a fixed, seeded sample of the
always-solved ones (per template); always-failed ones are dropped (configs/grpo_v8_passrate.yaml).

Exit code 3 = stopped early to checkpoint (deadline or SIGTERM); the sbatch requeues.
"""
import inference  # noqa: F401  (sets CUBLAS_WORKSPACE_CONFIG before torch loads)

import argparse
import copy
import csv
import json
import os
import random
import re
import signal
import sys
import time
from pathlib import Path

import yaml

from analyze import TEMPLATES, template_of
from common import DATA, DIFFICULTIES, PARAM_CAP, REPO
from inference import generate_records, load_base, lora_param_count, summarize
from prompts import build_messages, versions
from rewards import make_reward
from split_detect import split_report
from svgplot import moving_average, write_svg

STOPPED_EARLY = 3


# ---------------------------------------------------------------- config
def set_dotted(cfg, key, value):
    d = cfg
    *path, last = key.split('.')
    for k in path:
        d = d.setdefault(k, {})
    d[last] = yaml.safe_load(value)


def load_config(path, overrides):
    cfg = yaml.safe_load(Path(path).read_text())
    for o in overrides:
        k, v = o.split('=', 1)
        set_dotted(cfg, k, v)
    cfg.setdefault('output_dir', f"results/{cfg['name']}")
    ev = cfg.setdefault('eval', {})
    if ev.get('repetition_penalty') is None:  # default: evaluate exactly as we sample in training
        ev['repetition_penalty'] = cfg['grpo'].get('repetition_penalty', 1.0)
    return cfg


# ---------------------------------------------------------------- init adapter
def resolve_init_adapter(spec):
    """'results/x/adapter' (a directory), or 'results/<run>@best' / '@final': that finished run's best-by-validation
    snapshot / final adapter (read from its stats.json when training starts)."""
    if '@' not in spec:
        return REPO / spec
    run, sel = spec.rsplit('@', 1)
    stats = json.loads((REPO / run / 'stats.json').read_text())
    assert sel in ('best', 'final'), f'init_adapter selector must be @best or @final, not @{sel}'
    path = REPO / run / (stats['best_adapter'] if sel == 'best' else 'adapter')
    print(f"init_adapter {spec} -> {path} (best_val_step {stats['best_val_step']}, best_val_all {stats['best_val_all']})")
    return path


# ---------------------------------------------------------------- data
def read_csv(path, limit=0):
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    return rows[:limit] if limit else rows


def build_train_rows(rows, cfg, seed):
    d = cfg.get('data', {})
    rng = random.Random(seed)
    keep = d.get('difficulties')   # e.g. [medium, hard]: train on these difficulty levels only (row selection)
    if keep:
        assert set(keep) <= set(DIFFICULTIES), f'unknown difficulties {keep}'
        rows = [r for r in rows if r['difficulty'] in keep]
    tpl, factor = d.get('oversample_template'), int(d.get('oversample_factor', 1))
    if tpl:
        assert tpl in [t for t, _ in TEMPLATES], f'unknown template {tpl}'
        rows = rows + [r for r in rows if template_of(r['expression']) == tpl] * (factor - 1)
    rows = list(rows)
    if d.get('curriculum'):
        # easy -> medium -> hard; shuffled within each difficulty; trainer shuffling turned off.
        rank = {k: i for i, k in enumerate(DIFFICULTIES)}
        rng.shuffle(rows)
        rows.sort(key=lambda r: rank[r['difficulty']])
    return rows


def select_by_passrate(rows, spec, seed):
    """Pass-rate filter (data.passrate). Pass rates come from src/rs_collect.py run on train.csv with the policy
    GRPO starts from: n_correct of n_sampled completions got the starter reward 1.0. Groups that are always right
    or always wrong have zero reward variance, so GRPO learns nothing from them; we keep the mixed ones plus
    always_correct_frac x always-correct questions (rounded half up) per template, drawn with random.Random(seed) from the
    id-sorted list (a fixed anchor set against forgetting). Returns (rows in their original order, report)."""
    path = REPO / spec['file']
    qs = {q['id']: q for q in map(json.loads, path.read_text().splitlines())}
    missing = [r['id'] for r in rows if r['id'] not in qs]
    assert not missing, f'{len(missing)} train questions have no pass rate in {path} (e.g. {missing[:3]})'
    frac = float(spec.get('always_correct_frac', 0.1))
    rng = random.Random(seed)
    keep, report = set(), {'file': spec['file'], 'always_correct_frac': frac, 'seed': seed,
                           'k': sorted({qs[r['id']]['n_sampled'] for r in rows}), 'by_template': {}}
    for t, _ in TEMPLATES:
        rt = sorted((r for r in rows if template_of(r['expression']) == t), key=lambda r: r['id'])
        if not rt:
            continue
        nc = {r['id']: (qs[r['id']]['n_correct'], qs[r['id']]['n_sampled']) for r in rt}
        mixed = [r['id'] for r in rt if 0 < nc[r['id']][0] < nc[r['id']][1]]
        always = [r['id'] for r in rt if nc[r['id']][0] == nc[r['id']][1]]
        anchors = rng.sample(always, int(frac * len(always) + 0.5))   # round half up (round() is half-to-even)
        keep |= set(mixed) | set(anchors)
        report['by_template'][t] = {
            'questions': len(rt), 'always_wrong': sum(nc[i][0] == 0 for i in nc), 'mixed': len(mixed),
            'always_correct': len(always), 'anchors_kept': len(anchors), 'kept': len(mixed) + len(anchors),
            'mean_pass_rate': sum(c / n for c, n in nc.values()) / len(nc)}
    bt = report['by_template'].values()
    report['total'] = {k: sum(v[k] for v in bt) for k in ('questions', 'always_wrong', 'mixed', 'always_correct',
                                                          'anchors_kept', 'kept')}
    return [r for r in rows if r['id'] in keep], report


# ---------------------------------------------------------------- logs / plot
def write_csv(path, dict_rows):
    if not dict_rows:
        return
    keys = []
    for r in dict_rows:
        keys += [k for k in r if k not in keys]
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(dict_rows)


def dump_logs(state, out):
    """Logs live in trainer.state.log_history, which checkpoints restore, so a
    resumed run rewrites these files without duplicated or orphaned steps."""
    train = [h for h in state.log_history if 'reward' in h]
    val = [h for h in state.log_history if 'val/all' in h]
    write_csv(out / 'train_log.csv', train)
    write_csv(out / 'val_log.csv', [{k.replace('val/', ''): v for k, v in h.items()} for h in val])
    xs = [h['step'] for h in train]
    panels = [
        {'title': 'Mean sampled reward per step (raw and 10-step mean)', 'series': [
            ('reward', xs, [h['reward'] for h in train]),
            ('reward (ma10)', xs, moving_average([h['reward'] for h in train]))]},
        {'title': 'Fraction of zero-variance groups (no learning signal)', 'ylim': (0, 1), 'series': [
            ('frac_reward_zero_std', xs, [h.get('frac_reward_zero_std') for h in train]),
            ('clipped_ratio', xs, [h.get('completions/clipped_ratio') for h in train])]},
        {'title': 'Greedy validation accuracy', 'ylim': (0, 1), 'series': [
            (k, [h['step'] for h in val], [h.get(f'val/{k}') for h in val]) for k in ('all',) + DIFFICULTIES]},
    ]
    write_svg(out / 'reward.svg', panels)


# ---------------------------------------------------------------- callbacks
def make_callbacks(cfg, tok, val_rows, out, device):
    from transformers import TrainerCallback

    ev = cfg['eval']
    every = int(ev.get('every_steps', 0) or 0)

    class ValEval(TrainerCallback):
        """Greedy validation eval (same code path as eval.py) every N optimizer steps."""
        trainer = None

        def run(self, state):
            model = self.trainer.accelerator.unwrap_model(self.trainer.model)
            was_training = model.training
            model.eval()
            t0 = time.monotonic()
            recs = generate_records(model, tok, val_rows, cfg['prompt_version'], ev.get('max_new_tokens', 128),
                                    ev.get('batch', 8), ev['repetition_penalty'], device, progress=False)
            if was_training:
                model.train()
            s = summarize(recs)
            entry = {'step': state.global_step, 'epoch': state.epoch,
                     **{f'val/{k}': v for k, v in s['acc'].items()},
                     'val/invalid_rate': s['invalid_rate'], 'val/format_fail_rate': s['format_fail_rate'],
                     'val/truncated_rate': s['truncated_rate'], 'val/mean_gen_tokens': s['mean_gen_tokens'],
                     'val/seconds': time.monotonic() - t0}
            sp = split_report(recs)   # NN*NN-NN tens/ones split usage (regex on the text; diagnostics only)
            entry.update({'val/split_rate': sp['split_rate'], 'val/split_n': sp['n'],
                          'val/acc_with_split': sp['acc_with_split'], 'val/acc_without_split': sp['acc_without_split']})
            state.log_history.append(entry)  # saved with the next checkpoint
            with open(out / f'val_step_{state.global_step:05d}.jsonl', 'w') as f:
                for r in recs:
                    f.write(json.dumps(r) + '\n')
            model.save_pretrained(str(out / 'adapters' / f'step_{state.global_step:05d}'))
            print(f"[val] step {state.global_step}: all={s['acc']['all']:.1%} "
                  + ' '.join(f"{k}={s['acc'][k]:.0%}" for k in DIFFICULTIES)
                  + f" | invalid={s['invalid_rate']:.1%} trunc={s['truncated_rate']:.1%} tok={s['mean_gen_tokens']:.1f}"
                  + (f" | NN*NN-NN split={sp['split_rate']:.0%}" if sp['split_rate'] is not None else ''),
                  flush=True)
            dump_logs(state, out)

        def on_train_begin(self, args, state, control, **kw):
            if ev.get('at_start', True) and state.global_step == 0:
                self.run(state)

        def on_step_end(self, args, state, control, **kw):
            if every and state.global_step % every == 0:
                self.run(state)

    class Logs(TrainerCallback):
        def on_log(self, args, state, control, **kw):
            dump_logs(state, out)

        def on_save(self, args, state, control, **kw):
            dump_logs(state, out)

    class GracefulStop(TrainerCallback):
        """Checkpoint and stop before the SLURM time limit (JOB_TIME_LEFT, set by the sbatch)
        or on SIGTERM/SIGUSR1 (preemption). The sbatch requeues on exit code 3."""
        stopped = False

        def __init__(self):
            self.flag = False
            self.deadline = None
            left = os.environ.get('JOB_TIME_LEFT')  # squeue %L, e.g. "1-02:03:04", "3:59:00", "45:00"
            if left and re.fullmatch(r'(\d+-)?(\d+:)?\d+:\d+', left):
                days, _, hms = left.rpartition('-')
                parts = [int(x) for x in hms.split(':')]
                secs = sum(v * m for v, m in zip(reversed(parts), (1, 60, 3600))) + (int(days) * 86400 if days else 0)
                margin = 60 * float(cfg.get('checkpoint', {}).get('stop_margin_minutes', 10))
                self.deadline = time.time() + secs - margin
                print(f'[stop] will checkpoint and stop {margin / 60:.0f} min before the job time limit')
            for sig in (signal.SIGTERM, signal.SIGUSR1):
                signal.signal(sig, self._handler)

        def _handler(self, signum, frame):
            self.flag = True
            # The SLURM log pipe (tee) may die with the job; keep writing to a file instead.
            sys.stdout = sys.stderr = open(out / 'preempt.log', 'a', buffering=1)
            print(f'[stop] received signal {signum}; checkpointing at the end of this step')

        def on_step_end(self, args, state, control, **kw):
            if state.global_step >= state.max_steps:
                return  # last step: let training finish normally (no requeue needed)
            if self.flag or (self.deadline and time.time() > self.deadline):
                print(f'[stop] stopping at step {state.global_step} to checkpoint (resumable)', flush=True)
                control.should_save = True
                control.should_training_stop = True
                GracefulStop.stopped = True

    return ValEval(), Logs(), GracefulStop()


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--set', action='append', default=[], metavar='KEY=VALUE', help='override, e.g. grpo.beta=0.02')
    ap.add_argument('--device', default='cuda', choices=['cuda', 'cpu'], help='cpu: dry runs only')
    ap.add_argument('--limit-train', type=int, default=0, help='dry runs only')
    ap.add_argument('--limit-val', type=int, default=0, help='dry runs only')
    ap.add_argument('--fresh', action='store_true', help='ignore existing checkpoints and start over')
    a = ap.parse_args()

    cfg = load_config(a.config, a.set)
    if a.limit_train or a.limit_val or a.device == 'cpu':
        cfg['dry_run'] = {'device': a.device, 'limit_train': a.limit_train, 'limit_val': a.limit_val}
    out = (REPO / cfg['output_dir']).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if cfg.get('status'):   # e.g. PENDING APPROVAL: in the log, the folder and stats.json
        print(f"##### {cfg['status']}")
        (out / 'PENDING_APPROVAL.txt' if 'PENDING' in cfg['status'] else out / 'STATUS.txt').write_text(cfg['status'] + '\n')
    seed = int(cfg.get('seed', 42))
    pv = cfg['prompt_version']
    assert pv in versions(), f'unknown prompt_version {pv}'

    # Resume safety: same config or start fresh.
    cfg_path = out / 'run_config.json'
    from transformers.trainer_utils import get_last_checkpoint
    last_ckpt = None if a.fresh else get_last_checkpoint(str(out))
    if last_ckpt and cfg_path.exists():
        old = json.loads(cfg_path.read_text())
        if old != json.loads(json.dumps(cfg)):
            sys.exit(f'{out} has checkpoints from a different config. Use a new name/output_dir, or --fresh.')
    cfg_path.write_text(json.dumps(cfg, indent=2))
    print(json.dumps(cfg, indent=2))

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer
    set_seed(seed)

    # ---- data: train.csv only
    train_path = DATA / 'train.csv'
    assert train_path.name == 'train.csv'
    raw_rows, passrate = read_csv(train_path, a.limit_train), None
    if cfg.get('data', {}).get('passrate'):   # keep questions with 0 < pass rate < 1 (+ a fixed anchor sample)
        raw_rows, passrate = select_by_passrate(raw_rows, cfg['data']['passrate'], seed)
        (out / 'passrate_selection.json').write_text(json.dumps(passrate, indent=2))
        print('Pass-rate selection:', json.dumps(passrate, indent=2))
    train_rows = build_train_rows(raw_rows, cfg, seed)
    val_rows = read_csv(DATA / 'validation.csv', a.limit_val)
    ds = Dataset.from_list([{'prompt': build_messages(pv, r['expression']), 'answer': int(r['answer'])}
                            for r in train_rows])
    counts = {t: sum(template_of(r['expression']) == t for r in train_rows) for t, _ in TEMPLATES}
    print(f'Train rows: {len(train_rows)} {counts} | curriculum={cfg.get("data", {}).get("curriculum", False)}')

    # ---- model + LoRA
    model, tok, dtype = load_base(a.device)
    bf16 = dtype == torch.bfloat16
    lc = cfg['lora']
    init = cfg.get('init_adapter')
    if init:  # warm start (SFT adapter, or another run's adapter): continue training it with GRPO
        from peft import PeftModel
        init = resolve_init_adapter(init)
        ac = json.loads((init / 'adapter_config.json').read_text())
        got = {'r': ac['r'], 'alpha': ac['lora_alpha'], 'target_modules': sorted(ac['target_modules'])}
        want = {'r': lc['r'], 'alpha': lc['alpha'], 'target_modules': sorted(lc['target_modules'])}
        assert got == want, f'init_adapter LoRA {got} != config lora {want}'
        model = PeftModel.from_pretrained(model, str(init), is_trainable=True)
        print(f'GRPO starts from init_adapter {init}')
    else:
        model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=lc['r'], lora_alpha=lc['alpha'],
                                                 target_modules=lc['target_modules'], lora_dropout=lc.get('dropout', 0.0),
                                                 bias='none'))
    for p in model.parameters():  # FP32 trainable adapters (as in the starter)
        if p.requires_grad:
            p.data = p.data.float()
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable parameters: {n:,}')
    assert 0 < n <= PARAM_CAP, f'{n:,} trainable params > cap {PARAM_CAP:,}'
    assert n == lora_param_count(model)

    # Prompt length: never truncate a prompt.
    lens = [len(tok.apply_chat_template(build_messages(pv, r['expression']), tokenize=True, add_generation_prompt=True))
            for r in train_rows]
    max_prompt = max(lens)
    print(f'Prompt tokens ({pv}): max {max_prompt}, mean {sum(lens) / len(lens):.1f} -> max_prompt_length={max_prompt}')

    # ---- GRPO config (only fields that exist in TRL 0.18.1)
    g = copy.deepcopy(cfg['grpo'])
    extra = g.pop('extra', {}) or {}
    ck = cfg.get('checkpoint', {})
    cfg_kwargs = dict(
        output_dir=str(out), seed=seed, max_prompt_length=max_prompt,
        num_generations=g.pop('num_generations'), max_completion_length=g.pop('max_completion_length'),
        per_device_train_batch_size=g.pop('per_device_train_batch_size'),
        gradient_accumulation_steps=g.pop('gradient_accumulation_steps'),
        shuffle_dataset=not cfg.get('data', {}).get('curriculum', False),
        num_iterations=g.pop('num_iterations', 1),
        bf16=bf16 and a.device == 'cuda', fp16=(not bf16) and a.device == 'cuda', use_cpu=a.device == 'cpu',
        gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
        use_vllm=False, logging_steps=1, report_to='none', remove_unused_columns=False,
        save_strategy='steps', save_steps=int(ck.get('save_steps', 50)), save_total_limit=int(ck.get('save_total_limit', 2)),
        log_completions=False,
    )
    cfg_kwargs.update(g)          # temperature, top_p, top_k, repetition_penalty, learning_rate, beta, ...
    cfg_kwargs.update(extra)      # any other GRPOConfig field
    import dataclasses
    valid = {f.name for f in dataclasses.fields(GRPOConfig)}
    unknown = sorted(set(cfg_kwargs) - valid)
    assert not unknown, f'not GRPOConfig fields in trl 0.18.1: {unknown}'
    gcfg = GRPOConfig(**cfg_kwargs)
    per_step = gcfg.generation_batch_size
    print(f'Completions per optimizer step: {per_step} = {per_step // gcfg.num_generations} prompts x {gcfg.num_generations}')

    val_cb, log_cb, stop_cb = make_callbacks(cfg, tok, val_rows, out, a.device)
    # arithmetic_reward from starter/reward.py, unchanged, unless reward.partial_credit (src/rewards.py).
    reward_fn = make_reward(cfg)
    print(f'Reward: {reward_fn.__name__} {cfg.get("reward") or {}}')
    trainer = GRPOTrainer(model=model, args=gcfg, processing_class=tok, reward_funcs=reward_fn,
                          train_dataset=ds, callbacks=[val_cb, log_cb, stop_cb])
    val_cb.trainer = trainer

    if a.device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    if last_ckpt:
        print(f'Resuming from {last_ckpt}')
    finished = False
    if last_ckpt:
        st = json.loads((Path(last_ckpt) / 'trainer_state.json').read_text())
        finished = st['global_step'] >= st['max_steps']
    if finished:
        # Requeued after the final checkpoint but before the final adapter was written: load it, don't
        # train (HF would run one extra step past max_steps when resuming a finished run).
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        from transformers import TrainerState
        print(f'{last_ckpt} is already at max_steps; finalizing without training')
        set_peft_model_state_dict(model, load_file(str(Path(last_ckpt) / 'adapter_model.safetensors')))
        trainer.state = TrainerState.load_from_json(str(Path(last_ckpt) / 'trainer_state.json'))
    else:
        trainer.train(resume_from_checkpoint=last_ckpt)
    seconds = time.monotonic() - start
    dump_logs(trainer.state, out)

    if stop_cb.stopped:
        print('Stopped early with a checkpoint; exit 3 so the job requeues and resumes.')
        sys.exit(STOPPED_EARLY)

    # Final greedy eval (unless the last step was just evaluated) and final adapter.
    if not any(h.get('step') == trainer.state.global_step and 'val/all' in h for h in trainer.state.log_history):
        val_cb.run(trainer.state)
    trainer.save_model(str(out / 'adapter'))
    tok.save_pretrained(str(out / 'adapter'))
    vals = [h for h in trainer.state.log_history if 'val/all' in h]
    best = max(vals, key=lambda h: (h['val/all'], h['step'])) if vals else {}  # ties -> later step
    stats = {'status': cfg.get('status'), 'trainable_parameters': n, 'seconds_this_session': seconds, 'resumed_from': last_ckpt,
             'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30 if a.device == 'cuda' else None,
             'gpu': torch.cuda.get_device_name() if a.device == 'cuda' else 'cpu',
             'steps': trainer.state.global_step, 'seed': seed, 'prompt_version': pv,
             'init_adapter': cfg.get('init_adapter'), 'reward': reward_fn.__name__,
             'train_rows': len(train_rows), 'passrate_selection': passrate,
             'completions_per_step': per_step, 'max_prompt_length': max_prompt,
             'inference_repetition_penalty': cfg['eval']['repetition_penalty'],
             'final_val': vals[-1] if vals else None,
             'best_val_step': best.get('step'), 'best_val_all': best.get('val/all'),
             'best_adapter': f"adapters/step_{best['step']:05d}" if best else None}  # relative to the run dir
    (out / 'stats.json').write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
