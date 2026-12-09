"""Shared greedy inference used by eval.py, prompt_screen.py and the in-training
validation callback of train_grpo.py, so all three generate the same way.

Mirrors starter/baseline.py predict: same model load and dtype rule, chat
template, left padding, model.generate(do_sample=False) call, decoding and
parser (starter/reward.py:parse_answer). The only extra knob is
repetition_penalty: None inherits Qwen's generation_config (1.1, i.e. the starter's behaviour);
a number overrides it. Decoding stays greedy either way.
"""
import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

from analyze import TEMPLATES, failure_of, template_of
from common import DIFFICULTIES, INVALID, MODEL, parse_answer
from prompts import build_messages


def set_determinism(seed=0):
    import torch
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def pick_dtype(device):
    import torch
    if device == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('No CUDA GPU visible. Use --device cpu only for smoke tests.')
        # Starter rule: BF16 on Ampere+, FP16 on V100/T4.
        return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    return torch.float32


def load_base(device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dtype = pick_dtype(device)
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side='left')
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype, attn_implementation='sdpa').to(device)
    return model, tok, dtype


def lora_param_count(model):
    return sum(p.numel() for n, p in model.named_parameters() if 'lora_' in n)


def effective_repetition_penalty(model, repetition_penalty):
    return model.generation_config.repetition_penalty if repetition_penalty is None else repetition_penalty


def generate_records(model, tok, rows, prompt_version, max_new_tokens=128, batch=8,
                     repetition_penalty=None, device='cuda', progress=True):
    """Greedy-decode every row. Returns one dict per row (see keys below)."""
    import torch
    assert max_new_tokens <= 128, 'max_new_tokens must be <= 128 (competition rule)'
    stop_ids = set(model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id, (list, tuple))
                   else [model.generation_config.eos_token_id]) | {tok.eos_token_id}
    gen_kwargs = dict(max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id, use_cache=True)
    if repetition_penalty is not None:  # passing None would *disable* the inherited penalty, so only pass numbers
        gen_kwargs['repetition_penalty'] = float(repetition_penalty)
    records = []
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        # Prompt sees the expression only.
        prompts = [tok.apply_chat_template(build_messages(prompt_version, r['expression']), tokenize=False,
                                           add_generation_prompt=True) for r in chunk]
        inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors='pt').to(device)
        with torch.inference_mode():
            ids = model.generate(**inputs, **gen_kwargs)
        new = ids[:, inputs['input_ids'].shape[1]:]
        texts = tok.batch_decode(new, skip_special_tokens=True)
        prompt_lens = inputs['attention_mask'].sum(1).tolist()
        for r, t, g, pl in zip(chunk, texts, new.tolist(), prompt_lens):
            stop = next((j for j, x in enumerate(g) if x in stop_ids), None)
            rec = {'id': r['id'], 'expression': r['expression'], 'difficulty': r.get('difficulty'),
                   'template': template_of(r['expression']),
                   'prediction': parse_answer(t), 'completion': t,
                   'n_gen_tokens': stop if stop is not None else len(g),  # content tokens, excl. EOS
                   'hit_max': stop is None, 'prompt_tokens': pl}
            if 'answer' in r and r['answer'] != '':
                rec['gold'] = int(r['answer'])
                rec['correct'] = rec['prediction'] == rec['gold']
                rec['failure'] = failure_of(t, rec['gold'], rec['hit_max'])[0]
            records.append(rec)
        if progress:
            print(f'  {min(i + batch, len(rows))}/{len(rows)}', flush=True)
    return records


def summarize(records):
    """Accuracy overall / per difficulty / per template, plus format-failure, truncation, mean tokens.
    format_fail = parse_answer returned INVALID and generation was NOT truncated;
    truncated   = hit max_new_tokens without EOS (counted separately)."""
    n = max(len(records), 1)
    out = {'n': len(records),
           'invalid_rate': sum(r['prediction'] == INVALID for r in records) / n,
           'format_fail_rate': sum(r['prediction'] == INVALID and not r['hit_max'] for r in records) / n,
           'truncated_rate': sum(r['hit_max'] for r in records) / n,
           'mean_gen_tokens': sum(r['n_gen_tokens'] for r in records) / n}
    if records and 'correct' in records[0]:
        acc = lambda sub: sum(r['correct'] for r in sub) / len(sub) if sub else None
        ok = [r['n_gen_tokens'] for r in records if r['correct']]
        out['mean_gen_tokens_correct'] = sum(ok) / len(ok) if ok else None   # does correct working fit in 128?
        out['max_gen_tokens_correct'] = max(ok) if ok else None
        out['acc'] = {'all': acc(records)}
        for d in DIFFICULTIES:
            out['acc'][d] = acc([r for r in records if r['difficulty'] == d])
        for t, _ in TEMPLATES:
            out['acc'][t] = acc([r for r in records if r['template'] == t])
        out['n_per'] = {k: sum(1 for r in records if k in (r['difficulty'], r['template']))
                        for k in list(DIFFICULTIES) + [t for t, _ in TEMPLATES]}
    return out
