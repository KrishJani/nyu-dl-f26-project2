"""Kaggle kernel entry point (pushed by scripts/kaggle/launch.sh, which fills in SETTINGS).

Steps: find our private code dataset -> check its commit is the one launched -> copy code to
/kaggle/working/repo -> copy + checksum the attached competition data -> pinned venv in /tmp ->
scripts/run_local.sh <experiment> (the same job scripts as on Burst) -> RUN_INFO.json.
The kernel always exits 0 so its output (logs, partial results) can be downloaded; the experiment's
own exit code is in /kaggle/working/RUN_INFO.json and is checked by scripts/kaggle/fetch.sh.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

SETTINGS = {}  # replaced by launch.sh: experiment, config, extra_args, commit, session_hours[, from_run, out, data]

T0 = time.time()
ROOT = os.environ.get('KAGGLE_ROOT', '/kaggle')   # override only for local tests
WORK = f'{ROOT}/working'
REPO = f'{WORK}/repo'
TMP = '/tmp/p2'
VENV = f'{TMP}/venv'
info = {'settings': SETTINGS, 'rc': None, 'stage': 'start'}


def save_info():
    with open(f'{WORK}/RUN_INFO.json', 'w') as f:
        json.dump(info, f, indent=2)


def sh(cmd, **kw):
    print('$', cmd if isinstance(cmd, str) else ' '.join(cmd), flush=True)
    return subprocess.run(cmd, shell=isinstance(cmd, str), check=True, **kw)


def stage(name):
    info['stage'] = name
    save_info()
    print(f'\n########## {name}  (+{(time.time() - T0) / 60:.1f} min)', flush=True)


def find_code():
    """The dataset holds code.tar.gz + COMMIT; Kaggle may also have extracted it."""
    # Only the dl-p2-code dataset: an attached kernel output (eval_run) also contains repo/scripts/.
    hits = [h for h in glob.glob(f'{ROOT}/input/**/scripts/run_local.sh', recursive=True) if 'dl-p2-code' in h]
    if hits:
        return 'dir', os.path.dirname(os.path.dirname(hits[0]))
    tars = [t for t in glob.glob(f'{ROOT}/input/**/code.tar.gz', recursive=True) if 'dl-p2-code' in t]
    if tars:
        return 'tar', tars[0]
    raise SystemExit(f'code dataset not found under {ROOT}/input (is dl-p2-code attached?)')


def stage_from_run(name):
    """eval_run: copy a finished run (run_config.json, stats.json, adapters) from an attached kernel output
    into repo/results/<name>. Checkpoints (optimizer state) and old eval outputs are not needed."""
    hits = [h for h in glob.glob(f'{ROOT}/input/**/results/{name}/stats.json', recursive=True) if 'dl-p2-code' not in h]
    hits = [h for h in hits if os.path.exists(os.path.join(os.path.dirname(h), 'run_config.json'))]
    if len(hits) != 1:
        raise SystemExit(f'expected one finished run results/{name} under {ROOT}/input, found {hits}')
    src, dst = os.path.dirname(hits[0]), f'{REPO}/results/{name}'
    keep = {'run_config.json', 'stats.json', 'adapter', 'adapters'}
    os.makedirs(dst, exist_ok=True)
    for f in sorted(os.listdir(src)):
        if f in keep:
            (shutil.copytree if os.path.isdir(f'{src}/{f}') else shutil.copy)(f'{src}/{f}', f'{dst}/{f}')
    print('run', name, 'from', src, '->', dst, sorted(os.listdir(dst)))
    return f'results/{name}'


def main():
    stage('code')
    kind, path = find_code()
    shutil.rmtree(REPO, ignore_errors=True)
    if kind == 'dir':
        shutil.copytree(path, REPO)
    else:
        os.makedirs(REPO)
        with tarfile.open(path) as t:
            try:
                t.extractall(REPO, filter='data')
            except TypeError:  # Python < 3.11.4 has no extraction filters
                t.extractall(REPO)
    commit = open(f'{REPO}/COMMIT').read().strip()
    info['code_commit'] = commit
    print('code from', path, 'commit', commit)
    if commit != SETTINGS['commit']:
        raise SystemExit(f"stale code dataset: has {commit}, launched {SETTINGS['commit']}. Rerun launch.sh.")

    stage('data')
    comp = [p for p in glob.glob(f'{ROOT}/input/**/validation.csv', recursive=True)
            if 'dl-p2-code' not in p and '/repo/' not in p]
    assert comp, 'competition data not attached'
    src = os.path.dirname(comp[0])
    os.makedirs(f'{REPO}/data', exist_ok=True)   # data/ is not in the code archive
    for f in ('train', 'validation', 'test', 'sample_submission'):
        shutil.copy(f'{src}/{f}.csv', f'{REPO}/data/{f}.csv')
    sh('sha256sum -c ../scripts/data.sha256', cwd=f'{REPO}/data')

    stage('gpu+env')
    sh(['nvidia-smi', '--query-gpu=index,name,compute_cap,memory.total', '--format=csv,noheader'])
    sh(f'{sys.executable} -m pip install -q uv')
    sh(f'{sys.executable} -m uv venv -q --python 3.11 {VENV}')
    sh(f'{sys.executable} -m uv pip install -q --python {VENV}/bin/python -r {REPO}/requirements.txt '
       '--extra-index-url https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match')
    os.makedirs(f'{REPO}/results', exist_ok=True)
    sh(f'{sys.executable} -m uv pip freeze --python {VENV}/bin/python > {REPO}/results/pip_freeze.txt')
    sh([f'{VENV}/bin/python', '-c', 'import torch, transformers, trl, peft; '
        'cc = "sm_%d%d" % torch.cuda.get_device_capability(0); '
        'print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), cc, '
        'transformers.__version__, trl.__version__, peft.__version__); '
        'assert cc in torch.cuda.get_arch_list(), f"no kernels for {cc}"'])

    extra_env = {'PROMPTS': SETTINGS['prompts']} if SETTINGS.get('prompts') else {}
    if SETTINGS.get('from_run'):   # eval_run, rs_grpo: a finished run from an attached kernel output
        stage('from_run')
        run_dir = stage_from_run(SETTINGS['from_run'])
        if SETTINGS['experiment'] == 'eval_run':
            extra_env |= dict(FROM_RUN=run_dir, OUT=SETTINGS['out'], EVAL_EXTRA=SETTINGS.get('extra_args', ''))
            if SETTINGS.get('data'):   # e.g. data/test.csv (job 30 default: data/validation.csv)
                extra_env['DATA'] = SETTINGS['data']

    stage('run ' + SETTINGS['experiment'])
    left = int(SETTINGS.get('session_hours', 11.5) * 3600 - (time.time() - T0))
    env = dict(os.environ, PATH=f'{VENV}/bin:' + os.environ['PATH'], ENV_MODE='local', CUDA_VISIBLE_DEVICES='0',
               HF_HOME=f'{TMP}/hf', SCRATCH_ROOT=f'{TMP}/scratch', PYTHONUNBUFFERED='1',
               CONFIG=SETTINGS.get('config', ''), EXTRA_ARGS=SETTINGS.get('extra_args', ''),
               JOB_TIME_LEFT=f'{left // 3600}:{left % 3600 // 60:02d}:00', **extra_env)
    rc = subprocess.run(['bash', 'scripts/run_local.sh', SETTINGS['experiment']], cwd=REPO, env=env).returncode
    info['rc'] = rc


if __name__ == '__main__':
    try:
        main()
    except BaseException as e:  # keep the kernel "successful" so outputs are downloadable
        info['error'] = f'{type(e).__name__}: {e}'
        info['rc'] = info['rc'] if info['rc'] is not None else 1
        print('ERROR', info['error'], flush=True)
    info['stage'] = 'done'
    info['minutes'] = round((time.time() - T0) / 60, 1)
    save_info()
    shutil.rmtree(f'{REPO}/data', ignore_errors=True)   # don't put competition data in the kernel output
    print(f"\nRUN_INFO: rc={info['rc']} minutes={info['minutes']}", flush=True)
