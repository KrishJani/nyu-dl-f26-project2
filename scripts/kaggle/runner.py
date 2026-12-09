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

SETTINGS = {}  # replaced by launch.sh: experiment, config, extra_args, commit, session_hours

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
    hits = glob.glob(f'{ROOT}/input/**/scripts/run_local.sh', recursive=True)
    if hits:
        return 'dir', os.path.dirname(os.path.dirname(hits[0]))
    tars = glob.glob(f'{ROOT}/input/**/code.tar.gz', recursive=True)
    if tars:
        return 'tar', tars[0]
    raise SystemExit(f'code dataset not found under {ROOT}/input (is dl-p2-code attached?)')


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
    comp = [p for p in glob.glob(f'{ROOT}/input/**/validation.csv', recursive=True) if '/dl-p2-code' not in p]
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

    stage('run ' + SETTINGS['experiment'])
    left = int(SETTINGS.get('session_hours', 11.5) * 3600 - (time.time() - T0))
    env = dict(os.environ, PATH=f'{VENV}/bin:' + os.environ['PATH'], ENV_MODE='local', CUDA_VISIBLE_DEVICES='0',
               HF_HOME=f'{TMP}/hf', SCRATCH_ROOT=f'{TMP}/scratch', PYTHONUNBUFFERED='1',
               CONFIG=SETTINGS.get('config', ''), EXTRA_ARGS=SETTINGS.get('extra_args', ''),
               JOB_TIME_LEFT=f'{left // 3600}:{left % 3600 // 60:02d}:00')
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
