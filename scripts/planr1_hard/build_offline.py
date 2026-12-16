"""Build a self-contained Plan-R1 add-on for the existing DP / nuPlan environment."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / 'dist' / 'PlanR1_Hard_NR'
CK = 'pre-training.ckpt'
CK_SHA = 'f946db64de9bd1a71d5b0f5d304b5d5bf5f9551aab8f0b35d9eae7d8d651dd1e'
GOOGLE_ID = '10ceLBFefi5C-2h11Fh0_imZ4Yw6zzpyR'
PYG = 'torch_geometric-2.3.1.tar.gz'
PYG_URL = 'https://files.pythonhosted.org/packages/06/a5/9f5af849c4185da5ea55f70ef17e23f93355cd4e989d82cfc8ba2d8747af/' + PYG
FILES = """
score_function/__init__.py
score_function/model/__init__.py
score_function/model/module/__init__.py
score_function/model/module/attention.py
score_function/model/module/future_condition.py
score_function/model/module/temporal.py
score_function/model/refinement.py
score_function/model/score_branch.py
score_function/utils/__init__.py
score_function/utils/config.py
score_function/utils/normalizer.py
score_function/utils/planner_utils.py
score_function/utils/progress_projection.py
score_function/utils/speed_gate.py
score_function/utils/temporal_weights.py
score_function/utils/train_utils.py
urban_driver_score/__init__.py
urban_driver_score/runtime.py
urban_driver_score/geometry.py
""".split()


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fetch(url, dest, size, expected):
    dest.parent.mkdir(exist_ok=True, parents=True)
    for attempt in range(3):
        try:
            local = ROOT / 'downloads' / dest.name
            if local.is_file():
                shutil.copyfile(local, dest)
            else:
                subprocess.run(['curl', '-fsSL', '--retry', '2', '--max-time', '150',
                                '--proto', '=https', '-o', str(dest), url], check=True)
            if dest.stat().st_size != size or digest(dest) != expected:
                raise ValueError(f'Failed integrity check for {dest.name} ({dest.stat().st_size} bytes)')
            print(dest.name, size, expected, flush=True)
            return
        except (ValueError, subprocess.CalledProcessError):
            if attempt == 2:
                raise


def main():
    OUT.mkdir(exist_ok=False, parents=True)
    files = FILES + [str(p.relative_to(ROOT)) for p in HERE.rglob('*')
                     if p.is_file() and p.suffix in {'.py', '.yaml', '.md', '.sh', '.pt'}
                     and p != Path(__file__).resolve()] + ['scripts/planr1_hard/r1_native/LICENSE']
    for name in files:
        dst = OUT / name
        dst.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / name, dst)
    (OUT / 'README.md').write_text(
        '# Plan-R1 hard NR 离线包\n\n预训练权重和 PyG 源码包均已包含，无需单独下载。'
        '请在原有 DP、nuPlan 数据与 Score 权重服务器中执行。\n\n'
        '~~~bash\ncd /home/data/wyk/PlanR1_Hard_NR\nsha256sum -c SHA256SUMS\n'
        'bash scripts/planr1_hard/run.sh --offline\n~~~\n\n'
        '参数及输出见 scripts/planr1_hard/README.md。\n', encoding='utf-8')
    (OUT / 'GIT_COMMIT').write_text('5d9ebb35d16d1e7d09e7b5f9d186672ea53fa6dc\n')
    metadata = json.load(urllib.request.urlopen('https://pypi.org/pypi/torch-geometric/2.3.1/json', timeout=25))
    src, = [x for x in metadata['urls'] if x['filename'] == PYG and x['packagetype'] == 'sdist']
    assert src['url'] == PYG_URL
    pyg = OUT / 'third_party' / PYG
    fetch(PYG_URL, pyg, src['size'], src['digests']['sha256'])
    with tarfile.open(pyg, 'r:gz') as t:
        assert any(n.endswith('/torch_geometric/__init__.py') for n in t.getnames())
    ck = OUT / 'checkpoints' / CK
    for url in ('https://drive.usercontent.google.com/download?export=download&confirm=t&id=' + GOOGLE_ID,
                'https://drive.google.com/uc?export=download&confirm=t&id=' + GOOGLE_ID):
        try:
            fetch(url, ck, 81310520, CK_SHA)
            break
        except (ValueError, subprocess.CalledProcessError):
            continue
    assert ck.stat().st_size == 81310520 and digest(ck) == CK_SHA
    with zipfile.ZipFile(ck) as z:
        assert z.testzip() is None and any(k.endswith('/data.pkl') for k in z.namelist())
    cwd = OUT / 'scripts' / 'planr1_hard'
    subprocess.run([sys.executable, '-B', 'r1_assets.py', '--offline'], cwd=cwd, check=True)
    subprocess.run([sys.executable, '-B', '-m', 'unittest', 'test_assets', 'test_protocol', 'test_metrics', 'test_queue'],
                   cwd=cwd, check=True)
    checks = ''.join(f'{digest(p)}  {p.relative_to(OUT)}\n' for p in sorted(OUT.rglob('*')) if p.is_file())
    (OUT / 'SHA256SUMS').write_text(checks)
    subprocess.run(['sha256sum', '-c', 'SHA256SUMS'], cwd=OUT, check=True)


if __name__ == '__main__':
    main()