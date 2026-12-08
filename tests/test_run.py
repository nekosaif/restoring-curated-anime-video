import os, subprocess, sys, tempfile
import pytest

@pytest.mark.parametrize('model', ['identity', 'fbcnn', 'realesr_animevideov3'])
def test_run_produces_compliant_outputs(model):
    with tempfile.TemporaryDirectory() as out:
        r = subprocess.run([sys.executable, 'bakeoff/run.py', '--model', model,
                            '--input', 'submission/val', '--output', out], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        assert os.path.isfile(f'{out}/sample.mp4')
        r2 = subprocess.run([sys.executable, 'evaluate.py', '--input', 'submission/val', '--output', out,
                             '--metrics', 'niqe'], capture_output=True, text=True)
        assert ' 1/1 ' in r2.stdout, r2.stdout   # format column: all clips pass the rule checks

def test_skip_done_skips():
    with tempfile.TemporaryDirectory() as out:
        a = [sys.executable, 'bakeoff/run.py', '--model', 'identity', '--input', 'submission/val', '--output', out, '--skip-done']
        subprocess.run(a, check=True, capture_output=True)
        r = subprocess.run(a, capture_output=True, text=True)
        assert 'skip' in r.stdout.lower() and 'done 1/1' in r.stdout
