import os, shutil, subprocess, sys, tempfile, zipfile

import pytest


@pytest.mark.parametrize('model', ['ft', 'hft', 'hft_p05', 'hft_p05_300', 'hft_p05_300_t1', 'base'])
def test_zip_runs_from_clean_dir_with_uppercase_name(model):
    subprocess.run(['bash', 'submissions/build.sh', model], check=True)
    path = f'submissions/ainime_test_{model}.zip'
    names = zipfile.ZipFile(path).namelist()
    assert not any(n.startswith(('val/', 'val_output/', '__pycache__/')) for n in names)
    assert [n for n in names if n.endswith('.pth')] == [
        {'ft': 'model_zoo/realesr-animevideov3_ft.pth', 'hft': 'model_zoo/realesr-animevideov3_hft.pth', 'hft_p05': 'model_zoo/realesr-animevideov3_hft_p05.pth', 'hft_p05_300': 'model_zoo/realesr-animevideov3_hft_p05_300.pth', 'hft_p05_300_t1': 'model_zoo/realesr-animevideov3_hft_p05_300_t1.pth'}.get(model, 'model_zoo/realesr-animevideov3.pth')]
    with tempfile.TemporaryDirectory() as t:
        zipfile.ZipFile(path).extractall(t)
        os.makedirs(f'{t}/val')
        shutil.copy('submission/val/sample.mp4', f'{t}/val/CLIP.MP4')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='')  # CPU
        r = subprocess.run([sys.executable, 'inference.py'], cwd=t, capture_output=True, text=True, env=env)
        assert r.returncode == 0, r.stderr
        assert os.path.isfile(f'{t}/val_output/CLIP.MP4')
