import os, shutil, subprocess, sys

def test_skip_input_row(tmp_path):
    out = 'submission/val_output'
    if not os.path.isdir(out):
        out = str(tmp_path / 'out')
        os.mkdir(out)
        shutil.copy('submission/val/sample.mp4', f'{out}/sample.mp4')
    r = subprocess.run([sys.executable, 'evaluate.py', '--input', 'submission/val', '--output', out,
                        '--metrics', 'niqe', '--stride', '8', '--skip-input-row'],
                       capture_output=True, text=True, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert not [l for l in lines if l.startswith('input')], r.stdout
    assert len([l for l in lines if l.startswith(out)]) == 1, r.stdout


def _write(path, frames):
    sys.path.insert(0, 'submission')
    from inference import open_writer
    h, w = frames[0].shape[:2]
    p = open_writer(str(path), w, h, 24)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    assert p.wait() == 0


def test_flicker_columns(tmp_path):
    """Constant offset: no flicker, resid = offset. Alternating +-k: flicker 2k, flicker_norm 2. --metrics none: CPU only."""
    import csv
    import numpy as np
    k, n = 3, 8
    rng = np.random.default_rng(0)
    src = [rng.integers(20, 236, (32, 48, 3), dtype=np.uint8) for _ in range(n)]  # moving content, no clipping at +-k
    for d in ('in', 'offset', 'alt'):
        os.mkdir(tmp_path / d)
    _write(tmp_path / 'in' / 'c.mp4', src)
    _write(tmp_path / 'offset' / 'c.mp4', [f + k for f in src])
    _write(tmp_path / 'alt' / 'c.mp4', [f + k if t % 2 else f - k for t, f in enumerate(src)])
    csv_path = tmp_path / 'pc.csv'
    r = subprocess.run([sys.executable, 'evaluate.py', '--input', tmp_path / 'in', '--output', tmp_path / 'offset',
                        tmp_path / 'alt', '--metrics', 'none', '--per-clip', csv_path],
                       capture_output=True, text=True, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
    assert r.returncode == 0, r.stderr
    rows = {os.path.basename(x['dir']): x for x in csv.DictReader(open(csv_path))}
    assert rows['input']['flicker'] == ''
    off, alt = ({c: float(rows[d][c]) for c in ('flicker', 'flicker_norm', 'resid')} for d in ('offset', 'alt'))
    assert off == {'flicker': 0.0, 'flicker_norm': 0.0, 'resid': k}, off
    assert alt == {'flicker': 2 * k, 'flicker_norm': 2.0, 'resid': k}, alt
    assert rows['offset']['format_ok'] == '1'


def test_flicker_mr(tmp_path):
    """Alternating global +-k: flicker 2k, flicker_mr 0. Alternating checkerboard +-k: both 2k."""
    import csv
    import numpy as np
    k, n = 3, 8
    rng = np.random.default_rng(1)
    src = [rng.integers(20, 236, (32, 48, 3), dtype=np.uint8) for _ in range(n)]
    cb = np.where((np.indices((32, 48)).sum(0) % 2)[..., None], k, -k).astype(np.int16)
    for d in ('in', 'glob', 'cb'):
        os.mkdir(tmp_path / d)
    _write(tmp_path / 'in' / 'c.mp4', src)
    _write(tmp_path / 'glob' / 'c.mp4', [f + k if t % 2 else f - k for t, f in enumerate(src)])
    _write(tmp_path / 'cb' / 'c.mp4', [(f + (cb if t % 2 else -cb)).astype(np.uint8) for t, f in enumerate(src)])
    csv_path = tmp_path / 'pc.csv'
    r = subprocess.run([sys.executable, 'evaluate.py', '--input', tmp_path / 'in', '--output', tmp_path / 'glob',
                        tmp_path / 'cb', '--metrics', 'none', '--skip-input-row', '--per-clip', csv_path],
                       capture_output=True, text=True, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
    assert r.returncode == 0, r.stderr
    rows = {os.path.basename(x['dir']): x for x in csv.DictReader(open(csv_path))}
    g, c = ({x: float(rows[d][x]) for x in ('flicker', 'flicker_mr', 'flicker_mr_norm')} for d in ('glob', 'cb'))
    assert abs(g['flicker'] - 2 * k) < 1e-6 and abs(g['flicker_mr']) < 1e-6, g
    assert abs(c['flicker'] - 2 * k) < 1e-6 and abs(c['flicker_mr'] - 2 * k) < 1e-6 and abs(c['flicker_mr_norm'] - 2) < 1e-6, c
