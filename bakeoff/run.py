"""Apply one candidate model to every clip in a folder, writing rule-compliant lossless videos.

    python bakeoff/run.py --model NAME --input DIR --output DIR [--gpus 0,1] [--skip-done]

Reuses submission/inference.py (decode, lossless encode, per-GPU worker) with the candidate's
load/restore patched in. Score the output folder with evaluate.py.
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)  # run as a script: only bakeoff/ is on the path

import torch  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

from bakeoff.models import MODELS  # noqa: E402  (also puts submission/ on the path)
import inference  # noqa: E402


def _worker(rank, devices, name, clips, input_dir, output_dir):
    # module level so mp.spawn can pickle it; the child re-imports inference, so patch here.
    # Only restore is patched: patching inference.load_model too would make the fbcnn candidate's
    # load (which calls inference.load_model) recurse into the patch. Same loop as inference.worker.
    inference.restore = MODELS[name].restore
    device = devices[rank]
    model = MODELS[name].load(device)
    for clip in clips[rank::len(devices)]:
        t0 = time.time()
        try:
            count = inference.process_clip(model, device, os.path.join(input_dir, clip), os.path.join(output_dir, clip))
        except Exception as e:  # keep going with the other clips
            print(f'[{device}] {clip}: FAILED ({e})', flush=True)
            continue
        dt = time.time() - t0
        print(f'[{device}] {clip}: {count} frames, {dt:.1f}s ({dt / max(count, 1):.2f} s/frame)', flush=True)


def is_done(src, dst):
    from evaluate import probe  # lazy: evaluate imports pyiqa, too heavy for the spawned workers
    a, b = (probe(p) if os.path.isfile(p) else None for p in (src, dst))
    return bool(a and b and a.get('nb_frames') and a.get('nb_frames') == b.get('nb_frames'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=list(MODELS))
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--gpus', help='comma-separated GPU ids, default: all visible GPUs (CPU if none)')
    ap.add_argument('--skip-done', action='store_true', help='skip clips whose output has the input frame count')
    args = ap.parse_args()

    if not os.path.isdir(args.input):
        raise SystemExit(f'input folder not found: {args.input}')
    clips = inference.list_clips(args.input)
    if not clips:
        raise SystemExit(f'no clips found in {args.input}')
    os.makedirs(args.output, exist_ok=True)

    ids = [int(i) for i in args.gpus.split(',')] if args.gpus else range(torch.cuda.device_count())
    devices = [torch.device(f'cuda:{i}') for i in ids] or [torch.device('cpu')]

    todo = []
    for name in clips:
        if args.skip_done and is_done(os.path.join(args.input, name), os.path.join(args.output, name)):
            print(f'skip {name}', flush=True)
        else:
            todo.append(name)

    devices = devices[:len(todo)]
    t0 = time.time()
    if todo:
        print(f'model={args.model}: {len(todo)} clips on {", ".join(map(str, devices))}', flush=True)
        a = (devices, args.model, todo, args.input, args.output)
        if len(devices) == 1:
            _worker(0, *a)
        else:
            mp.spawn(_worker, args=a, nprocs=len(devices))
    wall = time.time() - t0

    from evaluate import probe
    done = [n for n in clips if is_done(os.path.join(args.input, n), os.path.join(args.output, n))]
    # wall clock over the clips run now (model load and all GPUs included), skipped clips excluded
    frames = sum(int(probe(os.path.join(args.input, n))['nb_frames']) for n in todo if n in done)
    mean = f'{wall / frames:.3f}' if frames else 'n/a'
    print(f'done {len(done)}/{len(clips)} clips, mean {mean} s/frame', flush=True)
    sys.exit(0 if len(done) == len(clips) else 1)


if __name__ == '__main__':
    main()
