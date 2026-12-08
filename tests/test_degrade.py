# tests/test_degrade.py
import os, tempfile, cv2
from finetune.degrade import degrade_clip

def test_degrade_keeps_geometry_and_adds_error():
    src = 'submission/val/sample.mp4'
    with tempfile.TemporaryDirectory() as t:
        dst = f'{t}/d.mp4'
        degrade_clip(src, dst, crf=28, blur_sigma=0.5)
        a, b = cv2.VideoCapture(src), cv2.VideoCapture(dst)
        fa, fb = a.read()[1], b.read()[1]
        assert fa.shape == fb.shape
        assert int(a.get(cv2.CAP_PROP_FRAME_COUNT)) == int(b.get(cv2.CAP_PROP_FRAME_COUNT))
        assert abs(fa.astype(int) - fb.astype(int)).mean() > 0.5


def test_scale_jitter_keeps_geometry_and_degrades_more():
    src = 'submission/val/sample.mp4'

    def diff_and_geometry(path):
        a, b = cv2.VideoCapture(src), cv2.VideoCapture(path)
        fa, fb = a.read()[1], b.read()[1]
        assert fa.shape == fb.shape
        assert int(a.get(cv2.CAP_PROP_FRAME_COUNT)) == int(b.get(cv2.CAP_PROP_FRAME_COUNT))
        return abs(fa.astype(int) - fb.astype(int)).mean()

    with tempfile.TemporaryDirectory() as t:
        degrade_clip(src, f'{t}/crf20.mp4', crf=20, blur_sigma=0)
        degrade_clip(src, f'{t}/jitter.mp4', crf=20, blur_sigma=0, down=0.6)
        assert diff_and_geometry(f'{t}/jitter.mp4') > diff_and_geometry(f'{t}/crf20.mp4')
