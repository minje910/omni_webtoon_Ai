# -*- coding: utf-8 -*-
"""
팩트(3)컷 피부 혈색 자동 보정 — 11-23 사용자 확정 '혈색 약'(R×1.02, G×0.965, B×0.94)을 자동화.

배경: 팩트 컷은 톤다운(채도 0.35배) 때문에 피부까지 회백색(채도 0.02~0.05)이 된다. 사용자는
"너무 창백하다"며 피부(얼굴·목·손)만 따뜻하게 하는 '혈색 약'을 골랐다(memory: fact-skin-tone).
수동판(out/episodes/fact_skin_fix.py)은 사람이 컷마다 시드 좌표를 찍었다. 여기서는
  · 얼굴 검출 박스 안쪽 격자점 + 레이아웃 손목 위치를 시드로 쓰고
  · '밝고 채도 낮은' 연결 영역 중 시드에 닿은 것만, 얼굴~목 범위·손 주변으로 잘라 쓴다
    (흰 셔츠·가운이 피부와 이어져도 범위 밖은 건드리지 않게 — 말년 여사 블라우스 사례).
"""
import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage as nd

FACTOR = (1.02, 0.965, 0.94)


def skin_mask(a, face, wrists=(), W=None, H=None):
    H, W = a.shape[:2]
    mx, mn = a.max(2), a.min(2)
    sat = (mx - mn) / np.maximum(mx, 1)
    cand = (mx > 170) & (mx < 246) & (sat < 0.12)   # 246↑ 순백(종이·하이라이트)은 피부 아님
    lab, _ = nd.label(cand)
    x1, y1, x2, y2 = face
    fw, fh = x2 - x1, y2 - y1
    seeds = [(int(x1 + fw * fx), int(y1 + fh * fy)) for fx in (0.3, 0.5, 0.7) for fy in (0.45, 0.6, 0.75)]
    ids = {lab[min(H - 1, max(0, y)), min(W - 1, max(0, x))] for x, y in seeds} - {0}
    m = np.isin(lab, list(ids))
    # 얼굴~목 범위로 자르기(셔츠·가운으로 번지지 않게)
    region = np.zeros_like(m)
    region[int(max(0, y1 - 0.1 * fh)):int(min(H, y2 + 0.55 * fh)),
           int(max(0, x1 - 0.1 * fw)):int(min(W, x2 + 0.1 * fw))] = True
    m &= region
    # 손: 레이아웃 손목 주변에 닿은 '손 크기' 덩어리만 통째로(상자로 자르면 사각 자국이 남는다).
    sizes = np.bincount(lab.ravel())
    for wx, wy in wrists:
        px, py = int(wx * W), int(wy * H)
        r = int(0.06 * W)
        hid = {lab[y, x] for y in range(max(0, py - r), min(H, py + r), 4)
               for x in range(max(0, px - r), min(W, px + r), 4)} - {0}
        for h in hid:
            if 0.0008 * W * H < sizes[h] < 0.008 * W * H:   # 소매·셔츠(큰 덩어리)·잡티 제외
                m |= lab == h
    m = nd.binary_fill_holes(m)
    return nd.binary_dilation(m, iterations=2)


def warm(img, face, wrists=(), factor=FACTOR):
    a = np.asarray(img.convert("RGB")).astype(float)
    m = skin_mask(a, face, wrists)
    w = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.5))
                   ).astype(float)[..., None] / 255
    o = a * (1 - w) + np.clip(a * np.array(factor), 0, 255) * w
    return Image.fromarray(o.round().astype(np.uint8)), m


def face_saturation(img, face):
    a = np.asarray(img.convert("RGB")).astype(float)
    x1, y1, x2, y2 = [int(v) for v in face]
    f = a[y1:y2, x1:x2].reshape(-1, 3)
    f = f[(f.max(1) > 170)]
    if not len(f):
        return 0.0
    med = np.median(f, axis=0)
    return float((med.max() - med.min()) / med.max())
