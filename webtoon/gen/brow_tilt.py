"""눈썹 기울이기 — 걱정 표정(눈썹 안쪽↑)을 재생성 없이 만든다(10-29: 프롬프트로는 안 바뀜).

각 눈썹을 바깥 끝을 축으로 회전해 안쪽 끝을 dy 픽셀 올린다. 원래 눈썹은 주변 피부색으로 지우고
회전한 눈썹을 알파(어두움 기반)로 다시 얹는다. 얼굴 구조(눈썹 두께·디자인)는 그대로 — 각도만 변함.

  py -3.12 webtoon/gen/brow_tilt.py IN.png OUT.png --brow 369,526,419,540,r --brow 437,527,485,542,l --dy 7
  --brow x1,y1,x2,y2,inner   inner = 안쪽 끝이 박스의 r(오른쪽) 또는 l(왼쪽)
"""
import argparse
import math

import numpy as np
from PIL import Image, ImageFilter


def tilt(img: Image.Image, box, inner: str, dy: float, thr: int = 150, pad: int = 10) -> Image.Image:
    from scipy import ndimage
    x1, y1, x2, y2 = box
    X1, Y1, X2, Y2 = x1 - pad, y1 - pad - int(dy), x2 + pad, y2 + pad
    a = np.asarray(img.convert("RGB")).astype(np.float32)
    patch = a[Y1:Y2, X1:X2]
    g = patch.mean(2)
    # 눈썹 = 박스 중심과 겹치는 어두운 연결 영역(꼬리 안티에일리어스까지). 머리카락 등 다른 덩어리는 제외
    lab, _ = ndimage.label(g < thr)
    core = lab[y1 - Y1:y2 - Y1 + 1, x1 - X1:x2 - X1 + 1]
    ids = [i for i in np.unique(core) if i and (core == i).sum() > 30]
    comp = np.isin(lab, ids)
    comp = ndimage.binary_dilation(comp, iterations=2)
    alpha = np.clip((thr - g) / (thr - 40), 0, 1) * comp
    skin = np.median(patch[(g > thr) & ~comp], axis=0)
    m = ndimage.binary_dilation(comp, iterations=2).astype(np.float32)
    m = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.0)),
                   np.float32)[..., None] / 255
    cleared = patch * (1 - m) + skin * m
    ys, xs = np.where(alpha > 0.3)
    L = xs.max() - xs.min()
    ang = math.degrees(math.atan2(dy, L))
    cy = ys.mean()
    layer = Image.fromarray(np.dstack([patch, alpha * 255]).astype(np.uint8), "RGBA")
    if inner == "r":   # 안쪽=오른쪽 끝을 올림 → 바깥(왼쪽) 끝 축으로 반시계
        center = (xs.min(), cy)
    else:
        center, ang = (xs.max(), cy), -ang
    rot = layer.rotate(ang, resample=Image.BICUBIC, center=center)
    base = Image.fromarray(cleared.astype(np.uint8), "RGB").convert("RGBA")
    base.alpha_composite(rot)
    out = img.convert("RGB").copy()
    out.paste(base.convert("RGB"), (X1, Y1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst")
    ap.add_argument("--brow", action="append", required=True)
    ap.add_argument("--dy", type=float, default=7)
    a = ap.parse_args()
    img = Image.open(a.src)
    meta = img.info
    for b in a.brow:
        *xy, inner = b.split(",")
        img = tilt(img, [int(v) for v in xy], inner, a.dy)
    from PIL import PngImagePlugin
    pi = PngImagePlugin.PngInfo()
    for k, v in meta.items():
        if isinstance(v, str):
            pi.add_text(k, v)
    pi.add_text("edit", f"brow_tilt dy={a.dy} {a.brow}")
    img.save(a.dst, pnginfo=pi)
    print("SAVED", a.dst)


if __name__ == "__main__":
    main()
