# -*- coding: utf-8 -*-
"""
1심 수치 지표 — 얼굴·인물 영역에서만 잰다.

AI_fin 판(8월)은 프레이밍이 고정이라 얼굴 박스를 상대좌표(위 5~32%)로 박아 두었다. 지금 레이아웃
파이프라인은 코가 44% 높이에 있고 배경은 확정 후 합성으로 바뀌므로, 얼굴 검출 박스
(layout_test.detect_head, 실패 시 레이아웃 코 위치)를 기준으로 영역을 잡고 배경 지표는 뺐다.

지표(전부 numpy/PIL — 추가 다운로드 없음)
  face_lab   : 얼굴 LAB 평균·표준편차 → 피부색·음영 무게
  skin_rgb   : 얼굴 피부 중앙값 → 시드·표정별 피부톤 드리프트(회백 피부 포함)
  line       : 상반신 어두운 선 밀도·굵기 → 플랫 웹툰 선화 유지
  gloss      : 얼굴 고휘도 하이라이트 → 글로시·반실사 혼입(금지 화풍)
  artifact   : 얼굴 고채도 비피부 픽셀 → 파란 홍채·색수차
  asymmetry  : 얼굴 좌우 거울 차이 → 눈 붕괴·비대칭
"""
import numpy as np
from PIL import Image


def _crop(a, box):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    h, w = a.shape[:2]
    return a[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]


def _to_lab(rgb_u8):
    a = rgb_u8.astype(np.float64) / 255.0
    m = a > 0.04045
    a[m] = ((a[m] + 0.055) / 1.055) ** 2.4
    a[~m] = a[~m] / 12.92
    mat = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = a @ mat.T / np.array([0.95047, 1.0, 1.08883])
    m2 = xyz > 0.008856
    xyz[m2] = np.cbrt(xyz[m2])
    xyz[~m2] = 7.787 * xyz[~m2] + 16.0 / 116.0
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    return np.stack([116 * y - 16, 500 * (x - y), 200 * (y - z)], axis=-1)


def face_box(image_path, pose=None):
    """얼굴 박스(x1,y1,x2,y2 픽셀). 검출 실패 시 레이아웃 코 위치 기준 고정 크기."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    W, H = Image.open(image_path).size
    pose = pose or {"nose": [0.5, 0.44]}
    try:
        import layout_test
        head = layout_test.detect_head(Path(image_path), pose)
        if head:
            return tuple(head["face"]), head.get("src", "detect")
    except Exception:  # noqa: BLE001 — 검출기가 없어도 판독은 계속
        pass
    nx, ny = pose["nose"][0] * W, pose["nose"][1] * H
    return (nx - 0.12 * W, ny - 0.13 * H, nx + 0.12 * W, ny + 0.06 * H), "layout"


def _skin_median(face):
    p = face.reshape(-1, 3).astype(np.float64)
    m = (p[:, 0] >= p[:, 1]) & (p[:, 1] >= p[:, 2]) & (p[:, 0] > 120) & (p[:, 0] < 252)
    sel = p[m]
    return np.median(sel, axis=0) if len(sel) > 50 else None


def _line_stats(rgb):
    lum = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
    dark = lum < 110
    runs = []
    step = max(1, dark.shape[0] // 150)
    for row in dark[::step]:
        idx = np.flatnonzero(np.diff(np.concatenate(([0], row.view(np.int8), [0]))))
        if len(idx):
            runs.append(idx[1::2] - idx[::2])
    runs = np.concatenate(runs) if runs else np.array([0])
    runs = runs[(runs >= 2) & (runs <= 30)]
    return float(dark.mean()), (float(np.median(runs)) if len(runs) else 0.0)


def extract(path, pose=None):
    rgb = np.asarray(Image.open(path).convert("RGB"))
    box, src = face_box(path, pose)
    face = _crop(rgb, box)
    x1, y1, x2, y2 = box
    fw = x2 - x1
    body = _crop(rgb, (x1 - 0.8 * fw, y1, x2 + 0.8 * fw, y2 + 2.2 * (y2 - y1)))
    lab = _to_lab(face)
    lum = face[..., 0] * 0.299 + face[..., 1] * 0.587 + face[..., 2] * 0.114
    f = face.astype(np.float64)
    mx, mn = f.max(axis=2), f.min(axis=2)
    sat = (mx - mn) / (mx + 1e-6)
    skin_like = (f[..., 0] >= f[..., 1]) & (f[..., 1] >= f[..., 2])
    w2 = lum.shape[1] // 2 * 2
    asym = float(np.abs(lum[:, :w2 // 2] - lum[:, w2 // 2:w2][:, ::-1]).mean() / 255.0)
    density, width = _line_stats(body)
    skin = _skin_median(face)
    skin_sat = None
    if skin is not None:
        skin_sat = float((skin.max() - skin.min()) / (skin.max() + 1e-6))
    return {
        "face_box": [round(v, 1) for v in box], "face_src": src,
        "lab_mean": lab.reshape(-1, 3).mean(axis=0).tolist(),
        "lab_std": lab.reshape(-1, 3).std(axis=0).tolist(),
        "skin_rgb": skin.tolist() if skin is not None else None,
        "skin_sat": skin_sat,
        "edge_density": density, "line_width": width,
        "gloss": float((lum > 248).mean()),
        "face_artifact": float(((sat > 0.22) & (~skin_like)).mean()),
        "asymmetry": asym,
    }


def distance(m, g):
    d = {}
    d["tone_L"] = abs(m["lab_mean"][0] - g["lab_mean"][0])
    d["tone_ab"] = float(np.hypot(m["lab_mean"][1] - g["lab_mean"][1], m["lab_mean"][2] - g["lab_mean"][2]))
    d["contrast"] = abs(m["lab_std"][0] - g["lab_std"][0])
    if m.get("skin_rgb") and g.get("skin_rgb"):
        d["skin"] = float(np.abs(np.array(m["skin_rgb"]) - np.array(g["skin_rgb"])).max())
    else:
        d["skin"] = float("nan")
    d["edge_density"] = abs(m["edge_density"] - g["edge_density"])
    d["line_width"] = abs(m["line_width"] - g["line_width"])
    # 아래는 '기준보다 나빠진 만큼'만 벌점
    d["gloss"] = max(0.0, m["gloss"] - g["gloss"])
    d["face_artifact"] = max(0.0, m["face_artifact"] - g["face_artifact"])
    d["asymmetry"] = max(0.0, m["asymmetry"] - g["asymmetry"])
    return d
