# -*- coding: utf-8 -*-
"""
배경 합성 — 단색 배경 인물 컷에서 인물(+앞 세트)을 오려 장소 배경 위에 얹는다.

오려내기: 인물 컷은 단색 파스텔 배경 + 굵은 외곽선이라, 테두리에서 배경색 플러드필로 '벽'만
지운다(외곽선에서 멈춤). 카운터 같은 앞 세트는 벽과 색이 달라 그대로 남아 인물 앞을 가린다.
별도 배경제거 모델 없이 동작한다. 수치는 style.json background_compose 에서 읽는다.

    py -3.12 webtoon/gen/compose_background.py --panel <인물컷.png> --bg <배경.png> [<배경2.png> ...]
    → webtoon/out/backgrounds/compose/<컷>__<배경>.png + <컷>_compare.png(원본|합성들)
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layout_test  # noqa: E402  (contact_sheet 재사용)

ROOT = Path(__file__).resolve().parents[1]          # webtoon/
STYLE = ROOT / "prompts" / "style.json"
BG_DIR = ROOT / "out" / "backgrounds"
OUT = BG_DIR / "compose"


def selected_background(location: str) -> Path:
    """build_background.py --select 로 확정한 장소 배경."""
    p = BG_DIR / location / f"{location}.png"
    if not p.exists():
        raise FileNotFoundError(f"확정 배경이 없습니다: {p} "
                                f"(build_background.py --location {location} --select N)")
    return p


def cutout_mask(panel: Image.Image, tol: int, hole_diff: int = 2, hole_area: int = 1500) -> np.ndarray:
    """인물(+앞 세트)=255, 벽=0 인 마스크. 테두리 중 벽 색과 가까운 점들에서 플러드필.

    팔로 머리를 감싼 고리 안쪽처럼 테두리와 막힌 벽은 필이 못 닿는다(10-29 뒷머리 긁기 실측).
    그런 덩어리 중 평균색이 벽과 hole_diff 이내이고 hole_area 픽셀 이상인 것만 벽으로 지운다.
    피부는 보통 벽과 4 이상 차이 나지만, 팩트 컷 회색 머리 인물은 1~2 라서 compose() 가 팩트 컷엔 이 단계를 끈다.
    """
    rgb = np.array(panel.convert("RGB"))
    h, w = rgb.shape[:2]
    wall = np.median(rgb[: h // 10].reshape(-1, 3), axis=0)     # 상단 10% = 벽 색
    ff = np.zeros((h + 2, w + 2), np.uint8)
    img = rgb.copy()
    # 아래 테두리는 시드로 쓰지 않는다: 화면 밖으로 잘린 셔츠 밑단은 외곽선이 없어 필이 번진다(실측)
    seeds = [(x, 0) for x in range(0, w, 16)]
    seeds += [(0, y) for y in range(0, h, 16)] + [(w - 1, y) for y in range(0, h, 16)]
    for x, y in seeds:
        if ff[y + 1, x + 1] or np.abs(rgb[y, x].astype(int) - wall).max() > tol * 2:
            continue                                              # 이미 채움 / 벽 아님(카운터 등)
        cv2.floodFill(img, ff, (x, y), (0, 0, 0), (tol,) * 3, (tol,) * 3,
                      4 | cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | (255 << 8))
    mask = np.where(ff[1:-1, 1:-1] > 0, 0, 255).astype(np.uint8)
    near = (np.abs(rgb.astype(int) - wall).max(axis=2) <= tol) & (mask > 0)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(near.astype(np.uint8), connectivity=4)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= hole_area and \
                np.abs(rgb[lab == i].mean(axis=0) - wall).max() <= hole_diff:
            mask[lab == i] = 0
    return mask


def soften(bg: Image.Image, c: dict) -> Image.Image:
    """배경을 살짝 흐리고 채도를 낮춰 인물이 앞으로 나오게 한다."""
    if c.get("bg_soften_blur"):
        bg = bg.filter(ImageFilter.GaussianBlur(c["bg_soften_blur"]))
    bg = ImageEnhance.Color(bg).enhance(c.get("bg_soften_saturation", 1.0))
    return ImageEnhance.Brightness(bg).enhance(c.get("bg_soften_brightness", 1.0))


def compose(panel_path: Path, bg_path: Path, c: dict, desaturate: bool = False) -> Image.Image:
    """desaturate: 팩트 컷 — 인물 컷과 같은 톤다운을 배경에도 준다(generate.run_generation 과 동일 값)."""
    panel = Image.open(panel_path).convert("RGB")
    bg = soften(Image.open(bg_path).convert("RGB").resize(panel.size, Image.LANCZOS), c)
    if desaturate:
        bg = ImageEnhance.Brightness(ImageEnhance.Color(bg).enhance(0.35)).enhance(0.92)
    # 팩트 컷은 인물도 채도 0.35배라 회색 얼굴·손이 회색 벽과 색차 1~2 → 막힌 벽 제거가 얼굴을 지운다
    # (11-12 말년 여사 3컷: 얼굴 색차 1.3, 손 1.6 실측). 팩트 컷에선 막힌 벽 제거를 끈다.
    hole_area = 10 ** 9 if desaturate else c.get("hole_min_area", 1500)
    mask = Image.fromarray(cutout_mask(panel, c.get("key_tolerance", 14),
                                       c.get("hole_max_diff", 2), hole_area))
    if c.get("edge_feather"):
        mask = mask.filter(ImageFilter.GaussianBlur(c["edge_feather"]))
    return Image.composite(panel, bg, mask)


def main() -> None:
    ap = argparse.ArgumentParser(description="인물 컷 + 장소 배경 합성")
    ap.add_argument("--panel", required=True)
    ap.add_argument("--bg", nargs="+", required=True)
    args = ap.parse_args()

    c = json.loads(STYLE.read_text(encoding="utf-8")).get("background_compose", {})
    panel = Path(args.panel)
    OUT.mkdir(parents=True, exist_ok=True)
    outs = []
    for b in map(Path, args.bg):
        o = OUT / f"{panel.stem}__{b.stem}.png"
        compose(panel, b, c).save(o)
        outs.append(o)
        print(f"COMPOSED: {o}")
    sheet = OUT / f"{panel.stem}_compare.png"
    layout_test.contact_sheet([panel, *outs], ["원본"] + [b.stem for b in map(Path, args.bg)], sheet)
    print(f"COMPARE_SHEET: {sheet}")


if __name__ == "__main__":
    main()
