# -*- coding: utf-8 -*-
"""
골든 세트(대조 기준)와 판정 기록.

기준은 '절대 미학'이 아니라 **사용자가 확정한 우리 그림**이다. 확정 5편의 각 컷에 대해
확정본(배경 합성·팩트 톤다운·피부 보정이 된 최종 파일)이 아니라 그 컷을 만든 **원본 세트 파일**
(`<날짜>_v<k>_<n>.png`, 단색 배경)을 찾아 등록한다 — 판독 대상인 새 후보도 같은 원본 단계이기 때문.
원본 찾기: 확정본 얼굴 영역과 밝기(L) 차가 가장 작은 세트 파일.

  webtoon/judge_ref/golden/<character>.json      채택 기준 + 지표
  webtoon/judge_ref/log/<character>.jsonl        판정 이력(임계 재조정용)

임계: 캐릭터별 골든 산포 × MARGIN, 단 FLOOR 아래로는 내려가지 않는다(AI_fin 실측 근거 유지).
"""
import glob
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

from . import metrics as M

WEB = Path(__file__).resolve().parents[2]
APP_COMICS = WEB.parents[1] / "health_webtoon_app" / "data" / "comics"
REF = WEB / "judge_ref"

FLOOR = {"tone_L": 4.0, "tone_ab": 4.0, "contrast": 6.0, "skin": 16.0,
         "edge_density": 0.04, "line_width": 2.0, "gloss": 0.01,
         "face_artifact": 0.02, "asymmetry": 0.06}
MARGIN = 2.0
MIN_SAMPLES = 3

# 확정 에피소드 → (앱 사용자, 날짜)
CONFIRMED = {"kang_glucose": ("demo-kang", "2026-10-19"), "cha_caffeine": ("demo-cha", "2026-10-21"),
             "myung_supplement": ("demo-myung", "2026-10-23"), "han_burnout": ("demo-han", "2026-10-23"),
             "malnyeon_heat": ("demo-malnyeon", "2026-11-12")}


def _path(character, kind):
    d = REF / kind
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{character}.{'json' if kind == 'golden' else 'jsonl'}"


def load(character):
    p = _path(character, "golden")
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"character": character, "samples": []}


def _source_variant(final_path, box):
    """확정본 얼굴과 가장 비슷한 원본 세트 파일(같은 폴더의 <날짜>_v*_<n>.png)."""
    final_path = Path(final_path)
    day, n = final_path.stem.rsplit("_", 1)
    cands = sorted(final_path.parent.glob(f"{day}_v*_{n}.png"))
    if not cands:
        return None
    def face_l(p):
        a = np.asarray(Image.open(p).convert("L")).astype(np.float64)
        return M._crop(a[..., None], box)[..., 0]
    ref = face_l(final_path)
    best = min(cands, key=lambda c: float(np.abs(face_l(c) - ref).mean()))
    return best


def build_golden():
    """확정 5편으로 캐릭터별 골든 세트를 새로 만든다."""
    eps_dir = WEB / "episodes"
    lay_dir = WEB / "layouts"
    golden = {}
    for ep_id, (user, day) in CONFIRMED.items():
        ep = json.loads((eps_dir / f"{ep_id}.json").read_text(encoding="utf-8"))
        lay = json.loads((lay_dir / f"{ep_id}.json").read_text(encoding="utf-8"))
        for i, panel in enumerate(ep["panels"], 1):
            final = APP_COMICS / user / f"{day}_{i}.png"
            if not final.exists():
                continue
            pose = next(x for x in lay["panels"] if x["panel"] == i)["characters"][0]["pose"]
            box, _ = M.face_box(final, pose)
            src = _source_variant(final, box) or final
            m = M.extract(src, pose)
            golden.setdefault(panel["character"], []).append(
                {"path": str(src), "episode": ep_id, "panel": i, "mode": panel["mode"],
                 "expression": panel["expression"], "metrics": m})
    for ch, samples in golden.items():
        _path(ch, "golden").write_text(json.dumps({"character": ch, "samples": samples,
                                                   "built": time.strftime("%Y-%m-%d %H:%M:%S")},
                                                  ensure_ascii=False, indent=1), encoding="utf-8")
    return {ch: len(s) for ch, s in golden.items()}


def centroid(samples):
    ms = [s["metrics"] for s in samples]
    if not ms:
        return None
    c = {k: np.median(np.array([m[k] for m in ms]), axis=0).tolist() for k in ("lab_mean", "lab_std")}
    skins = [m["skin_rgb"] for m in ms if m.get("skin_rgb")]
    c["skin_rgb"] = np.median(np.array(skins), axis=0).tolist() if skins else None
    for k in ("edge_density", "line_width", "gloss", "face_artifact", "asymmetry"):
        c[k] = float(np.median([m[k] for m in ms]))
    return c


def thresholds(samples):
    c = centroid(samples)
    th = dict(FLOOR)
    if c is None or len(samples) < MIN_SAMPLES:
        return th, c
    spread = {}
    for s in samples:
        for k, v in M.distance(s["metrics"], c).items():
            if v == v:
                spread[k] = max(spread.get(k, 0.0), float(v))
    for k, v in spread.items():
        th[k] = max(FLOOR.get(k, 0.0), v * MARGIN)
    return th, c


def verdict(image_path, character, pose=None, mode=None, metrics=None, slack=1.5):
    """1심 → (합격 여부|None, 사유, 거리, 점수).

    기준 컷이 캐릭터당 2~3장뿐이고 개그/팩트 톤이 크게 달라, 산포로 임계를 만들면 지나치게
    느슨해진다(실측: 피부 허용치 70~172). 그래서 같은 모드의 기준 컷 중 **가장 가까운 한 장**과
    고정 허용치(FLOOR × slack)로 비교한다 — "확정본 중 적어도 하나와 같은 그림이어야 한다".
    """
    g = load(character)["samples"]
    same = [s for s in g if s.get("mode") == mode]
    samples = same or g
    if not samples:
        return None, ["골든 세트 없음"], {}, float("nan")
    m = metrics or M.extract(image_path, pose)
    best = None
    for s in samples:
        d = M.distance(m, s["metrics"])
        score = sum(v / (FLOOR[k] * slack) for k, v in d.items() if v == v)
        if best is None or score < best[1]:
            best = (d, score, s)
    d, score, ref = best
    reasons = [f"{k} {v:.3f}>{FLOOR[k] * slack:.3f}" for k, v in d.items()
               if v == v and v > FLOOR[k] * slack]
    return len(reasons) == 0, reasons, d, score


def reference_image(character, mode=None):
    """2심에 '같은 사람인가' 비교용으로 보여줄 기준 컷 경로."""
    g = load(character)["samples"]
    for s in g:
        if s.get("mode") == mode and os.path.exists(s["path"]):
            return s["path"]
    return next((s["path"] for s in g if os.path.exists(s["path"])), None)


def log(character, rec):
    with open(_path(character, "log"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"at": time.strftime("%Y-%m-%d %H:%M:%S"), **rec}, ensure_ascii=False) + "\n")
