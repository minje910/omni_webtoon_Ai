# -*- coding: utf-8 -*-
"""레이아웃 → 포즈 밑그림 → T2I-Adapter 생성 → 규칙 기반 말풍선 (1컷 시험).

사람이 그리는 순서를 흉내 낸다:
  1) 레이아웃: 인물 위치(포즈 18점)와 말풍선 예약 영역을 먼저 정한다(webtoon/layouts/*.json).
  2) 밑그림: 포즈 좌표로 OpenPose 뼈대 이미지를 직접 그린다(검출기 불필요).
  3) 생성: 뼈대를 T2I-Adapter(OpenPose, SDXL)로 넣어 구도·자세를 고정한다.
     ControlNet 대신 Adapter 를 쓰는 이유: 가중치 ~300MB 이고 스텝마다가 아니라
     1회만 돌아 4GB VRAM·속도 부담이 거의 없다.
  4) 말풍선: 그림에는 그리지 않고, 얼굴 박스를 피해 예약 영역에 벡터로 얹는다.

비교를 위해 같은 시드로 adapter_scale=0(기존 방식과 동일) 컷도 함께 만든다.

사용:
    py -3.12 webtoon/gen/layout_test.py --layout kang_test
    py -3.12 webtoon/gen/layout_test.py --layout kang_test --only-bubble   # 생성 없이 풍선만 재조판
    py -3.12 webtoon/gen/layout_test.py --scales 0,1.0,1.2 --framing "facing viewer" --tag nofr
    py -3.12 webtoon/gen/layout_test.py --scales 0.8,1.0 --factor 0.5 --tag f05

말풍선은 생성 이미지에서 OpenPose 로 실제 머리 위치를 다시 검출해 배치한다
(레이아웃은 모델에 '제안'일 뿐이라 실제 머리가 더 크고 높게 나올 수 있다).
검출 실패 시 레이아웃 포즈로 폴백한다.
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

# 로컬 캐시 전용(generate.py 와 같은 규칙). 단독 실행 시 diffusers 보다 generate 가 늦게 import 되므로 여기도 둔다.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from PIL import Image, ImageDraw  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "webtoon" / "prompts" / "style.json"
LAYOUTS_DIR = ROOT / "webtoon" / "layouts"
OUT_DIR = ROOT / "webtoon" / "out" / "layout_test"
ADAPTER_REPO = "TencentARC/t2i-adapter-openpose-sdxl-1.0"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compose_strip  # noqa: E402  (한글 폰트·줄바꿈 재사용)

# OpenPose 18점(COCO) 순서와 표준 뼈대/색 — Adapter 가 학습한 그림 규약 그대로.
KEYPOINTS = ["nose", "neck", "r_shoulder", "r_elbow", "r_wrist", "l_shoulder",
             "l_elbow", "l_wrist", "r_hip", "r_knee", "r_ankle", "l_hip",
             "l_knee", "l_ankle", "r_eye", "l_eye", "r_ear", "l_ear"]
LIMBS = [(1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10),
         (1, 11), (11, 12), (12, 13), (1, 0), (0, 14), (14, 16), (0, 15), (15, 17)]
COLORS = [(255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0),
          (85, 255, 0), (0, 255, 0), (0, 255, 85), (0, 255, 170), (0, 255, 255),
          (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255), (170, 0, 255),
          (255, 0, 255), (255, 0, 170), (255, 0, 85)]


# ── 2) 밑그림 ────────────────────────────────────────────────────────────

def draw_pose(layout: dict) -> Image.Image:
    """레이아웃의 포즈 좌표 → OpenPose 뼈대 이미지(검은 바탕)."""
    import cv2
    import numpy as np
    W, H = layout["canvas"]
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    stick = max(4, int(W / 1024 * 6))
    for ch in layout["characters"]:
        pts = [ch["pose"].get(k) for k in KEYPOINTS]
        pts = [(p[0] * W, p[1] * H) if p else None for p in pts]
        for i, (a, b) in enumerate(LIMBS):
            if pts[a] is None or pts[b] is None:
                continue
            (x1, y1), (x2, y2) = pts[a], pts[b]
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            length = math.hypot(x2 - x1, y2 - y1)
            angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
            poly = cv2.ellipse2Poly((int(mx), int(my)), (int(length / 2), stick),
                                    int(angle), 0, 360, 1)
            layer = canvas.copy()
            cv2.fillConvexPoly(layer, poly, COLORS[i])
            canvas = cv2.addWeighted(canvas, 0.4, layer, 0.6, 0)
        for i, p in enumerate(pts):
            if p is not None:
                cv2.circle(canvas, (int(p[0]), int(p[1])), stick, COLORS[i], -1)
    return Image.fromarray(canvas)


BLOCK_COLORS = {"bg": (232, 216, 196), "skin": (246, 222, 202), "hair": (25, 25, 30),
                "shirt": (238, 238, 240), "tie": (196, 40, 50), "cup": (150, 110, 80),
                "cookie": (110, 70, 45), "paper": (250, 250, 248), "bag": (205, 180, 140),
                "counter": (214, 186, 150), "can": (40, 110, 210), "phone": (40, 40, 46),
                "heatpack": (218, 190, 150), "remote": (242, 242, 238)}

# 캐릭터별 덩어리 색 — style.json 외모 태그와 맞춘다(색이 어긋나면 img2img 가 그 색을 따라간다).
# tie=None 이면 넥타이 대신 깃 안쪽 inner 색(블라우스 등)을 V 로 보인다.
BLOCK_STYLES = {
    "kang_manager": {"hair": (25, 25, 30), "shirt": (238, 238, 240), "tie": (196, 40, 50)},
    "oh_pharmacist": {"hair": (85, 55, 38), "shirt": (246, 246, 248), "tie": None,
                      "inner": (240, 175, 190), "eyes": (60, 40, 30)},
    # 후드티: 넥타이 없음 + 목 뒤 후드 덩어리(hood) + 둥근 목선 안쪽 흰 티(inner_round)
    "cha_youth": {"hair": (25, 25, 30), "shirt": (165, 165, 172), "tie": None,
                  "hood": (150, 150, 158), "inner_round": (245, 245, 245)},
    # 형광 핑크 바람막이(지퍼 잠금 → 깃 V 없음) + 핑크 바이저 띠, 갈색 곱슬 단발
    "myung_aunt": {"hair": (95, 62, 48), "shirt": (238, 96, 150), "tie": None,
                   "visor": (236, 40, 130), "zip": (230, 110, 40)},
    # 세이지 니트 가디건 + 베이지 블라우스(깃 V 안쪽), 짙은 갈색 낮은 포니테일
    "han_caregiver": {"hair": (60, 40, 32), "shirt": (150, 170, 135), "tie": None,
                      "inner": (236, 222, 198)},
    # 팥죽색 꽃무늬 가디건 + 크림 블라우스(깃 V 안쪽), 짧은 회색 파마머리
    "malnyeon_grandma": {"hair": (178, 176, 174), "shirt": (150, 82, 78), "tie": None,
                         "inner": (238, 228, 210)},
}


def draw_blocking(layout: dict) -> Image.Image:
    """레이아웃 포즈 → 평면색 '덩어리 밑그림'(배경·머리·머리카락·셔츠·넥타이·팔·소품·세트).

    포즈 뼈대는 모델이 '제안'으로만 받아 클로즈업으로 바꿔 버린다(실측). 덩어리 밑그림을
    img2img 초기 이미지로 쓰면 구도가 초기 잠재값에 박혀 머리 위치·크기를 따를 수밖에 없다.
    색은 캐릭터 태그(BLOCK_STYLES)와 배경(beige)에 맞춘다.

    소품 prop: {"kind": cup|cookie|paper|bag, "hand": "r"|"l"|"both"} — both 면 두 손목 사이.
    세트 set: [{"kind": "counter", "box": [x1,y1,x2,y2]}] — 인물 '앞'에 그려 하반신을 가린다.
    """
    W, H = layout["canvas"]
    img = Image.new("RGB", (W, H), BLOCK_COLORS["bg"])
    d = ImageDraw.Draw(img)
    for ch in layout["characters"]:
        st = {**BLOCK_COLORS, **BLOCK_STYLES.get(ch["id"], {})}
        P = {k: (v[0] * W, v[1] * H) for k, v in ch["pose"].items()}
        hw = abs(P["l_ear"][0] - P["r_ear"][0]) if "l_ear" in P and "r_ear" in P else 0.16 * W
        nx, ny = P["nose"]
        eye_y = min(P[k][1] for k in ("r_eye", "l_eye", "nose") if k in P)
        top, chin = eye_y - hw * 0.65, ny + hw * 0.45
        sw = abs(P["l_shoulder"][0] - P["r_shoulder"][0])
        arm = sw * 0.22                                   # 팔 굵기
        # 몸통(셔츠): 어깨 → 엉덩이(캔버스 밖이면 바닥까지)
        sy = (P["r_shoulder"][1] + P["l_shoulder"][1]) / 2
        hy = max(P.get("r_hip", (0, H))[1], P.get("l_hip", (0, H))[1])
        d.polygon([(P["r_shoulder"][0] - arm * 0.3, sy), (P["l_shoulder"][0] + arm * 0.3, sy),
                   (P["l_shoulder"][0] + arm * 0.1, hy + 5), (P["r_shoulder"][0] - arm * 0.1, hy + 5)],
                  fill=st["shirt"])
        d.ellipse([P["r_shoulder"][0] - arm * 0.6, sy - arm * 0.5,
                   P["l_shoulder"][0] + arm * 0.6, sy + arm * 0.9], fill=st["shirt"])
        nw = hw * 0.42
        # 후드(목 뒤 접힌 모자): 머리보다 먼저 그려 목·머리에 가리게 한다
        if st.get("hood"):
            d.ellipse([nx - hw * 0.75, sy - hw * 0.35, nx + hw * 0.75, sy + hw * 0.3], fill=st["hood"])
        # 목 → 머리
        d.rectangle([nx - nw / 2, chin - hw * 0.15, nx + nw / 2, sy + 4], fill=st["skin"])
        d.ellipse([nx - hw / 2, top, nx + hw / 2, chin], fill=st["skin"])
        d.chord([nx - hw * 0.54, top - hw * 0.08, nx + hw * 0.54, top + hw * 0.95],
                180, 360, fill=st["hair"])
        # 바이저: 이마 위 띠(머리카락 위에 그려 위치를 고정)
        if st.get("visor"):
            d.rectangle([nx - hw * 0.56, top + hw * 0.02, nx + hw * 0.56, top + hw * 0.22], fill=st["visor"])
        # 눈동자 점: 안경 캐릭터는 빈 얼굴이면 안경알을 흰색으로 칠해 버린다(실측) → 눈을 박아 둔다
        if st.get("eyes"):
            er = hw * 0.075
            for k in ("r_eye", "l_eye"):
                if k in P:
                    ex, ey = P[k]
                    d.ellipse([ex - er, ey - er * 1.3, ex + er, ey + er * 1.3], fill=st["eyes"])
        # 깃 + 넥타이(또는 깃 안쪽 블라우스 V)
        if st.get("inner_round"):                       # 후드티 둥근 목선(티셔츠)
            d.chord([nx - nw * 0.9, sy - hw * 0.25, nx + nw * 0.9, sy + hw * 0.2],
                    0, 180, fill=st["inner_round"])
        elif st.get("tie") is None and st.get("inner"):
            d.polygon([(nx - nw * 1.1, sy - 4), (nx, sy + hw * 0.75), (nx + nw * 1.1, sy - 4)],
                      fill=st["inner"])
        elif st.get("zip"):                              # 지퍼 잠근 점퍼: 가운데 지퍼선만
            d.line([(nx, sy - hw * 0.1), (nx, min(hy, H))], fill=st["zip"], width=max(3, int(hw * 0.05)))
        else:
            d.polygon([(nx - nw * 0.9, sy - 4), (nx, sy + hw * 0.35), (nx + nw * 0.9, sy - 4)],
                      fill=st["shirt"])
            d.polygon([(nx - hw * 0.1, sy + hw * 0.15), (nx + hw * 0.1, sy + hw * 0.15),
                       (nx + hw * 0.16, min(hy, H) - hw * 0.4), (nx, min(hy, H) - hw * 0.2),
                       (nx - hw * 0.16, min(hy, H) - hw * 0.4)], fill=st["tie"])
        # 팔(어깨→팔꿈치→손목), 손
        for s in ("r", "l"):
            pts = [P[f"{s}_{k}"] for k in ("shoulder", "elbow", "wrist") if f"{s}_{k}" in P]
            d.line(pts, fill=st["shirt"], width=int(arm), joint="curve")
            for x, y in pts[1:]:
                d.ellipse([x - arm / 2, y - arm / 2, x + arm / 2, y + arm / 2], fill=st["shirt"])
            if f"{s}_wrist" in P:
                x, y = P[f"{s}_wrist"]
                r = arm * 0.5
                d.ellipse([x - r, y - r, x + r, y + r], fill=st["skin"])
        # 소품: 레이아웃이 지정하면 그 손(들)에 덩어리로
        prop = ch.get("prop")
        if prop:
            color = st.get(prop["kind"], (150, 110, 80))
            pw = hw * 0.55
            if prop["hand"] == "both" and "r_wrist" in P and "l_wrist" in P:
                (x1, y1), (x2, y2) = P["r_wrist"], P["l_wrist"]
                y = (y1 + y2) / 2
                tall = hw * (1.35 if prop["kind"] == "paper" else 0.9)
                d.rectangle([min(x1, x2) - pw * 0.3, y - tall, max(x1, x2) + pw * 0.3, y + pw * 0.15],
                            fill=color, outline=(150, 140, 130) if prop["kind"] == "paper" else None,
                            width=3)
                for x, yy in (P["r_wrist"], P["l_wrist"]):   # 손은 소품 앞(쥐고 있는 모양)
                    r = arm * 0.5
                    d.ellipse([x - r, yy - r, x + r, yy + r], fill=st["skin"])
            elif f"{prop['hand']}_wrist" in P:
                x, y = P[f"{prop['hand']}_wrist"]
                if prop["kind"] == "cookie":
                    r = pw * 0.8          # 작으면 모델이 무시한다(실측: 0.45 → 쿠키 사라짐)
                    d.ellipse([x - r, y - r * 1.9, x + r, y + r * 0.1], fill=color)
                elif prop["kind"] in ("can", "phone", "remote"):   # 세로로 긴 소품(캔·휴대폰·리모컨)
                    w2, h2 = {"can": (pw * 0.32, pw * 1.5), "remote": (pw * 0.34, pw * 1.45)}.get(prop["kind"], (pw * 0.3, pw * 1.05))
                    d.rectangle([x - w2, y - h2, x + w2, y + pw * 0.1], fill=color)
                    r = arm * 0.5                         # 손은 소품 앞(쥐고 있는 모양)
                    d.ellipse([x - r, y - r, x + r, y + r], fill=st["skin"])
                else:
                    d.rectangle([x - pw / 2, y - pw * 1.1, x + pw / 2, y + pw * 0.1], fill=color)
    # 세트(카운터 등)는 인물 앞
    for item in layout.get("set", []):
        x1, y1, x2, y2 = item["box"]
        d.rectangle([x1 * W, y1 * H, x2 * W, y2 * H], fill=BLOCK_COLORS.get(item["kind"], (200, 180, 150)))
    # 세트가 손을 가리면 쥐고 있는 소품이 사라지므로, 세트 위에 걸친 'both' 소품은 다시 앞에 그린다.
    for ch in layout["characters"]:
        prop = ch.get("prop")
        if layout.get("set") and prop and prop["hand"] == "both" and prop.get("on_set"):
            st = {**BLOCK_COLORS, **BLOCK_STYLES.get(ch["id"], {})}
            P = {k: (v[0] * W, v[1] * H) for k, v in ch["pose"].items()}
            hw = abs(P["l_ear"][0] - P["r_ear"][0]) if "l_ear" in P and "r_ear" in P else 0.16 * W
            (x1, y1), (x2, y2) = P["r_wrist"], P["l_wrist"]
            y = (y1 + y2) / 2
            d.rectangle([min(x1, x2) - hw * 0.15, y - hw * 0.9, max(x1, x2) + hw * 0.15, y + hw * 0.1],
                        fill=st[prop["kind"]])
            for x, yy in (P["r_wrist"], P["l_wrist"]):
                r = hw * 0.12
                d.ellipse([x - r, yy - r, x + r, yy + r], fill=st["skin"])
    return img


def head_from_pose(pose: dict, W: int, H: int, src: str) -> dict:
    """포즈 점(비율) → 머리 기하(px): face=말풍선이 덮으면 안 되는 머리 박스, mouth=꼬리 목표.

    애니 그림체는 목이 길고 칼라에 가려 코~목 거리가 머리 크기를 과대 추정한다.
    그래서 귀(없으면 눈) 폭을 머리 폭 기준으로 쓰고, 그것도 없을 때만 코~목을 쓴다.
    """
    nose = (pose["nose"][0] * W, pose["nose"][1] * H)
    neck_y = pose["neck"][1] * H
    if "r_ear" in pose and "l_ear" in pose:
        hw = abs(pose["l_ear"][0] - pose["r_ear"][0]) * W
    elif "r_eye" in pose and "l_eye" in pose:
        hw = abs(pose["l_eye"][0] - pose["r_eye"][0]) * W * 2.4
    else:
        hw = None
    if hw and src == "layout":
        # 검출 실패 폴백: 레이아웃 머리는 '제안'일 뿐, 실측상 실제 머리가 1.5배 안팎 크다.
        hw *= 1.5
    if hw:
        eye_y = min(pose[k][1] for k in ("r_eye", "l_eye", "nose") if k in pose) * H
        top, chin = eye_y - hw * 0.65, nose[1] + hw * 0.45
    else:
        head = neck_y - nose[1]
        top, chin = nose[1] - head, nose[1] + head * 0.6
        hw = head * 1.2
    xs = [pose[k][0] * W for k in ("r_ear", "l_ear", "r_eye", "l_eye", "nose") if k in pose]
    face = (min(min(xs), nose[0] - hw / 2) - 0.05 * W, top,
            max(max(xs), nose[0] + hw / 2) + 0.05 * W, chin)
    mouth = (nose[0], nose[1] + (chin - nose[1]) * 0.45)
    return {"face": face, "mouth": mouth, "cx": nose[0], "src": src,
            "points": [(x * W, y * H) for x, y in pose.values()]}


def head_from_rect(rect, src: str = "animeface") -> dict:
    """애니 얼굴 박스 → 머리 기하.

    실측(강부장 seed 1000): lbpcascade 박스는 위가 이미 정수리 근처, 아래는 턱보다 한참 밑,
    좌우는 머리보다 넓다. 그래서 위로는 약간만, 아래·옆은 줄여서 쓴다. 입≈0.65h.
    """
    x, y, w, h = [float(v) for v in rect]
    face = (x + 0.08 * w, y - 0.04 * h, x + 0.92 * w, y + 0.8 * h)
    return {"face": face, "mouth": (x + w / 2, y + 0.65 * h), "cx": x + w / 2, "src": src,
            "points": [(x, y), (x + w, y), (x, y + h), (x + w, y + h)]}


def word_wrap(draw, text: str, font, max_w: int) -> list:
    """어절 단위 줄바꿈. 한 어절이 한 줄보다 길 때만 글자 단위로 쪼갠다."""
    lines, cur = [], ""
    for word in text.split(" "):
        cand = (cur + " " + word).strip()
        if draw.textlength(cand, font=font) <= max_w:
            cur = cand
            continue
        if cur:
            lines.append(cur)
        cur = word
        if draw.textlength(cur, font=font) > max_w:
            parts = compose_strip.wrap(draw, cur, font, max_w)
            lines += parts[:-1]
            cur = parts[-1]
    if cur:
        lines.append(cur)
    return lines


# ── 생성 후 검출 ─────────────────────────────────────────────────────────

_DETECTOR = None
_ANIMEFACE = None
# 출처: https://github.com/nagadomi/lbpcascade_animeface (MIT). 가중치류라 git 제외 — 없으면 OpenPose 로 폴백.
ANIMEFACE_XML = ROOT / "webtoon" / "models" / "animeface" / "lbpcascade_animeface.xml"


def _detect_animeface(img: Image.Image, near: tuple):
    """nagadomi lbpcascade_animeface(MIT) → 화자 코 위치에 가장 가까운 얼굴 박스 또는 None.

    OpenCV 는 한글 경로를 못 열어서 XML 을 메모리로 읽는다.
    """
    global _ANIMEFACE
    import cv2
    import numpy as np
    if _ANIMEFACE is None:
        if not ANIMEFACE_XML.exists():
            return None
        fs = cv2.FileStorage(ANIMEFACE_XML.read_text(encoding="utf-8"),
                             cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
        c = cv2.CascadeClassifier()
        _ANIMEFACE = c if c.read(fs.getFirstTopLevelNode()) else False
    if not _ANIMEFACE:
        return None
    gray = cv2.equalizeHist(np.array(img.convert("L")))
    faces = _ANIMEFACE.detectMultiScale(gray, 1.05, 3, minSize=(img.width // 8, img.width // 8))
    if len(faces) == 0:
        return None
    return min(faces, key=lambda f: math.dist((f[0] + f[2] / 2, f[1] + f[3] / 2), near))


def _detect_openpose(img: Image.Image, near: tuple):
    """OpenPose → 화자 코에 가장 가까운 사람의 {이름: [x, y]}(비율) 또는 None."""
    global _DETECTOR
    import numpy as np
    if _DETECTOR is None:
        from controlnet_aux import OpenposeDetector
        _DETECTOR = OpenposeDetector.from_pretrained("lllyasviel/Annotators")
    best, best_d = None, 1e9
    for person in _DETECTOR.detect_poses(np.array(img.convert("RGB"))):
        pose = {KEYPOINTS[i]: [k.x, k.y] for i, k in enumerate(person.body.keypoints[:18])
                if k is not None and k.x >= 0 and k.y >= 0}
        if "nose" not in pose or "neck" not in pose:   # 얼굴 박스를 못 만든다
            continue
        d = math.dist((pose["nose"][0] * img.width, pose["nose"][1] * img.height), near)
        if d < best_d:
            best, best_d = pose, d
    return best


def detect_head(image_path: Path, layout_pose: dict) -> dict | None:
    """생성 이미지에서 화자 머리를 다시 찾는다. 애니 얼굴 검출 → OpenPose 순, 둘 다 실패면 None.

    애니 얼굴 검출을 먼저 쓰는 이유: 클로즈업·데포르메 컷에서 OpenPose 가 사람을 통째로
    놓치는 경우가 있고(실측: adapter 0.8 컷), 필요한 건 결국 '얼굴 박스' 자체라서.
    """
    img = Image.open(image_path)
    W, H = img.size
    near = (layout_pose["nose"][0] * W, layout_pose["nose"][1] * H)
    for name, fn in (("animeface", _detect_animeface), ("openpose", _detect_openpose)):
        try:
            hit = fn(img, near)
        except Exception as e:                      # 검출기 문제로 조판이 멈추면 안 된다
            print(f"DETECT_FAIL {name} {image_path.name}: {e}")
            continue
        if hit is not None:
            return head_from_rect(hit) if name == "animeface" else head_from_pose(hit, W, H, name)
    return None


# ── 3) 생성 ──────────────────────────────────────────────────────────────

def generate(cfg: dict, layout: dict, pose_img: Image.Image, scales: list,
             framing: str | None = None, factor: float = 1.0, tag: str = "") -> list:
    import torch
    from diffusers import (EulerAncestralDiscreteScheduler, StableDiffusionXLAdapterPipeline,
                           T2IAdapter)
    import generate as gen
    import build_episode

    ep = build_episode.load_episode(layout["episode"])
    if framing is not None:                       # 시험용: 에피소드 framing 을 대체
        ep["framing"] = framing
    panel = ep["panels"][layout["panel"] - 1]
    prompt = build_episode.panel_prompt(cfg, ep, panel)
    negative = cfg["negative"] + (", " + panel["negative_extra"] if panel.get("negative_extra") else "")
    print("PROMPT:", prompt)

    base = gen.load_pipeline(cfg, "sequential", defer_offload=True)
    adapter = T2IAdapter.from_pretrained(ADAPTER_REPO, torch_dtype=torch.float16)
    pipe = StableDiffusionXLAdapterPipeline(**base.components, adapter=adapter)
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)

    compel = gen.build_compel(pipe)
    cond, pooled, ncond, npooled = gen.encode(compel, prompt, negative)
    del compel
    pipe.text_encoder.to("cpu"); pipe.text_encoder_2.to("cpu")
    torch.cuda.empty_cache()
    gen._enable_offload(pipe, "sequential")

    s = cfg["sampling"]
    W, H = layout["canvas"]
    outs = []
    for scale in scales:
        g = torch.Generator(device="cuda").manual_seed(int(layout["seed"]))
        torch.cuda.reset_peak_memory_stats()
        t1 = time.perf_counter()
        img = pipe(prompt_embeds=cond, pooled_prompt_embeds=pooled,
                   negative_prompt_embeds=ncond, negative_pooled_prompt_embeds=npooled,
                   image=pose_img, adapter_conditioning_scale=scale,
                   adapter_conditioning_factor=factor,
                   width=W, height=H, num_inference_steps=s["steps"],
                   guidance_scale=s["cfg"], generator=g).images[0]
        dt = time.perf_counter() - t1
        peak = torch.cuda.max_memory_allocated() / 1024 ** 3
        if panel.get("mode") == "fact":
            from PIL import ImageEnhance
            img = ImageEnhance.Brightness(ImageEnhance.Color(img).enhance(0.35)).enhance(0.92)
        out = OUT_DIR / panel_name(scale, tag)
        from PIL import PngImagePlugin
        meta = PngImagePlugin.PngInfo()
        for k, v in {"prompt": prompt, "negative_prompt": negative, "seed": layout["seed"],
                     "adapter": ADAPTER_REPO, "adapter_scale": scale,
                     "adapter_factor": factor,
                     "layout": json.dumps(layout, ensure_ascii=False)}.items():
            meta.add_text(k, str(v))
        img.save(out, pnginfo=meta)
        print(f"GEN_SECONDS: {dt:.1f}  PEAK_VRAM_GB: {peak:.2f}  SAVED: {out}")
        outs.append(out)
    return outs


def generate_blocking(cfg: dict, layout: dict, block_img: Image.Image, strengths: list,
                      framing: str | None = None, tag: str = "") -> list:
    """덩어리 밑그림 img2img. strength 가 낮을수록 밑그림 구도에 충실, 높을수록 그림이 자유롭다.

    실제 디노이즈 스텝이 steps×strength 로 줄어 품질이 떨어지지 않게, 명목 스텝을
    steps/strength 로 늘려 실제 스텝 수를 기본값(28)에 맞춘다.
    """
    import torch
    from diffusers import EulerAncestralDiscreteScheduler, StableDiffusionXLImg2ImgPipeline
    import generate as gen
    import build_episode

    ep = build_episode.load_episode(layout["episode"])
    if framing is not None:
        ep["framing"] = framing
    panel = ep["panels"][layout["panel"] - 1]
    prompt = build_episode.panel_prompt(cfg, ep, panel)
    negative = cfg["negative"] + (", " + panel["negative_extra"] if panel.get("negative_extra") else "")
    print("PROMPT:", prompt)

    base = gen.load_pipeline(cfg, "sequential", defer_offload=True)
    pipe = StableDiffusionXLImg2ImgPipeline(**base.components)
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    compel = gen.build_compel(pipe)
    cond, pooled, ncond, npooled = gen.encode(compel, prompt, negative)
    del compel
    pipe.text_encoder.to("cpu"); pipe.text_encoder_2.to("cpu")
    torch.cuda.empty_cache()
    gen._enable_offload(pipe, "sequential")

    s = cfg["sampling"]
    outs = []
    for st in strengths:
        g = torch.Generator(device="cuda").manual_seed(int(layout["seed"]))
        torch.cuda.reset_peak_memory_stats()
        t1 = time.perf_counter()
        img = pipe(prompt_embeds=cond, pooled_prompt_embeds=pooled,
                   negative_prompt_embeds=ncond, negative_pooled_prompt_embeds=npooled,
                   image=block_img, strength=st,
                   num_inference_steps=round(s["steps"] / st),
                   guidance_scale=s["cfg"], generator=g).images[0]
        dt = time.perf_counter() - t1
        peak = torch.cuda.max_memory_allocated() / 1024 ** 3
        if panel.get("mode") == "fact":
            from PIL import ImageEnhance
            img = ImageEnhance.Brightness(ImageEnhance.Color(img).enhance(0.35)).enhance(0.92)
        out = OUT_DIR / blocking_name(st, tag)
        from PIL import PngImagePlugin
        meta = PngImagePlugin.PngInfo()
        for k, v in {"prompt": prompt, "negative_prompt": negative, "seed": layout["seed"],
                     "method": "blocking_img2img", "strength": st,
                     "layout": json.dumps(layout, ensure_ascii=False)}.items():
            meta.add_text(k, str(v))
        img.save(out, pnginfo=meta)
        print(f"GEN_SECONDS: {dt:.1f}  PEAK_VRAM_GB: {peak:.2f}  SAVED: {out}")
        outs.append(out)
    return outs


# ── 4) 말풍선 ────────────────────────────────────────────────────────────

def panel_name(scale: float, tag: str = "") -> str:
    return f"panel{'_' + tag if tag else ''}_adapter{scale:.2f}.png"


def blocking_name(strength: float, tag: str = "") -> str:
    return f"panel{'_' + tag if tag else ''}_block{strength:.2f}.png"


def place_bubble(layout: dict, draw: ImageDraw.ImageDraw, bubble: dict,
                 detected: dict | None = None) -> dict:
    """규칙 기반 배치. 반환: {box, tail, lines, font_size, face, overlap, head}.

    규칙: ① 예약 영역 안(캔버스 밖으로 밀지 않음) ② 화자 머리 쪽으로 치우침
         ③ 머리 박스와 겹치지 않게 — 안 되면 글자 폭을 넓히고, 그래도 안 되면 글씨를 줄인다
         ④ 꼬리는 화자 입 방향, 머리 박스 직전에서 멈춤.
    """
    W, H = layout["canvas"]
    zx1, zy1, zx2, zy2 = [v * (W if i % 2 == 0 else H) for i, v in enumerate(layout["bubble_zone"])]
    speaker = next(c for c in layout["characters"] if c["id"] == bubble["speaker"])
    head = (detected or {}).get(speaker["id"]) or head_from_pose(speaker["pose"], W, H, "layout")
    face = head["face"]
    margin, top = 12, max(zy1, 14)
    room = face[1] - margin - top                   # 머리 위에 풍선이 들어갈 높이

    # 타원에 내접하는 글상자는 타원의 1/√2 크기 → 타원을 글상자보다 넉넉히 키운다.
    pad_x, pad_y = 30, 18
    for size in (34, 31, 28, 26):                   # 큰 글씨 우선, 안 들어가면 줄인다
        font = compose_strip._font(size, bold=True)
        for ratio in (0.62, 0.72, 0.8):             # 같은 글씨면 넓게 써서 줄 수를 줄인다
            lines = word_wrap(draw, bubble["text"], font, int((zx2 - zx1) * ratio))
            lh = int(size * 1.35)
            tw = max(draw.textlength(l, font=font) for l in lines)
            bw = min(zx2 - zx1, tw * 1.3 + 2 * pad_x)
            bh = lh * len(lines) * 1.35 + 2 * pad_y
            if bh <= room:
                break
        if bh <= room:
            break

    cx = min(max(head["cx"], zx1 + bw / 2), zx2 - bw / 2)
    box = [cx - bw / 2, top, cx + bw / 2, top + bh]
    # 머리와 떨어져 있으면 머리 쪽으로 내려 붙인다(예약 영역 안에서만).
    drop = min(face[1] - margin - box[3], zy2 - box[3])
    if drop > 0:
        box[1] += drop; box[3] += drop
    overlap = box[3] > face[1] and box[0] < face[2] and box[2] > face[0]

    mouth = head["mouth"]
    base_pt = (cx + (mouth[0] - cx) * 0.25, box[3] - 6)
    # 머리 박스 직전에서 멈추되, 너무 짧거나 길지 않게.
    tip_y = min(max(face[1] - 10, base_pt[1] + 28), base_pt[1] + 110)
    t = (tip_y - base_pt[1]) / max(1, (mouth[1] - base_pt[1]))
    tip = (base_pt[0] + (mouth[0] - base_pt[0]) * t, tip_y)
    return {"box": box, "tail_base": base_pt, "tail_tip": tip, "lines": lines,
            "font_size": size, "line_h": lh, "pad": (pad_x, pad_y), "face": face,
            "overlap": overlap, "head": head}


def render_bubbles(layout: dict, image_path: Path, out_path: Path, debug: bool = False,
                   detected: dict | None = None) -> list:
    img = Image.open(image_path).convert("RGB")
    SS = 2                                            # 2배 그려서 줄이면 테두리가 매끈하다
    big = img.resize((img.width * SS, img.height * SS), Image.LANCZOS)
    d = ImageDraw.Draw(big)
    probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    placed = []
    for b in layout["bubbles"]:
        p = place_bubble(layout, probe, b, detected)
        placed.append(p)
        font = compose_strip._font(p["font_size"] * SS, bold=True)
        x1, y1, x2, y2 = [v * SS for v in p["box"]]
        (bx, by), (tx, ty) = p["tail_base"], p["tail_tip"]
        half = 22
        tail = [(bx * SS - half * SS, by * SS), (bx * SS + half * SS, by * SS), (tx * SS, ty * SS)]
        lw = 4 * SS
        d.polygon(tail, fill="white", outline="black")
        d.line([tail[0], tail[2], tail[1]], fill="black", width=lw)
        d.ellipse([x1, y1, x2, y2], fill="white", outline="black", width=lw)
        # 꼬리 뿌리를 풍선 안쪽으로 덮어 이음새를 지운다.
        d.polygon([(tail[0][0] + lw, tail[0][1] - lw * 2), (tail[1][0] - lw, tail[1][1] - lw * 2),
                   ((tail[0][0] + tail[1][0]) / 2, tail[0][1] + lw)], fill="white")
        px, py = p["pad"]
        ty0 = y1 + (y2 - y1 - p["line_h"] * SS * len(p["lines"])) / 2
        for i, line in enumerate(p["lines"]):
            w = d.textlength(line, font=font)
            d.text(((x1 + x2) / 2 - w / 2, ty0 + i * p["line_h"] * SS), line, font=font, fill="black")
        if debug:
            fx1, fy1, fx2, fy2 = [v * SS for v in p["face"]]
            d.rectangle([fx1, fy1, fx2, fy2], outline=(255, 0, 0), width=3 * SS)
            z = layout["bubble_zone"]; W, H = layout["canvas"]
            d.rectangle([z[0] * W * SS, z[1] * H * SS, z[2] * W * SS, z[3] * H * SS],
                        outline=(0, 120, 255), width=3 * SS)
            for x, y in p["head"]["points"]:        # 배치에 실제로 쓴 검출 점
                r = 6 * SS
                d.ellipse([x * SS - r, y * SS - r, x * SS + r, y * SS + r], fill=(0, 200, 0))
            mx, my = p["head"]["mouth"]
            d.ellipse([mx * SS - 8 * SS, my * SS - 8 * SS, mx * SS + 8 * SS, my * SS + 8 * SS],
                      fill=(255, 0, 255))
            d.text((10 * SS, (H - 50) * SS), f"head: {p['head']['src']}", font=font, fill=(255, 0, 0))
    big.resize(img.size, Image.LANCZOS).save(out_path)
    return placed


def contact_sheet(paths: list, labels: list, out_path: Path) -> None:
    ims = [Image.open(p).convert("RGB") for p in paths]
    w, h = ims[0].size
    sheet = Image.new("RGB", (w * len(ims) + 20 * (len(ims) - 1), h + 60), "white")
    d = ImageDraw.Draw(sheet)
    font = compose_strip._font(32, bold=True)
    for i, (im, lab) in enumerate(zip(ims, labels)):
        x = i * (w + 20)
        sheet.paste(im, (x, 60))
        d.text((x + 10, 12), lab, font=font, fill="black")
    sheet.save(out_path)


def bubble_one(layout: dict, o: Path, no_detect: bool = False) -> Path:
    """생성 컷 1장 → 머리 검출 → 말풍선(+디버그) 조판. 반환: 풍선 컷 경로."""
    f = o.with_name(o.stem + "_bubble.png")
    detected = {}
    if not no_detect:
        for ch in layout["characters"]:
            hd = detect_head(o, ch["pose"])
            print(f"DETECT {o.name} {ch['id']}: "
                  + (f"{hd['src']} face={[round(v) for v in hd['face']]}" if hd
                     else "FAIL -> 레이아웃 포즈 폴백"))
            if hd:
                detected[ch["id"]] = hd
    placed = render_bubbles(layout, o, f, detected=detected)
    render_bubbles(layout, o, o.with_name(o.stem + "_debug.png"), debug=True, detected=detected)
    for p in placed:
        print(f"BUBBLE {f.name}: box={[round(v) for v in p['box']]} font={p['font_size']} "
              f"overlap_face={p['overlap']}")
    return f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", default="kang_test")
    ap.add_argument("--scales", default="0,0.8", help="adapter_conditioning_scale 목록(0=기존 방식)")
    ap.add_argument("--only-bubble", action="store_true")
    ap.add_argument("--framing", default=None, help="에피소드 framing 대체(시험용, 밑그림 추종도)")
    ap.add_argument("--factor", type=float, default=0.5,
                    help="adapter_conditioning_factor: 초반 이 비율의 스텝에만 어댑터 적용"
                         " (0.5 = 2026-10-14 비교 최선, 화풍 깨끗·미소 유지)")
    ap.add_argument("--tag", default="", help="출력 파일 접두 태그(실험 구분)")
    ap.add_argument("--no-detect", action="store_true", help="검출 없이 레이아웃 포즈로 배치")
    ap.add_argument("--blocking", default=None,
                    help="덩어리 밑그림 img2img strength 목록(예: 0.75,0.85,0.92). 지정 시 어댑터 대신 이 방식")
    args = ap.parse_args()

    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    layout = json.loads((LAYOUTS_DIR / f"{args.layout}.json").read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scales = [float(x) for x in args.scales.split(",")]

    pose_img = draw_pose(layout)
    pose_path = OUT_DIR / "pose_sketch.png"
    pose_img.save(pose_path)

    if args.blocking:
        strengths = [float(x) for x in args.blocking.split(",")]
        block_img = draw_blocking(layout)
        sketch_path = OUT_DIR / "blocking_sketch.png"
        block_img.save(sketch_path)
        if args.only_bubble:
            outs = [OUT_DIR / blocking_name(st, args.tag) for st in strengths]
        else:
            t0 = time.perf_counter()
            outs = generate_blocking(cfg, layout, block_img, strengths, args.framing, args.tag)
            print(f"TOTAL_SECONDS: {time.perf_counter() - t0:.1f}")
        finals = [bubble_one(layout, o, args.no_detect) for o in outs]
        cmp = OUT_DIR / f"compare_block{'_' + args.tag if args.tag else ''}.png"
        contact_sheet([sketch_path] + finals,
                      ["덩어리 밑그림"] + [f"img2img strength {st}" for st in strengths], cmp)
        print(f"COMPARE: {cmp}")
        return

    if args.only_bubble:
        outs = [OUT_DIR / panel_name(s, args.tag) for s in scales]
    else:
        t0 = time.perf_counter()
        outs = generate(cfg, layout, pose_img, scales, args.framing, args.factor, args.tag)
        print(f"TOTAL_SECONDS: {time.perf_counter() - t0:.1f}")

    finals = [bubble_one(layout, o, args.no_detect) for o in outs]

    sfx = f" f{args.factor}" if args.factor != 1.0 else ""
    if scales[0] == 0:
        labels = ["기존(adapter 0)", "밑그림(포즈)"] + [f"adapter {s}{sfx}" for s in scales[1:]]
        items = [finals[0], pose_path] + finals[1:]
    else:
        labels = ["밑그림(포즈)"] + [f"adapter {s}{sfx}" for s in scales]
        items = [pose_path] + finals
    cmp = OUT_DIR / f"compare{'_' + args.tag if args.tag else ''}.png"
    contact_sheet(items, labels, cmp)
    print(f"COMPARE: {cmp}")


if __name__ == "__main__":
    main()
