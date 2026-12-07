"""캐릭터 LoRA 학습 데이터셋 도구 (강부장·오약사).

원칙(memory: character-lora-plan, consistency-recipe):
- 확정 시드 고정(강부장 2000, 오약사 3000) + 머리 위치·크기 고정 → 얼굴이 같은 사람으로 유지된다.
- 다양성은 '바뀌어도 되는 것'으로만 준다: 표정(눈썹·눈꺼풀·입), 팔 동작, 소품, 배경.
  같은 포즈만 모으면 그 포즈에 과적합되므로 포즈×표정을 섞는다.
- 사람 눈 검수(REVIEW_CHECKLIST.md) 통과분만 dataset/ 에 넣는다.

사용:
  py -3.12 webtoon/gen/lora_dataset.py spec --char kang      # episodes/layouts lora_kang.json 생성
  py -3.12 webtoon/gen/build_episode.py --episode lora_kang --layout lora_kang \
      --user lora-kang --date 2026-11-19 --no-user-update --no-compose
  py -3.12 webtoon/gen/lora_dataset.py sheet --char kang --date 2026-11-19     # 번호 붙은 검수 시트
  py -3.12 webtoon/gen/lora_dataset.py collect --char kang --date 2026-11-19 --drop 3,7
      # → dataset/kang/ 에 원본(단색 배경) + 배경 합성본 + 캡션 .txt
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "webtoon"
APP_COMICS = ROOT.parent / "health_webtoon_app" / "data" / "comics"
DATASET = WEB / "dataset"
CONFIG = WEB / "prompts" / "style.json"

FRAMING = ("upper body shot, facing viewer, centered, (plain beige background)1.4, "
           "(light beige background)1.3, simple background")
CLOSEUP_FRAMING = ("bust shot, close-up of upper chest and face, facing viewer, centered, "
                   "(plain beige background)1.4, (light beige background)1.3, simple background")

# 머리 고정 기본 포즈(확정 에피소드 공통: nose 0.44, 귀폭 0.16)
HEAD = {"nose": [0.50, 0.44], "neck": [0.50, 0.56],
        "r_eye": [0.465, 0.42], "l_eye": [0.535, 0.42],
        "r_ear": [0.42, 0.44], "l_ear": [0.58, 0.44],
        "r_hip": [0.39, 1.0], "l_hip": [0.61, 1.0]}
SHOULDERS = {"r_shoulder": [0.31, 0.585], "l_shoulder": [0.69, 0.585]}

# 캐릭터별 설정. trigger = LoRA 트리거 단어, keep = 캡션에서 빼는(트리거로 흡수할) 고정 외모.
CHARS = {
    "kang": {
        "id": "kang_manager", "seed": 2000, "trigger": "kangbujang",
        "base_tags": "1man, solo, korean middle-aged man",
        "backgrounds": ["office", "han_kitchen", "myung_living"],
        "negative_extra": (
            "brown hair, light brown hair, grey hair, gaunt face, thin face, angry expression, scowl, "
            "green background, mint background, blue background, white background, colored background, "
            "gradient background, text, letters, logo, printed text, label text, english text, korean text, "
            "child, boy, shota, young face, boyish face, school student, schoolboy, big round eyes, moe face, "
            "baby face, chubby cheeks, hand covering mouth, object covering face, closed eyes, eyes closed"),
        # (이름, 영어 장면, 캡션 태그, 팔 포즈, 소품)
        "poses": [
            ("cup_thumb", "holding one paper coffee cup with one hand, (giving a thumbs up with the other hand)1.2",
             "holding coffee cup, thumbs up",
             {"r_elbow": [0.22, 0.79], "r_wrist": [0.30, 0.64], "l_elbow": [0.80, 0.77], "l_wrist": [0.70, 0.68]},
             {"kind": "cup", "hand": "r"}),
            ("cookie_scratch", "holding up one (round chocolate chip cookie)1.3 near the chest, "
             "(scratching the back of his head with the other hand)1.2",
             "holding cookie, scratching head",
             {"r_elbow": [0.25, 0.78], "r_wrist": [0.40, 0.62], "l_elbow": [0.81, 0.47], "l_wrist": [0.62, 0.37]},
             {"kind": "cookie", "hand": "r"}),
            ("paper", "holding up a sheet of white paper with both hands at chest level",
             "holding paper",
             {"r_elbow": [0.23, 0.82], "r_wrist": [0.36, 0.80], "l_elbow": [0.77, 0.82], "l_wrist": [0.64, 0.80]},
             {"kind": "paper", "hand": "both"}),
            ("arms_down", "arms relaxed at sides, empty hands",
             "arms at sides",
             {"r_elbow": [0.25, 0.80], "r_wrist": [0.24, 0.98], "l_elbow": [0.75, 0.80], "l_wrist": [0.76, 0.98]},
             None),
            ("hand_chest", "(one hand resting on his own chest)1.3, other arm down, empty hands",
             "hand on chest",
             {"r_elbow": [0.26, 0.80], "r_wrist": [0.44, 0.68], "l_elbow": [0.75, 0.80], "l_wrist": [0.76, 0.98]},
             None),
            ("phone", "holding a (black smartphone)1.2 in one hand at chest level, looking at viewer",
             "holding smartphone",
             {"r_elbow": [0.24, 0.80], "r_wrist": [0.36, 0.68], "l_elbow": [0.75, 0.80], "l_wrist": [0.76, 0.98]},
             {"kind": "phone", "hand": "r"}),
        ],
    },
    "oh": {
        "id": "oh_pharmacist", "seed": 3000, "trigger": "ohyaksa",
        "base_tags": "1woman, solo, korean middle-aged woman",
        "backgrounds": ["pharmacy", "office", "myung_living"],
        "negative_extra": (
            "young woman, young girl, teenage face, hand near face, touching glasses, pointing finger, "
            "floating glasses, no glasses, green background, mint background, blue background, white background, "
            "colored background, gradient background, text, letters, logo, printed text, label text, english text, "
            "korean text, package text, huge glasses, oversized glasses, thick frame glasses, goggles, angry, "
            "glaring, scowl, kimono, hanbok, japanese clothes, bathrobe, wrap collar, red nose, orange nose, "
            "nose ornament, clown nose, opaque lenses, white lenses, blank lenses, reflective lenses, lens glare, "
            "sunglasses, sweater, v-neck sweater, knit sweater, cardigan, collarless coat, closed eyes"),
        "poses": [
            ("bag_counter", "standing behind a pharmacy counter, holding a plain medicine paper bag with both hands on the counter",
             "behind counter, holding medicine bag",
             {"r_elbow": [0.27, 0.74], "r_wrist": [0.42, 0.80], "l_elbow": [0.73, 0.74], "l_wrist": [0.58, 0.80]},
             {"kind": "bag", "hand": "both", "on_set": True}),
            ("hands_counter", "standing behind a pharmacy counter, both empty hands resting on the counter",
             "behind counter, hands on counter",
             {"r_elbow": [0.25, 0.75], "r_wrist": [0.38, 0.82], "l_elbow": [0.75, 0.75], "l_wrist": [0.62, 0.82]},
             None),
            ("paper", "holding up a sheet of white paper prescription with both hands at chest level",
             "holding paper",
             {"r_elbow": [0.23, 0.82], "r_wrist": [0.36, 0.80], "l_elbow": [0.77, 0.82], "l_wrist": [0.64, 0.80]},
             {"kind": "paper", "hand": "both"}),
            ("arms_down", "arms relaxed at sides, empty hands",
             "arms at sides",
             {"r_elbow": [0.25, 0.80], "r_wrist": [0.24, 0.98], "l_elbow": [0.75, 0.80], "l_wrist": [0.76, 0.98]},
             None),
            ("hand_chest", "(one hand resting on her own chest)1.3, other arm down, empty hands",
             "hand on chest",
             {"r_elbow": [0.26, 0.80], "r_wrist": [0.44, 0.68], "l_elbow": [0.75, 0.80], "l_wrist": [0.76, 0.98]},
             None),
        ],
    },
}

# 표정: 근육 문법(눈썹 → 눈 → 입)만. 화풍 끌림 단어(sparkling eyes 등) 금지.
EXPRESSIONS = [
    ("grin", "big cheerful open-mouth grin, happy eyes, (eyes open)1.2, visible pupils", "smile, open mouth"),
    ("smile", "(gentle warm smile)1.2, calm kind eyes, relaxed eyebrows, mouth closed", "smile, closed mouth"),
    ("neutral", "calm neutral face, relaxed eyebrows, (eyes open)1.3, visible pupils, (mouth closed)1.2, no smile",
     "neutral expression"),
    ("worried", "worried face, (inner eyebrows raised)1.2, slightly tense eyelids, (lips slightly pressed)1.2, "
     "(eyes open)1.3, visible pupils, no smile", "worried"),
    ("surprised", "mildly surprised face, eyebrows raised, (eyes open wide)1.1, visible pupils, small open mouth",
     "surprised"),
]
# 포즈별로 쓸 표정(전 조합은 너무 많음 → 포즈마다 3개, 표정이 고르게 돌도록)
EXPR_ROT = [(0, 1, 3), (0, 2, 4), (1, 3, 4), (1, 2, 3), (2, 3, 0), (4, 1, 2)]


def plan(char: str) -> list:
    """[(slot, pose_name, expr_name, closeup)] — 패널 순서."""
    c = CHARS[char]
    items = []
    for pi, pose in enumerate(c["poses"]):
        for ei in EXPR_ROT[pi % len(EXPR_ROT)]:
            items.append((pose, EXPRESSIONS[ei], False))
    # 클로즈업 3장(머리 1.3배) — 시드 고정이라도 얼굴이 흔들릴 수 있어 검수에서 걸러낸다
    for ei in (1, 2, 3):
        items.append((c["poses"][-2 if char == "oh" else 3], EXPRESSIONS[ei], True))
    if char == "oh":
        items += oh_extra(c)
    return items


# 오약사 2차(12-06): 1차 18장 중 8장만 통과 — 통과한 자세(서류·팔 내림·클로즈업)에 남은 표정을 채우고,
# 손이 얼굴에서 먼 새 자세 2개(약봉투를 가슴 앞에·두 손 모으기)를 더한다. 번호 19~30(1차 번호 유지).
OH_EXTRA_POSES = {
    "bag_hold": ("bag_hold", "holding a plain medicine paper bag with both hands at chest level",
                 "holding medicine bag",
                 {"r_elbow": [0.27, 0.76], "r_wrist": [0.42, 0.78], "l_elbow": [0.73, 0.76], "l_wrist": [0.58, 0.78]},
                 {"kind": "bag", "hand": "both"}),
    "hands_clasped": ("hands_clasped", "both hands clasped together in front of her waist, empty hands",
                      "hands clasped",
                      {"r_elbow": [0.27, 0.79], "r_wrist": [0.47, 0.88], "l_elbow": [0.73, 0.79], "l_wrist": [0.53, 0.88]},
                      None),
}


def oh_extra(c) -> list:
    by = {p[0]: p for p in c["poses"]}
    E = {e[0]: e for e in EXPRESSIONS}
    out = [(by["paper"], E["grin"], False), (by["paper"], E["neutral"], False),
           (by["arms_down"], E["grin"], False), (by["arms_down"], E["surprised"], False),
           (by["arms_down"], E["grin"], True), (by["arms_down"], E["surprised"], True)]
    for name, exprs in (("bag_hold", ("smile", "neutral", "grin")),
                        ("hands_clasped", ("smile", "neutral", "surprised"))):
        out += [(OH_EXTRA_POSES[name], E[x], False) for x in exprs]
    return out


def _scale_pose(pose: dict, k: float, cx=0.5, cy=0.44) -> dict:
    return {n: [round(cx + (x - cx) * k, 3), round(cy + (y - cy) * k, 3)] for n, (x, y) in pose.items()}


def cmd_spec(char: str) -> None:
    c = CHARS[char]
    ep_panels, lay_panels = [], []
    for i, (pose, expr, close) in enumerate(plan(char), start=1):
        pname, scene, _, arms, prop = pose
        if close:   # 클로즈업은 손이 화면 밖 → 소품·카운터 없이
            scene, prop = "arms relaxed, empty hands", None
        p = {"character": c["id"], "speaker": char, "mode": "gag",
             "expression": expr[1], "scene": scene,
             "negative_extra": c["negative_extra"], "caption": f"D{i:02d}"}
        if close:
            p["framing"] = CLOSEUP_FRAMING   # build_episode: 컷별 framing 이 에피소드 framing 보다 우선
        ep_panels.append(p)
        full = {**HEAD, **SHOULDERS, **arms}
        if close:
            full = _scale_pose(full, 1.3)
        ch = {"id": c["id"], "pose": full}
        if prop:
            ch["prop"] = prop
        lp = {"panel": i, "characters": [ch], "bubble_zone": [0.04, 0.03, 0.96, 0.27]}
        if prop and prop.get("on_set"):
            lp["set"] = [{"kind": "counter", "box": [0.0, 0.81, 1.0, 1.0]}]
        lay_panels.append(lp)
    eid = f"lora_{char}"
    ep = {"id": eid, "topic": "LoRA 데이터셋", "title": f"{c['id']} 데이터셋", "lead": None,
          "knowledge": "", "fear_text": "", "action_plan": [],
          "_note": "캐릭터 LoRA 학습용(앱 에피소드 아님). gen/lora_dataset.py spec 으로 생성.",
          "framing": FRAMING, "seed": c["seed"], "panels": ep_panels}
    lay = {"_note": "lora_dataset.py 생성 — 머리 고정, 팔·소품만 변화", "episode": eid,
           "canvas": [832, 1216], "strength": 0.85, "panels": lay_panels}
    (WEB / "episodes" / f"{eid}.json").write_text(json.dumps(ep, ensure_ascii=False, indent=2), encoding="utf-8")
    (WEB / "layouts" / f"{eid}.json").write_text(json.dumps(lay, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"SPEC: {eid} panels={len(ep_panels)} seed={c['seed']}")


def _src(char: str, day: str, i: int) -> Path:
    return APP_COMICS / f"lora-{char}" / f"{day}_v0_{i}.png"


def cmd_sheet(char: str, day: str) -> None:
    items = plan(char)
    thumbs = []
    for i, (pose, expr, close) in enumerate(items, start=1):
        p = _src(char, day, i)
        if not p.exists():
            continue
        im = Image.open(p).convert("RGB").resize((277, 405), Image.LANCZOS)
        d = ImageDraw.Draw(im)
        try:
            f = ImageFont.truetype("malgun.ttf", 22)
        except OSError:
            f = ImageFont.load_default()
        d.rectangle([0, 0, 277, 30], fill=(255, 255, 255))
        d.text((6, 3), f"{i:02d} {pose[0]}/{expr[0]}{' CU' if close else ''}", fill=(0, 0, 0), font=f)
        thumbs.append(im)
    cols = 6
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (277 * cols, 405 * rows), (255, 255, 255))
    for k, im in enumerate(thumbs):
        sheet.paste(im, ((k % cols) * 277, (k // cols) * 405))
    out = WEB / "out" / "episodes" / f"lora_{char}" / "dataset_sheet.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(f"SHEET: {out} ({len(thumbs)}장)")


def caption(char: str, pose, expr, close: bool, bg: str | None) -> str:
    c = CHARS[char]
    parts = [c["trigger"], c["base_tags"], expr[2], pose[2] if not close else "empty hands",
             "close-up" if close else "upper body", "facing viewer",
             f"{bg.replace('_', ' ')} background" if bg else "simple background, beige background"]
    return ", ".join(parts)


def cmd_collect(char: str, day: str, drop: set) -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    import compose_background as cb
    cfg = json.loads(CONFIG.read_text(encoding="utf-8")).get("background_compose", {})
    c = CHARS[char]
    out = DATASET / char
    if out.exists():
        bk = DATASET / f"_backup_{char}"
        if bk.exists():
            shutil.rmtree(bk)
        out.rename(bk)
        print(f"BACKUP: 기존 데이터셋 → {bk}")
    out.mkdir(parents=True)
    n = 0
    for i, (pose, expr, close) in enumerate(plan(char), start=1):
        src = _src(char, day, i)
        if i in drop or not src.exists():
            continue
        stem = f"{char}_{i:02d}"
        shutil.copyfile(src, out / f"{stem}.png")
        (out / f"{stem}.txt").write_text(caption(char, pose, expr, close, None), encoding="utf-8")
        n += 1
        # 배경 합성본 1장(배경을 돌려가며) — LoRA 가 단색 베이지 배경을 캐릭터 일부로 외우지 않게
        if not close:
            bg_name = c["backgrounds"][i % len(c["backgrounds"])]
            try:
                img = cb.compose(src, cb.selected_background(bg_name), cfg)
                img.save(out / f"{stem}_bg.png")
                (out / f"{stem}_bg.txt").write_text(caption(char, pose, expr, close, bg_name), encoding="utf-8")
                n += 1
            except Exception as e:  # noqa: BLE001  배경 합성 실패는 원본만 쓴다
                print(f"BG_FAIL {stem}: {e}")
    print(f"COLLECTED: {out} {n}장(캡션 포함)")
    # Colab 업로드용 zip(노트북 webtoon/lora/train_character_lora_colab.ipynb 가 읽음)
    z = shutil.make_archive(str(DATASET / f"dataset_{char}"), "zip", out)
    print(f"ZIP: {z}  → Google Drive MyDrive/omni_lora/ 에 올리기")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["spec", "sheet", "collect"])
    ap.add_argument("--char", required=True, choices=list(CHARS))
    ap.add_argument("--date", default=None)
    ap.add_argument("--drop", default="", help="검수 탈락 번호(예: 3,7)")
    a = ap.parse_args()
    if a.cmd == "spec":
        cmd_spec(a.char)
    elif a.cmd == "sheet":
        cmd_sheet(a.char, a.date)
    else:
        cmd_collect(a.char, a.date, {int(x) for x in a.drop.split(",") if x})


if __name__ == "__main__":
    main()
