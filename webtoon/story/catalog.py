# -*- coding: utf-8 -*-
"""
컷 카탈로그 — 스토리 AI 가 그림을 '고르기만' 하게 하는 검증된 컷 목록.

왜 고르기인가
-------------
영어 장면·표정 태그를 AI 가 새로 쓰면 얼굴·화풍이 흔들린다는 것이 실측으로 확인됐다
(liveliness_plan: 시선·고개·표정 단어만 바꿔도 다른 사람이 됨). 그래서 확정 5편의 컷
(포즈·소품·표정·네거티브·배경·시드)을 그대로 재료로 쓰고, AI 는 한국어 설명을 보고 고른다.

변형은 한 가지만 허용한다: 한 손 소품(컵·캔·휴대폰·리모컨)을 같은 포즈에서 다른 한 손 소품으로
바꾸기. 팔 위치가 같아 밑그림이 거의 같으므로 얼굴이 유지된다(10-19 시험: 소품 교체는 안전).
"""
import copy
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
WEBTOON = os.path.dirname(HERE)

# 한 손 소품 → (장면 태그, 한국어 설명, 같이 쓰면 안 되는 네거티브 단어)
ONE_HAND_PROPS = {
    "cup": ("holding one (paper coffee cup)1.3 with one hand at chest level, cup clearly visible",
            "종이컵(커피·음료)", ["cup", "glass", "drink"]),
    "can": ("holding one (tall blue energy drink can)1.3 with one hand, showing it",
            "음료 캔", ["can"]),
    "phone": ("holding a (black smartphone)1.3 with one hand near the chest, phone clearly visible",
              "스마트폰", ["phone", "smartphone"]),
    "remote": ("holding a small (white remote controller)1.3 in one hand near the chest",
               "리모컨(가전·전기장판 조작)", ["remote", "button"]),
}

# 확정 컷의 한국어 설명(스토리 AI 가 읽는 메뉴). 키 = <에피소드>_p<번호>
SHOT_DESC = {
    "kang_glucose_p1": "커피 컵 들고 엄지척, 활짝 웃음(신남·자신만만)",
    "kang_glucose_p2": "쿠키 들고 뒷머리 긁적, 머쓱한 미소(핑계·합리화)",
    "kang_glucose_p3": "종이(검진표·서류)를 두 손으로 들고 걱정하는 얼굴(깨달음·불안)",
    "cha_caffeine_p1": "에너지드링크 캔 들고 의기양양(호기·자신감)",
    "cha_caffeine_p2": "스마트폰 들고 느긋한 미소(딴짓·미루기)",
    "cha_caffeine_p3": "한 손을 가슴에 얹고 지친 얼굴(두근거림·피로)",
    "myung_supplement_p1": "영양제 가득한 쇼핑백을 두 손으로 들고 신남(과잉 구매)",
    "myung_supplement_p2": "스마트폰 들고 들뜬 얼굴(정보 맹신·공유)",
    "myung_supplement_p3": "손끝으로 관자놀이 짚고 두통 표정(부작용·몸의 신호)",
    "han_burnout_p1": "스마트폰 보며 바쁜 표정(일정에 쫓김)",
    "han_burnout_p2": "커피 컵 들고 애써 웃음(괜찮은 척)",
    "han_burnout_p3": "한 손을 가슴에 얹고 지친 얼굴(소진·불안)",
    "malnyeon_heat_p1": "찜질 쿠션을 가슴에 꼭 안고 흐뭇(애착·만족)",
    "malnyeon_heat_p2": "리모컨 들고 고집스러운 미소(아끼려는 고집)",
    "malnyeon_heat_p3": "한 손을 가슴에 얹고 걱정스러운 얼굴(이상 신호 발견)",
}


def _load(kind, name):
    with open(os.path.join(WEBTOON, kind, f"{name}.json"), encoding="utf-8") as f:
        return json.load(f)


def _cfg():
    with open(os.path.join(HERE, "story_config.json"), encoding="utf-8") as f:
        return json.load(f)


def build():
    """lead → {"base": 에피소드 id, "seed", "shots": [shot...], "narrator": shot}"""
    cat = {}
    for ep_id in _cfg()["confirmed_episodes"]:
        ep = _load("episodes", ep_id)
        lay = _load("layouts", ep_id)
        lead = ep["lead"]
        entry = cat.setdefault(lead, {"base": ep_id, "seed": ep.get("seed", 1000),
                                      "framing": ep.get("framing"), "shots": []})
        for i, panel in enumerate(ep["panels"], start=1):
            lp = next(x for x in lay["panels"] if x["panel"] == i)
            shot = {"id": f"{ep_id}_p{i}", "mode": panel["mode"], "panel": copy.deepcopy(panel),
                    "layout": copy.deepcopy(lp), "desc": SHOT_DESC.get(f"{ep_id}_p{i}", panel["scene"][:40])}
            if panel["character"] == "oh_pharmacist":
                entry["narrator"] = shot
                continue
            entry["shots"].append(shot)
            # 한 손 소품 교체 변형
            prop = (lp["characters"][0].get("prop") or {})
            if prop.get("kind") in ONE_HAND_PROPS and prop.get("hand") in ("r", "l"):
                for kind, (scene, ko, _neg) in ONE_HAND_PROPS.items():
                    if kind == prop["kind"]:
                        continue
                    v = copy.deepcopy(shot)
                    v["id"] = f"{shot['id']}_{kind}"
                    v["desc"] = f"{ko} 들고 — 표정·자세는 '{shot['desc']}'와 같음"
                    v["panel"]["scene"] = _swap_scene(shot["panel"]["scene"], prop["kind"], scene)
                    v["panel"]["negative_extra"] = _strip_neg(v["panel"].get("negative_extra", ""),
                                                             ONE_HAND_PROPS[kind][2])
                    v["layout"]["characters"][0]["prop"] = {"kind": kind, "hand": prop["hand"]}
                    entry["shots"].append(v)
    return cat


def _swap_scene(scene, old_kind, new_phrase):
    """원래 장면에서 옛 소품 문구만 빼고 새 소품 문구를 앞에 붙인다(몸짓 문구는 유지)."""
    old_words = ONE_HAND_PROPS[old_kind][2]
    rest = [t.strip() for t in scene.split(", ")
            if t.strip() and not any(w in t.lower() for w in old_words)]
    return ", ".join([new_phrase] + rest)


def _strip_neg(neg, words):
    """새 소품을 막는 네거티브 단어(예: 컵으로 바꿨는데 'cup' 금지)를 뺀다."""
    keep = []
    for t in [x.strip() for x in neg.split(",") if x.strip()]:
        if any(w in t.lower() for w in words):
            continue
        keep.append(t)
    return ", ".join(keep)


def menu(lead_entry):
    """LLM 에 보여줄 메뉴 텍스트."""
    lines = []
    for s in lead_entry["shots"]:
        tag = "개그 컷용" if s["mode"] == "gag" else "반전(팩트) 컷용"
        lines.append(f"- {s['id']}: [{tag}] {s['desc']}")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    c = build()
    for lead, e in c.items():
        print(lead, e["base"], len(e["shots"]), "narrator" in e)
        print(menu(e))
