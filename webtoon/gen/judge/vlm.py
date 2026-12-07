# -*- coding: utf-8 -*-
"""
2심 — 로컬 VLM(Qwen3-VL, story/llm.py 공용) 체크리스트 판독. 유료 API 를 쓰지 않는다.

기준 컷(확정본 원본)과 후보를 함께 보여주고, REVIEW_CHECKLIST.md 의 '치명' 항목만 묻는다.
'예쁜가'는 묻지 않는다 — 취향은 사람이 정하고, 2심은 명백한 결함만 거른다.
작은 모델은 관대하게 답하는 경향이 있어 항목을 예/아니오 질문으로 쪼갰다.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "story"))

ANCHORS = {
    "kang_manager": "아주 짧은 검은 머리, 굵은 눈썹, 흰 와이셔츠, 빨간 줄무늬 넥타이",
    "oh_pharmacist": "투명한 안경(알이 하얗게 막히지 않음), 갈색으로 올려 묶은 머리, 흰 가운, 분홍 이너",
    "myung_aunt": "분홍 챙모자(바이저), 마젠타 점퍼, 짧은 파마머리",
    "cha_youth": "회색 후드티, 부스스한 검은 머리",
    "han_caregiver": "베이지 카디건, 낮게 묶은 갈색 머리",
    "malnyeon_grandma": "회색 파마머리, 꽃무늬 블라우스, 안경",
}

QUESTION = """첫 번째 그림은 이 캐릭터의 확정된 기준 그림이고, 두 번째 그림이 검사할 후보다.
캐릭터의 고정 특징: {anchors}
의도한 표정: {intent}

두 번째 그림에 대해 아래 질문에 '예/아니오'로 엄격하게 답하라. 애매하면 결함이 있는 쪽으로 답한다.
1. same_person: 기준 그림과 같은 사람으로 보이는가(얼굴형·머리 모양·고정 특징이 같은가)?
2. human_ok: 팔·손·손가락·목·어깨가 정상적인 사람 형태인가(여분 팔다리·뭉개진 손 없음)?
3. eyes_ok: 두 눈에 눈동자가 보이고 같은 방향을 보는가(웃어서 감은 ^^ 눈은 정상)?
4. style_ok: 기준 그림과 같은 플랫 웹툰 화풍인가(광택·반실사·3D 아님)?
5. clean_ok: 그림 안에 글자·말풍선·여러 컷 분할이 없는가?
6. expression_ok: 의도한 표정으로 읽히는가?

JSON 하나로만 답하라:
{{"same_person": "예|아니오", "human_ok": "예|아니오", "eyes_ok": "예|아니오",
  "style_ok": "예|아니오", "clean_ok": "예|아니오", "expression_ok": "예|아니오",
  "worst": "가장 심각한 문제 한 줄(없으면 없음)"}}"""

AXES = ["same_person", "human_ok", "eyes_ok", "style_ok", "clean_ok", "expression_ok"]
# eyes_ok 는 참고만: 12-06 실측(사람 판정 오약사 10장)에서 좋은 컷 4장 모두에 '눈동자 없음'을 냈다(안경·^^ 눈 오판).
# 나쁜 컷 6장은 전부 same_person 에서 걸렸다 → 그것이 실제 판별 신호.
FATAL = ["same_person", "human_ok", "style_ok", "clean_ok"]


def _yes(v):
    return str(v).strip().startswith(("예", "yes", "Yes", "true", "True"))


def review(image_path, reference_path, character, intent="자연스러운 표정"):
    """→ {"status": "ok", "verdict": "pass|fail", "failed": [...], "worst": str} 또는 status=error."""
    try:
        import llm
        q = QUESTION.format(anchors=ANCHORS.get(character, "기준 그림의 외형"), intent=intent)
        imgs = [reference_path, image_path] if reference_path else [image_path]
        r = llm.chat_json([{"role": "user", "content": q}], images=imgs, temperature=0.0,
                          max_new_tokens=220)
        if not r:
            return {"status": "error", "reason": "VLM 응답 형식 오류"}
        failed = [k for k in AXES if not _yes(r.get(k, "아니오"))]
        fatal = [k for k in failed if k in FATAL]
        return {"status": "ok", "verdict": "fail" if fatal else "pass", "failed": failed,
                "worst": r.get("worst"), "raw": r}
    except Exception as e:  # noqa: BLE001 — 배치가 한 장 때문에 죽으면 안 된다(CLAUDE.md §8-1)
        return {"status": "error", "reason": f"{type(e).__name__}: {e}"}


def unload():
    try:
        import llm
        llm.unload()
    except Exception:  # noqa: BLE001
        pass
