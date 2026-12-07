# -*- coding: utf-8 -*-
"""
스토리 생성 AI — 건강 주제 → 4컷 대본 + 그림 지시(에피소드·레이아웃 JSON).

    .venv\\Scripts\\python.exe webtoon/story/compose_story.py --sub "질환 케어 및 예방"
        [--lead kang_manager] [--fear-level 3] [--feedback "너무 무서워요"] [--id gen_xxx]

출력: webtoon/episodes/gen/<id>.json, webtoon/layouts/gen/<id>.json
     → build_episode.py --episode <경로> --layout <경로> 로 그대로 그림 생성.
마지막 줄에 EPISODE_PATH / LAYOUT_PATH 를 찍는다(앱 local_gen_service 가 읽음).

흐름 (plan/story_ai_plan.md 1단계)
  ① 사실 고르기: knowledge.json 에서 주제의 사실 하나(덜 쓴 것 우선). 목록 밖 의학 주장은 금지.
  ② 기획: 주역의 '사정' + 4컷 비트 + 컷 메뉴(catalog)에서 1~3컷 그림 고르기
  ③ 대사: 확정 에피소드를 예시(few-shot)로 4컷 대사·말풍선 종류·경각심 문구
  ④ 자체 비평: 채점표 7항목(1~5) + 규칙 검사(길이·호칭·금지어·사실 밖 숫자)
  ⑤ 미달이면 고쳐 쓰기(최대 rewrite_rounds 회) → 최고점 채택
"""
import argparse
import copy
import datetime as dt
import json
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WEBTOON = os.path.dirname(HERE)
ROOT = os.path.dirname(WEBTOON)
DEFAULT_APP_ROOT = os.path.join(os.path.dirname(ROOT), "health_webtoon_app")
sys.path.insert(0, HERE)

import catalog  # noqa: E402
import llm  # noqa: E402

RUBRIC = ["공감", "웃음", "반전의 무게", "사실 정확성", "캐릭터 일관성", "말맛", "금지 구조 준수"]
USAGE_PATH = os.path.join(HERE, "out", "fact_usage.json")


# ── 자료 ────────────────────────────────────────────────────────────────

def _json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _app_categories(app_root):
    sys.path.insert(0, app_root)
    from app import categories  # noqa: WPS433
    return categories


def pick_fact(sub, rng):
    kb = _json(os.path.join(HERE, "knowledge.json"))["topics"]
    facts = kb.get(sub)
    if not facts:
        raise SystemExit(f"knowledge.json 에 '{sub}' 주제의 사실이 없습니다(목록 밖 주장 금지 원칙).")
    usage = _json(USAGE_PATH) if os.path.exists(USAGE_PATH) else {}
    low = min(usage.get(f["id"], 0) for f in facts)
    cands = [f for f in facts if usage.get(f["id"], 0) == low]
    return rng.choice(cands)


def _mark_used(fact_id):
    os.makedirs(os.path.dirname(USAGE_PATH), exist_ok=True)
    usage = _json(USAGE_PATH) if os.path.exists(USAGE_PATH) else {}
    usage[fact_id] = usage.get(fact_id, 0) + 1
    with open(USAGE_PATH, "w", encoding="utf-8") as f:
        json.dump(usage, f, ensure_ascii=False, indent=1)


def examples_text(cfg, lead, n=2):
    """확정 에피소드를 예시로(출력과 같은 JSON 형식). 같은 주역 것 1편 + 다른 주역."""
    eps = [_json(os.path.join(WEBTOON, "episodes", f"{e}.json")) for e in cfg["confirmed_episodes"]]
    same = [e for e in eps if e["lead"] == lead]
    other = [e for e in eps if e["lead"] != lead]
    chosen = other[:n]   # 같은 주역 예시는 작은 모델이 통째로 베낀다(12-07 실측) → 다른 주역 것만
    out = []
    for e in chosen:
        ex = {"captions": [p["caption"] for p in e["panels"]],
              "bubbles": [p.get("bubble", "speech") for p in e["panels"]],
              "fear_text": e["fear_text"]}
        out.append(f"[예시: {e['title']} / 주역 {e['panels'][0]['speaker']} / 주제 {e['topic']}]\n"
                   + json.dumps(ex, ensure_ascii=False))
    return "\n\n".join(out)


# ── 프롬프트 ────────────────────────────────────────────────────────────

def system_prompt(cfg):
    return f"""너는 한국 건강 4컷 웹툰 「튼튼약국」의 작가다. 반드시 지킬 규칙:
- 세계관: 현대 한국 동네 '튼튼약국'. 마지막 4컷은 언제나 오약사(46세 여성 약사, 오지랖 넓고 능청스러운 드립으로 팩트를 꽂음)가 주역을 호칭으로 부르며 핵심 사실 하나와 실천 하나를 정리한다.
- 4컷 리듬: 1컷 공감(개그 — 독자가 '나도 저래' 할 일상 습관) → 2컷 과장(개그 — 습관을 합리화하거나 더 밀어붙임) → 3컷 반전(톤 다운 — 몸의 신호나 수치를 깨닫는 속마음) → 4컷 오약사의 능청스러운 정리.
- 주역을 어리석거나 '벌받는' 사람으로 그리지 않는다. 실수에는 반드시 사정(야근·돈·불안·가족 걱정 등)을 준다. 조롱 금지.
- 강조점(증상·사실)은 무겁게, 포장은 개그로.
- 대사는 실제 사람이 하는 입말. 컷당 1~2문장, 한 컷 {cfg['caption_max_chars']}자 이내.
- 의학 사실·숫자는 주어진 '오늘의 사실'에 있는 것만 쓴다. 새로운 수치·효능·치료 주장을 만들지 않는다. 상품명·브랜드 금지.
- 출력은 요청한 JSON 객체 하나만."""


def plan_prompt(lead_char, sub, fact, fear_level, feedback, menu):
    fb = f"\n- 독자 피드백(반영할 것): {feedback}" if feedback else ""
    return f"""오늘 에피소드를 기획하라.
- 주역: {lead_char['name']} — {lead_char['persona']}
- 주제: {sub}
- 오늘의 사실: {fact['fact']}
- 방치하면 생길 일: {fact['fear']}
- 경각심 수위: {fear_level}/5 (1=아주 순하게, 5=강하게. 3이 기본){fb}

1~3컷 그림은 아래 메뉴에서만 고른다(1·2컷은 '개그 컷용', 3컷은 '반전(팩트) 컷용'). 대사 내용과 손에 든 소품이 어울리게 고를 것.
{menu}

JSON 형식:
{{"title": "에피소드 제목(따옴표 포함 가능, 25자 이내)",
  "situation": "주역이 이 습관을 갖게 된 사정 한 문장",
  "beats": ["1컷 무슨 일", "2컷 무슨 일", "3컷 무슨 일", "4컷 오약사가 정리할 말의 요지"],
  "shots": ["1컷 메뉴 id", "2컷 메뉴 id", "3컷 메뉴 id"]}}"""


def write_prompt(cfg, lead_char, honorific, sub, fact, fear_level, plan, shots_desc, examples):
    return f"""아래 기획대로 4컷 대사를 써라.

{examples}

[이번 기획]
- 주역: {lead_char['name']} (오약사는 '{honorific}'이라고 부른다)
- 주제: {sub} / 경각심 수위 {fear_level}/5
- 제목: {plan['title']}
- 사정: {plan['situation']}
- 비트: {' / '.join(plan['beats'])}
- 그림: 1컷 {shots_desc[0]} / 2컷 {shots_desc[1]} / 3컷 {shots_desc[2]} / 4컷 오약사(약국 카운터)
- 오늘의 사실(이 안의 숫자·주장만 사용): {fact['fact']}
- 방치하면 생길 일: {fact['fear']}

말풍선 종류: shout(외침·신남), speech(보통), thought(속마음), whisper(작게). 3컷은 보통 thought.
대사는 인물이 실제로 입으로 하는 말(1인칭 입말)만 쓴다. "~웃음", "~합리화", "~함", "~냄" 같은 지문·행동 묘사는 절대 쓰지 않는다. 이름표·컷 번호도 붙이지 않는다. 예시의 말투를 따라 하라. 한 컷 40자 안팎. 숫자는 꼭 필요할 때 오늘의 사실에 있는 것만.
JSON 형식:
{{"captions": ["(1컷 대사)", "(2컷 대사)", "(3컷 속마음)", "({honorific}, 로 시작하는 오약사 대사)"],
  "bubbles": ["shout|speech|thought|whisper", "...", "...", "speech"],
  "fear_text": "{lead_char['name']}처럼 하면 생길 일 2문장(방치하면 생길 일을 바탕으로, 수위 {fear_level}/5)"}}"""


def critique_prompt(fact, honorific, draft):
    caps = "\n".join(f"{i}컷: {c}" for i, c in enumerate(draft["captions"], 1))
    items = ", ".join(f'"{k}": 1~5' for k in RUBRIC)
    return f"""아래 4컷 대본을 엄격하게 채점하라. 기준:
공감(1컷에서 '나도 저래'가 나오나) / 웃음(1·2컷에 웃음 포인트) / 반전의 무게(3컷이 진지하게 꽂히나) /
사실 정확성(오늘의 사실 밖 주장·숫자가 없나) / 캐릭터 일관성 / 말맛(입말·길이) / 금지 구조 준수(조롱·벌받는 구조 없음).

오늘의 사실: {fact['fact']}
4컷 오약사 호칭: {honorific}
{caps}
경각심 문구: {draft.get('fear_text', '')}

JSON 형식: {{"scores": {{{items}}}, "fix": ["고칠 점(컷 번호 포함)", "..."]}}"""


ROLE = ["1컷 공감(개그) — 주역이 일상 습관을 즐겁게 말한다",
        "2컷 과장(개그) — 주역이 사정을 대며 습관을 합리화한다",
        "3컷 반전(속마음) — 몸의 신호를 깨닫고 철렁한다. 조용하고 짧게"]


def _one_line(out):
    out = (out or "").strip().splitlines()
    line = out[0].strip() if out else ""
    line = _LABEL.sub("", line) if _LABEL.match(line) else line
    return _dialogue_only(line).strip().strip("\"“”'")


def line_prompt(lead_char, fact, plan, i, extra=""):
    return (f"4컷 웹툰 {i + 1}컷 대사 한 줄을 써라. 말하는 사람: {lead_char['name']}({lead_char['persona'][:60]}).\n"
            f"역할: {ROLE[i]}\n이 컷의 내용: {plan['beats'][i]}\n주역의 사정: {plan.get('situation', '')}\n"
            f"오늘의 사실(3컷만 반영, 숫자는 이 문장의 숫자만): {fact['fact'][:120]}\n{extra}"
            "규칙: 인물이 직접 하는 말만(행동 묘사·지문·이름표 금지), 35자 이내, 입말. 대사 한 줄만 출력.")


def write_lines(cfg, sysmsg, lead_char, honorific, fact, plan, shots, rng):
    """JSON 초안이 안 나올 때: 1~3컷을 한 줄씩 쓴다(작은 모델은 한 줄 과제를 더 잘 지킨다). 4컷은 검수 지식."""
    caps = []
    for i in range(3):
        line = _one_line(llm.chat([sysmsg, {"role": "user", "content": line_prompt(lead_char, fact, plan, i)}],
                                  max_new_tokens=80, temperature=0.8))
        if len(line) < 3:
            return None
        caps.append(line)
    caps.append(narrator_line(honorific, fact, cfg["caption_max_chars"]))
    return {"captions": caps, "bubbles": ["shout", "speech", "thought", "speech"], "fear_text": fact["fear"]}


def repair_lines(cfg, sysmsg, draft, lead_char, honorific, fact, plan, log, tries=2):
    """규칙을 어긴 1~3컷만 그 줄 하나씩 다시 쓴다(베끼기·사실 밖 숫자·지문)."""
    for _ in range(tries):
        issues = [r for r in rule_issues(cfg, draft, fact, honorific) if "너무 김" not in r]
        bad = sorted({int(r[0]) - 1 for r in issues if r[:1] in "123" and r[1:2] == "컷"})
        if not bad:
            break
        for i in bad:
            why = "; ".join(r for r in issues if r.startswith(f"{i + 1}컷"))
            log(f"STAGE: fix line {i + 1}컷")
            line = _one_line(llm.chat([sysmsg, {"role": "user", "content": line_prompt(
                lead_char, fact, plan, i, extra=f"고칠 점: {why}\n고치기 전: {draft['captions'][i]}\n")}],
                max_new_tokens=80, temperature=0.7))
            if len(line) >= 3:
                draft["captions"][i] = line
    return draft


def shorten(cfg, sysmsg, draft, log):
    """글자 수 초과 컷만 하나씩 줄인다(작은 모델은 '전체를 고쳐라'보다 '이 한 줄을 줄여라'를 잘 지킨다)."""
    limit = cfg["caption_max_chars"]
    caps = list(draft["captions"])
    for i, c in enumerate(caps):
        for _ in range(2):
            if len(c) <= limit:
                break
            log(f"STAGE: shorten {i + 1}컷 ({len(c)}자)")
            out = llm.chat([sysmsg, {"role": "user", "content":
                            f"다음 웹툰 대사를 뜻과 말투를 살려 {limit - 8}자 이내로 줄여라. 대사만 한 줄로 출력.\n{c}"}],
                           max_new_tokens=80, temperature=0.3)
            out = out.strip().splitlines()[0].strip().strip("\"“”'") if out.strip() else c
            if 0 < len(out) < len(c):
                c = out
        caps[i] = c
    draft["captions"] = caps
    return draft


def compare(sysmsg, fact, a, b):
    """두 대본 중 나은 쪽 'A'/'B'. 판단 못 하면 None."""
    def fmt(d):
        return "\n".join(f"  {i}컷: {c}" for i, c in enumerate(d["captions"], 1))
    q = f"""같은 기획으로 쓴 두 4컷 대본이다. 독자가 더 공감하고 웃고, 3컷 반전이 더 무겁게 꽂히고,
입말이 자연스럽고, 오늘의 사실({fact['fact'][:80]}…)을 벗어나지 않은 쪽을 골라라.
[A]
{fmt(a)}
[B]
{fmt(b)}
JSON: {{"winner": "A" 또는 "B", "why": "한 문장"}}"""
    r = llm.chat_json([sysmsg, {"role": "user", "content": q}], temperature=0.0, max_new_tokens=120)
    w = str((r or {}).get("winner", "")).strip().upper()[:1]
    return w if w in ("A", "B") else None


def rewrite_prompt(draft, issues):
    caps = json.dumps({"captions": draft["captions"], "bubbles": draft["bubbles"],
                       "fear_text": draft.get("fear_text", "")}, ensure_ascii=False)
    fix = "\n".join(f"- {x}" for x in issues)
    return f"""아래 대본의 문제를 고쳐 다시 써라. 잘된 컷은 그대로 둔다.
[현재 대본] {caps}
[고칠 점]
{fix}
같은 JSON 형식(captions 4개, bubbles 4개, fear_text)으로만 출력."""


# ── 규칙 검사 ───────────────────────────────────────────────────────────

_NUM = re.compile(r"\d+(?:\.\d+)?")
_EXAMPLE_CAPS = None


def _example_captions(cfg):
    """확정 에피소드 대사들(베끼기 검사용)."""
    global _EXAMPLE_CAPS
    if _EXAMPLE_CAPS is None:
        _EXAMPLE_CAPS = []
        for ep_id in cfg["confirmed_episodes"]:
            try:
                ep = _json(os.path.join(WEBTOON, "episodes", f"{ep_id}.json"))
                _EXAMPLE_CAPS += [p["caption"] for p in ep["panels"]]
            except (OSError, ValueError, KeyError):
                pass
    return _EXAMPLE_CAPS


def _trigrams(t):
    t = re.sub(r"\s+", "", t)
    return {t[i:i + 3] for i in range(len(t) - 2)}


def copied_from_example(cfg, caption, limit=0.5):
    """예시 대사와 글자 3-gram 이 limit 이상 겹치면 True(베끼기)."""
    a = _trigrams(caption)
    if len(a) < 4:
        return False
    return any(len(a & _trigrams(e)) / len(a) >= limit for e in _example_captions(cfg))


def rule_issues(cfg, draft, fact, honorific):
    issues = []
    caps = draft.get("captions") or []
    if len(caps) != 4:
        return ["컷이 4개가 아님"]
    fact_text = fact.get("fact", "") + " " + fact.get("fear", "") + " " + " ".join(fact.get("actions", []))
    allowed_nums = set(_NUM.findall(fact_text))
    # 사실이 범위(예: 100~125)를 말하면 그 안의 예시 수치(공복혈당 112)는 사실과 모순되지 않는다
    ranges = [(float(a), float(b)) for a, b in re.findall(r"(\d+(?:\.\d+)?)\s*[~∼\-–]\s*(\d+(?:\.\d+)?)", fact_text)]

    def in_range(n):
        return any(lo <= float(n) <= hi for lo, hi in ranges)
    for i, c in enumerate(caps, 1):
        if len(c) > cfg["caption_max_chars"]:
            issues.append(f"{i}컷이 {len(c)}자로 너무 김({cfg['caption_max_chars']}자 이내로 줄일 것)")
        for n in _NUM.findall(c):
            small_count = re.search(rf"(?<!\d){re.escape(n)}\s*(캔|봉|잔|알|통|개|시)(?!간)", c) and float(n) <= 12
            if n not in allowed_nums and not small_count and not in_range(n):
                issues.append(f"{i}컷의 숫자 {n} 는 오늘의 사실에 없음(빼거나 사실의 숫자로)")
    if honorific.split()[0] not in caps[3]:
        issues.append(f"4컷 오약사가 '{honorific}' 호칭을 쓰지 않음")
    text = " ".join(caps) + " " + draft.get("fear_text", "")
    for w in cfg["forbidden_words"]:
        if w in text:
            issues.append(f"금지 표현 '{w}' 사용(조롱·과장 공포 금지)")
    for n in _NUM.findall(draft.get("fear_text", "")):
        if n not in allowed_nums:
            issues.append(f"경각심 문구의 숫자 {n} 는 오늘의 사실에 없음")
    # 명사형 종결(…함/냄/됨/신남/심해짐/웃음)은 지문. 12-07 실측 "쇼핑백을 들고 신남", "짚으며 두통이 심해짐"
    stage = re.compile(r"(웃음|합리화|한숨|미소|생각|깨달음|고민|모습|표정)\s*[.!…]*$"
                       r"|(함|냄|중|됨|남|짐|봄|짚음|쉼)\s*[.]?$")
    action = re.compile(r"(을|를)\s*\S*\s*(들고|짚으며|쥐고|쥔 채|보며|긁으며|만지며)\s")
    for i, c in enumerate(caps, 1):
        # 인용 단어가 든 대사("혈압약은 '기분'으로 끊는 거 아니에요")는 정상 — 끝맺음만 본다
        if stage.search(c) or (action.search(c) and not re.search(r"[요다지까네야어아]\s*[.!?~…]*$", c)):
            issues.append(f"{i}컷이 지문·행동 묘사처럼 씀 — 인물이 직접 하는 말로 바꿀 것")
    for i, c in enumerate(caps, 1):
        if copied_from_example(cfg, c):
            issues.append(f"{i}컷이 예시 에피소드 대사를 베낌 — 오늘의 사실과 사정으로 새로 쓸 것")
    bubbles = draft.get("bubbles") or []
    if len(bubbles) != 4 or any(b not in ("speech", "shout", "thought", "whisper", "narration") for b in bubbles):
        draft["bubbles"] = ["speech", "speech", "thought", "speech"]
    return issues


_LABEL = re.compile(r"^\s*[\(\[]?\s*(\d\s*컷)?\s*[^:：\s]{0,8}\s*[:：]\s*")


_QUOTED = re.compile(r"[\"“]([^\"“”]{4,})[\"”]")


def _dialogue_only(c):
    """대사+지문이 섞인 줄('…괜찮겠지?" 하며 활짝 웃음.')에서 대사만 남긴다."""
    m = _QUOTED.search(c)
    if m:
        return m.group(1).strip()
    for q in ('"', "”", "“"):
        if c.count(q) == 1:
            before, after = c.split(q, 1)
            before, after = before.strip(), after.strip()
            if len(before) >= 4 and (not after or re.search(r"하며|하고|면서|웃음|표정|모습|만짐|긁", after)):
                return before
            if len(after) >= 4 and not before:
                return after
    return c


def narrator_line(honorific, fact, max_chars=45):
    """4컷 오약사 정리 — 검수 지식의 실천 항목으로 결정적으로 만든다(사실 오류 0, 호칭 보장)."""
    def polite(a):
        a = a.strip().rstrip(".")
        if a.endswith("지 않기"):
            return a[:-3] + " 마세요!"
        if a.endswith("기"):
            return a[:-1] + "세요!"
        return a + "!"
    for a in fact["actions"]:          # 첫 항목이 그 사실의 핵심 실천 — 길이 초과일 때만 다음 것
        line = f"{honorific}, {polite(a)}"
        if len(line) <= max_chars:
            return line
    return f"{honorific}, {polite(min(fact['actions'], key=len))}"[:max_chars]


def clean(draft, lead_name):
    """'1컷 강부장: …' 같은 이름표·따옴표를 벗긴다."""
    caps = []
    for c in draft.get("captions") or []:
        c = str(c).strip()
        for _ in range(2):
            m = _LABEL.match(c)
            if m and m.group(0).strip() and (m.group(1) or any(k in m.group(0) for k in (lead_name[:2], "오약사", "약사"))):
                c = c[m.end():].strip()
        c = _dialogue_only(c)
        c = c.strip("\"“”'")
        caps.append(c)
    draft["captions"] = caps
    return draft


def score_of(crit):
    s = (crit or {}).get("scores") or {}
    vals = []
    for k in RUBRIC:
        try:
            vals.append(max(1.0, min(5.0, float(s.get(k, 1)))))
        except (TypeError, ValueError):
            vals.append(1.0)
    return sum(vals) / len(vals), min(vals), dict(zip(RUBRIC, vals))


# ── 조립 ────────────────────────────────────────────────────────────────

def default_plan_beats(lead_char, fact):
    name = lead_char["name"].split("(")[0]
    return [f"1컷 공감: {name}의 익숙한 습관을 웃기게 보여 준다",
            f"2컷 과장: {name}가 사정을 대며 습관을 합리화한다",
            f"3컷 반전: {fact['fact'][:50]} — 몸의 신호를 깨닫고 철렁한다",
            "4컷: 오약사가 호칭으로 부르며 사실 하나와 실천 하나로 정리한다"]


def _base_shot(sid):
    return re.sub(r"(_p\d)_\w+$", r"\1", sid)


def _valid_shots(entry, chosen):
    by_id = {s["id"]: s for s in entry["shots"]}
    gag = [s for s in entry["shots"] if s["mode"] == "gag"]
    fact = [s for s in entry["shots"] if s["mode"] == "fact"]
    out = []
    for i, sid in enumerate((chosen or [])[:3] + [None] * 3):
        if i >= 3:
            break
        want = "fact" if i == 2 else "gag"
        s = by_id.get(sid)
        used = {_base_shot(x["id"]) for x in out}
        if not s or s["mode"] != want or _base_shot(s["id"]) in used:
            pool = [x for x in (fact if want == "fact" else gag) if _base_shot(x["id"]) not in used]                 or [x for x in (fact if want == "fact" else gag) if x not in out]
            # 원본 컷 우선(변형보다 검증 많음), 1·2컷은 서로 다른 원본 순서대로
            originals = [x for x in pool if x["id"].count("_p") and not re.search(r"_p\d_\w+$", x["id"])]
            s = (originals or pool)[0]
        out.append(s)
    return out


def assemble(entry, lead, sub, fact, plan, draft, shots, fear_level, meta, ep_id):
    base_ep = _json(os.path.join(WEBTOON, "episodes", f"{entry['base']}.json"))
    base_lay = _json(os.path.join(WEBTOON, "layouts", f"{entry['base']}.json"))
    panels, lay_panels = [], []
    for i, shot in enumerate(shots + [entry["narrator"]], start=1):
        p = copy.deepcopy(shot["panel"])
        p["caption"] = draft["captions"][i - 1]
        p["bubble"] = draft["bubbles"][i - 1]
        panels.append(p)
        lp = copy.deepcopy(shot["layout"])
        lp["panel"] = i
        lp.pop("bubbles", None)
        lay_panels.append(lp)
    ep = {
        "id": ep_id, "topic": sub, "title": plan["title"], "lead": lead,
        "knowledge": fact["fact"], "fear_text": draft.get("fear_text") or fact["fear"],
        "action_plan": list(fact["actions"]),
        "params": {"panels": 4, "fear_level": fear_level, "quality": "standard"},
        "framing": base_ep.get("framing"), "panels": panels, "seed": entry["seed"],
        "story_meta": meta,
    }
    lay = {"_note": f"스토리 AI 자동 생성 — 컷 카탈로그({', '.join(s['id'] for s in shots)}) 기반",
           "episode": ep_id, "canvas": base_lay["canvas"],
           "strength": base_lay.get("strength", 0.85), "panels": lay_panels}
    return ep, lay


class StoryQualityError(RuntimeError):
    """규칙 위반이 남은 대본 — 앱은 확정 대본으로 폴백한다."""


def compose(sub, lead=None, fear_level=3, feedback=None, ep_id=None, app_root=DEFAULT_APP_ROOT,
            seed=None, log=print, record_usage=True, allow_issues=False):
    cfg = llm.config()
    rng = random.Random(seed)
    cats = _app_categories(app_root)
    if not lead:
        s = cats.get_sub(sub)
        lead = (s or {}).get("lead")
    lead_char = cats.CHARACTERS.get(lead)
    cat = catalog.build()
    if lead not in cat:
        raise SystemExit(f"주역 '{lead}' 의 확정 에피소드(컷 카탈로그)가 없습니다.")
    entry = cat[lead]
    honorific = cfg["lead_honorific"][lead]
    fact = pick_fact(sub, rng)
    fear_level = max(1, min(5, int(fear_level)))
    log(f"STAGE: plan  (주제={sub}, 주역={lead_char['name']}, 사실={fact['id']})")
    t0 = time.time()

    sysmsg = {"role": "system", "content": system_prompt(cfg)}
    plan = llm.chat_json([sysmsg, {"role": "user", "content": plan_prompt(
        lead_char, sub, fact, fear_level, feedback, catalog.menu(entry))}], retries=3)
    if not isinstance(plan, dict):
        log("PLAN_FALLBACK: 기획 JSON 실패 → 기본 4컷 리듬으로 진행")
        plan = {}
    # 작은 모델은 비트를 {"컷":1,"내용":...} 객체로 쓰거나 "1컷"처럼 비워 둔다 → 펴고, 빈 비트는 기본 리듬으로
    beats = plan.get("beats") if isinstance(plan.get("beats"), list) else []
    beats = [b if isinstance(b, str) else " ".join(str(v) for v in b.values()) if isinstance(b, dict)
             else str(b) for b in beats][:4]
    default_beats = default_plan_beats(lead_char, fact)
    plan["beats"] = [b if len(re.sub(r"\d\s*컷|커팅|[\s:.\-]", "", b)) >= 6 else default_beats[i]
                     for i, b in enumerate((beats + [""] * 4)[:4])]
    if not isinstance(plan.get("situation"), str):
        plan["situation"] = str(plan.get("situation") or "")
    shots = _valid_shots(entry, plan.get("shots"))
    plan["shots"] = [s["id"] for s in shots]
    plan.setdefault("title", f"{lead_char['name']}의 {sub}")
    plan.setdefault("situation", "")
    log(f"PLAN: {plan['title']} | 사정: {plan['situation']} | 컷: {plan['shots']}")

    examples = examples_text(cfg, lead, n=2)
    wmsg = [sysmsg, {"role": "user", "content": write_prompt(
        cfg, lead_char, honorific, sub, fact, fear_level, plan, [s["desc"] for s in shots], examples)}]

    # ③ 초안 N개 → 각자 규칙 위반만 구체적으로 고치기 → 길이 초과는 컷별로 줄이기
    drafts = []
    for k in range(cfg.get("drafts", 3)):
        log(f"STAGE: write draft {k + 1}")
        d = llm.chat_json(wmsg, temperature=cfg.get("draft_temperature", 0.9))
        if not d or len(d.get("captions") or []) != 4:
            log(f"STAGE: write lines draft {k + 1} (JSON 실패 → 한 줄씩)")
            d = write_lines(cfg, sysmsg, lead_char, honorific, fact, plan, shots, rng)
            if not d:
                continue
        d = clean(d, lead_char["name"])
        for rnd in range(cfg["rewrite_rounds"]):
            rules = [r for r in rule_issues(cfg, d, fact, honorific) if "너무 김" not in r]
            if not rules:
                break
            log(f"STAGE: fix draft {k + 1} ({len(rules)}건)")
            new = llm.chat_json([sysmsg, {"role": "user", "content": rewrite_prompt(d, rules)}],
                                temperature=0.5)
            if new and len(new.get("captions") or []) == 4:
                d = clean({**d, **new}, lead_char["name"])
        d = repair_lines(cfg, sysmsg, d, lead_char, honorific, fact, plan, log)
        d = shorten(cfg, sysmsg, d, log)
        # 4컷이 규칙을 어기면(호칭 누락·길이·지문·베끼기·사실 밖 숫자) 검수 지식으로 만든 정리 대사로 바꾼다
        if any(r.startswith("4컷") for r in rule_issues(cfg, d, fact, honorific)):
            d["captions"][3] = narrator_line(honorific, fact, cfg["caption_max_chars"])
        d["fear_text"] = fact["fear"]          # 경각심 문구는 검수 지식 그대로(과장 공포·오정보 방지)
        d["rule_issues"] = rule_issues(cfg, d, fact, honorific)
        drafts.append(d)
    if not drafts:
        raise SystemExit("대사 단계 JSON 생성 실패")

    # ④ 고르기: 규칙 위반이 가장 적은 초안들끼리 LLM 쌍대 비교(순서 바꿔 두 번)
    fewest = min(len(d["rule_issues"]) for d in drafts)
    pool = [d for d in drafts if len(d["rule_issues"]) == fewest]
    best = pool[0]
    for j in range(1, len(pool)):
        log(f"STAGE: compare draft {pool.index(best) + 1} vs {j + 1}")
        a = compare(sysmsg, fact, best, pool[j])
        b = compare(sysmsg, fact, pool[j], best)
        if a == "B" and b == "A":
            best = pool[j]
    log("STAGE: score")
    crit = llm.chat_json([sysmsg, {"role": "user", "content": critique_prompt(fact, honorific, best)}],
                         temperature=0.2)
    avg, low, scores = score_of(crit)
    final = best
    leftover = final.pop("rule_issues", [])
    for d in drafts:
        d.pop("rule_issues", None)
    meta = {"model": cfg.get("story_model_id") or cfg["model_id"], "fact_id": fact["id"], "fact_source": fact["source"],
            "fact_reviewed": fact.get("reviewed", False), "plan": plan, "fear_level": fear_level,
            "feedback": feedback, "drafts": [d["captions"] for d in drafts],
            "chosen_draft": drafts.index(final) + 1 if final in drafts else 1,
            "scores": scores, "avg_score": round(avg, 2), "rule_issues": leftover,
            "created": dt.datetime.now().isoformat(timespec="seconds"),
            "seconds": round(time.time() - t0)}
    ep_id = ep_id or f"gen_{lead}_{dt.datetime.now():%Y%m%d_%H%M%S}"
    ep, lay = assemble(entry, lead, sub, fact, plan, final, shots, fear_level, meta, ep_id)
    if leftover and not allow_issues:
        raise StoryQualityError("규칙 위반이 남은 대본: " + "; ".join(leftover))
    if record_usage:
        _mark_used(fact["id"])
    return ep, lay


def save(ep, lay):
    ep_dir = os.path.join(WEBTOON, "episodes", "gen")
    lay_dir = os.path.join(WEBTOON, "layouts", "gen")
    os.makedirs(ep_dir, exist_ok=True)
    os.makedirs(lay_dir, exist_ok=True)
    ep_path = os.path.join(ep_dir, f"{ep['id']}.json")
    lay_path = os.path.join(lay_dir, f"{ep['id']}.json")
    for path, data in ((ep_path, ep), (lay_path, lay)):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    return ep_path, lay_path


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True, help="세부주제 이름(categories)")
    ap.add_argument("--lead", default=None, help="주역 id(생략 시 주제의 lead)")
    ap.add_argument("--fear-level", type=int, default=3)
    ap.add_argument("--feedback", default=None, help="최근 독자 피드백(만족도 사유)")
    ap.add_argument("--id", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--app-root", default=DEFAULT_APP_ROOT)
    ap.add_argument("--keep-loaded", action="store_true", help="끝나도 LLM 을 내리지 않음")
    ap.add_argument("--allow-issues", action="store_true", help="규칙 위반이 남아도 저장(개발용)")
    args = ap.parse_args()
    try:
        ep, lay = compose(args.sub, args.lead, args.fear_level, args.feedback, args.id,
                          args.app_root, args.seed, log=lambda m: print(m, flush=True),
                          allow_issues=args.allow_issues)
    except StoryQualityError as e:
        llm.unload()
        print(f"STORY_REJECTED: {e}")
        sys.exit(3)
    if not args.keep_loaded:
        llm.unload()
    ep_path, lay_path = save(ep, lay)
    print(f"TITLE: {ep['title']}")
    for i, p in enumerate(ep["panels"], 1):
        print(f"  {i}컷({p['bubble']}) {p['speaker']}: {p['caption']}")
    print(f"FEAR: {ep['fear_text']}")
    print(f"SCORE: {ep['story_meta']['avg_score']} rules_left={ep['story_meta']['rule_issues']}")
    print(f"EPISODE_PATH: {ep_path}")
    print(f"LAYOUT_PATH: {lay_path}")


if __name__ == "__main__":
    main()
