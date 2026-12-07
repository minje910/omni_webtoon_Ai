# -*- coding: utf-8 -*-
"""
스토리 AI 3단계 — 지시학습(SFT) 데이터 내보내기.

데이터 출처(외부 코퍼스 없음 — 2026-12-06 일기 앱 제거, 저작권 문제):
  ① 사람이 쓴 확정 에피소드 (webtoon/episodes/<id>.json, story_config.confirmed_episodes)
  ② 스토리 AI 가 쓰고 앱 독자가 만족도 4~5점을 준 에피소드
     (앱 data/users/*.json history[].episode_id → webtoon/episodes/gen/<id>.json)

한 줄 = {"messages": [system, user(과제), assistant(JSON 대본)], "meta": {...}}
출력: story/out/sft/story_sft.jsonl  → Colab 노트북(lora/train_story_lora_colab.ipynb)에 올린다.

주의: 확정본 5편만으로는 학습이 의미 없다(과적합). 계획의 합격 기준은 "1단계 프롬프트 방식보다
사람 A/B 승률이 높고 사실 오류 0건" — 생성분이 쌓여 최소 수십 편이 된 뒤 학습한다.
"""
import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compose_story as CS  # noqa: E402
import llm  # noqa: E402

OUT = os.path.join(HERE, "out", "sft")


def task_prompt(lead_char, sub, knowledge, fear_level, feedback=None):
    fb = f"\n최근 독자 피드백: {feedback}" if feedback else ""
    return (f"주제: {sub}\n주역: {lead_char['name']} — {lead_char['persona']}\n"
            f"오늘의 건강 사실(이 사실만 쓴다): {knowledge}\n경각심 수위: {fear_level}/5{fb}\n\n"
            "4컷 대본을 써라. 1컷 공감(개그) → 2컷 과장(개그) → 3컷 반전(팩트, 톤 다운) → 4컷 오약사 정리.\n"
            'JSON: {"captions": [4개], "bubbles": [4개], "fear_text": "..."}')


def sample(cfg, cats, ep, sub, origin, feedback=None):
    lead = ep["lead"]
    lead_char = cats.CHARACTERS[lead]
    target = {"captions": [p["caption"] for p in ep["panels"]],
              "bubbles": [p.get("bubble", "speech") for p in ep["panels"]],
              "fear_text": ep["fear_text"]}
    return {"messages": [{"role": "system", "content": CS.system_prompt(cfg)},
                         {"role": "user", "content": task_prompt(
                             lead_char, sub, ep["knowledge"], ep.get("params", {}).get("fear_level", 3), feedback)},
                         {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)}],
            "meta": {"episode": ep["id"], "origin": origin, "lead": lead, "sub": sub}}


def collect(app_root=CS.DEFAULT_APP_ROOT, min_score=4):
    from evaluate import CONFIRMED_SUB
    cfg = llm.config()
    cats = CS._app_categories(app_root)
    rows = []
    for ep_id in cfg["confirmed_episodes"]:
        ep = json.load(open(os.path.join(CS.WEBTOON, "episodes", f"{ep_id}.json"), encoding="utf-8"))
        rows.append(sample(cfg, cats, ep, CONFIRMED_SUB.get(ep_id, ep["topic"]), "human"))
    seen = set()
    for up in glob.glob(os.path.join(app_root, "data", "users", "*.json")):
        try:
            user = json.load(open(up, encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for h in user.get("history", []):
            eid = h.get("episode_id")
            if not eid or eid in seen or (h.get("satisfaction") or 0) < min_score or h.get("sample_of"):
                continue
            gp = os.path.join(CS.WEBTOON, "episodes", "gen", f"{eid}.json")
            if not os.path.exists(gp):
                continue
            ep = json.load(open(gp, encoding="utf-8"))
            meta = ep.get("story_meta", {})
            if meta.get("rule_issues"):
                continue                   # 규칙 위반이 남은 대본은 학습에 넣지 않는다
            seen.add(eid)
            rows.append(sample(cfg, cats, ep, ep.get("sub", h.get("topic")), f"ai_rated_{h['satisfaction']}",
                               meta.get("feedback")))
    return rows


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-score", type=int, default=4)
    a = ap.parse_args()
    rows = collect(min_score=a.min_score)
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "story_sft.jsonl")
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    by = {}
    for r in rows:
        by[r["meta"]["origin"]] = by.get(r["meta"]["origin"], 0) + 1
    print(f"SFT_ROWS: {len(rows)} {by}")
    print(f"SFT_PATH: {p}")
    if len(rows) < 30:
        print("주의: 30편 미만 — 학습보다 생성·평가를 더 쌓는 것이 먼저다.")
