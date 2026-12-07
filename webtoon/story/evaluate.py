# -*- coding: utf-8 -*-
"""
스토리 AI 2단계 — 평가 체계 (story_ai_plan.md §2단계).

확정 5편(사람이 쓴 대본)의 주제·주역으로 AI 대본을 새로 쓰고, 둘을 비교한다.
  ① 규칙 검사(길이·숫자·호칭·금지어·지문)  — 코드, 결정적
  ② LLM 쌍대 비교(순서를 바꿔 두 번, 둘 다 같은 쪽일 때만 승) — 참고용(작은 모델이라 편향 큼)
  ③ 사람 A/B 시트 — 어느 쪽이 사람 대본인지 숨긴 채 고르게 한다(정답표는 따로 저장)

사람 판정을 기록하면(--record "1:A,2:B,...") 승률을 다시 계산한다. 합격 기준(계획):
사람 A/B 에서 AI 대본 승률이 확정 대본 대비 의미 있게 나오고, 사실 오류 0건.

사용:
  python evaluate.py --run                 # 5편 생성 + 비교 + 시트 작성 (GPU, 편당 수 분)
  python evaluate.py --record 1:A,2:B,...  # 사람 선택 입력 → 승률 보고
"""
import argparse
import datetime as dt
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compose_story as CS  # noqa: E402
import llm  # noqa: E402

OUT = os.path.join(HERE, "out", "eval")
# 확정 에피소드 → 앱 세부주제(showcase_service.DEMO_PERSONAS 와 같음)
CONFIRMED_SUB = {"kang_glucose": "질환 케어 및 예방", "cha_caffeine": "수면 테크 및 웰침구",
                 "myung_supplement": "건강기능식품 및 보충제", "han_burnout": "스트레스 및 마인드풀니스",
                 "malnyeon_heat": "온열 및 냉찜질"}


def _captions(ep):
    return [p["caption"] for p in ep["panels"]]


def run(seed=7, log=print):
    os.makedirs(OUT, exist_ok=True)
    cfg = llm.config()
    rng = random.Random(seed)
    rows = []
    for ep_id, sub in CONFIRMED_SUB.items():
        human = json.load(open(os.path.join(CS.WEBTOON, "episodes", f"{ep_id}.json"), encoding="utf-8"))
        log(f"== {ep_id} ({sub}) 생성")
        ai_ep, _ = CS.compose(sub, human["lead"], 3, None, f"eval_{ep_id}", seed=rng.randint(0, 10**6),
                              log=log, record_usage=False, allow_issues=True)
        honor = cfg["lead_honorific"][human["lead"]]
        fact = {"fact": ai_ep["knowledge"], "numbers_ok": True}
        h = {"captions": _captions(human)}
        a = {"captions": _captions(ai_ep)}
        sysmsg = {"role": "system", "content": CS.system_prompt(cfg)}
        v1 = CS.compare(sysmsg, {"fact": human["knowledge"]}, h, a)   # A=사람
        v2 = CS.compare(sysmsg, {"fact": human["knowledge"]}, a, h)   # A=AI
        llm_pick = "ai" if (v1 == "B" and v2 == "A") else "human" if (v1 == "A" and v2 == "B") else "tie"
        ai_rules = CS.rule_issues(cfg, a, fact, honor)
        human_rules = CS.rule_issues(cfg, h, {"fact": human["knowledge"]}, honor)
        ai_is_a = rng.random() < 0.5
        rows.append({"episode": ep_id, "sub": sub, "lead": human["lead"],
                     "human": h["captions"], "ai": a["captions"], "ai_fear": ai_ep["fear_text"],
                     "ai_fact_id": ai_ep["story_meta"]["fact_id"], "ai_knowledge": ai_ep["knowledge"],
                     "ai_rule_issues": ai_rules, "human_rule_issues": human_rules,
                     "llm_pick": llm_pick, "ai_is_A": ai_is_a,
                     "seconds": ai_ep["story_meta"]["seconds"]})
        log(f"   LLM 판정: {llm_pick} | AI 규칙위반 {len(ai_rules)} / 사람 {len(human_rules)}")
    llm.unload()
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M")
    data = {"created": stamp, "model": cfg.get("story_model_id") or cfg["model_id"], "rows": rows}
    jp = os.path.join(OUT, f"eval_{stamp}.json")
    json.dump(data, open(jp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_sheet(data, os.path.join(OUT, f"ab_sheet_{stamp}.md"))
    write_report(data, os.path.join(OUT, f"report_{stamp}.md"))
    print(f"EVAL_JSON: {jp}")
    return data


def write_sheet(data, path):
    """사람 A/B 시트 — 출처를 숨긴다."""
    L = ["# 4컷 대본 A/B 비교 (어느 쪽이 사람이 쓴 것인지 숨김)", "",
         "각 문항에서 더 공감되고, 웃기고, 3컷 반전이 와닿고, 자연스러운 쪽을 고르세요.",
         f"기록: `python evaluate.py --record 1:A,2:B,...` (파일 {os.path.basename(path)})", ""]
    for i, r in enumerate(data["rows"], 1):
        A, B = (r["ai"], r["human"]) if r["ai_is_A"] else (r["human"], r["ai"])
        L += [f"## {i}. {r['sub']}", "", "| 컷 | A | B |", "|---|---|---|"]
        L += [f"| {k} | {A[k-1]} | {B[k-1]} |" for k in range(1, 5)]
        L += [""]
    open(path, "w", encoding="utf-8").write("\n".join(L))


def write_report(data, path, human_picks=None):
    rows = data["rows"]
    n = len(rows)
    llm_ai = sum(r["llm_pick"] == "ai" for r in rows)
    llm_tie = sum(r["llm_pick"] == "tie" for r in rows)
    ai_clean = sum(not r["ai_rule_issues"] for r in rows)
    L = [f"# 스토리 AI 평가 보고 ({data['created']})", "",
         f"- 글쓰기 모델: `{data['model']}`",
         f"- 비교 대상: 사람이 쓴 확정 에피소드 {n}편 (같은 주제·주역으로 AI가 새로 씀)",
         f"- 규칙 검사 통과(AI): {ai_clean}/{n}",
         f"- LLM 쌍대 비교(순서 바꿔 2회 일치만 인정): AI 승 {llm_ai} · 사람 승 {n - llm_ai - llm_tie} · 판정 불일치 {llm_tie}",
         "  - 참고용이다. 같은 작은 모델이 쓰고 판정하므로 자기 편향이 있다.", ""]
    if human_picks:
        win = sum(1 for r, p in zip(rows, human_picks) if p and ((p == "A") == r["ai_is_A"]))
        L += [f"- **사람 A/B: AI 승 {win}/{len([p for p in human_picks if p])}**", ""]
    L += ["## 편별 결과", ""]
    for r in rows:
        L += [f"### {r['episode']} — {r['sub']}", "",
              f"- AI가 고른 사실: `{r['ai_fact_id']}` / LLM 판정: {r['llm_pick']} / 생성 {r['seconds']}초",
              f"- AI 규칙 위반: {r['ai_rule_issues'] or '없음'}", "",
              "| 컷 | 사람 | AI |", "|---|---|---|"]
        L += [f"| {k} | {r['human'][k-1]} | {r['ai'][k-1]} |" for k in range(1, 5)]
        L += [""]
    open(path, "w", encoding="utf-8").write("\n".join(L))


def record(picks_text):
    files = sorted(f for f in os.listdir(OUT) if f.startswith("eval_") and f.endswith(".json"))
    if not files:
        raise SystemExit("평가 기록이 없습니다. 먼저 --run")
    jp = os.path.join(OUT, files[-1])
    data = json.load(open(jp, encoding="utf-8"))
    picks = [None] * len(data["rows"])
    for part in picks_text.split(","):
        k, v = part.split(":")
        picks[int(k) - 1] = v.strip().upper()
    data["human_picks"] = picks
    json.dump(data, open(jp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    rp = os.path.join(OUT, f"report_{data['created']}.md")
    write_report(data, rp, picks)
    print(open(rp, encoding="utf-8").read().split("## 편별")[0])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--record", default=None)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    if a.record:
        record(a.record)
    elif a.run:
        run(a.seed, log=lambda m: print(m, flush=True))
    else:
        ap.print_help()
