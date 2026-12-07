# -*- coding: utf-8 -*-
"""
판정 엔진 — 컷 하나의 후보 N장(세트별 같은 컷)을 1심 → 2심으로 걸러 채택본을 고른다.

왜 '고치기'가 아니라 '고르기'인가(AI_fin 실측): 후처리로 고친 컷은 전역 색조가 밀려 다른 부분을
망가뜨렸다. 처음부터 잘 나온 컷을 고르면 그 대가를 치르지 않는다.

채택 규칙
  ① 1심·2심 모두 통과 → 1심 점수(기준 컷과의 거리)가 가장 작은 것
  ② 없으면 2심 통과 > 1심 통과 > 점수 순으로 고르되 needs_human=True 로 표시
     (파이프라인은 멈추지 않는다 — 시연 안정성. 사람 확인이 필요하다는 기록만 남긴다)
"""
import os

from PIL import Image, ImageDraw, ImageFont

from . import reference as R
from . import vlm as V

_FONT = r"C:\Windows\Fonts\malgun.ttf"


def judge_panel(paths, character, mode, intent, pose=None, use_vlm=True, vlm_top=2, log=print):
    rows = []
    for p in paths:
        ok, reasons, dist, score = R.verdict(p, character, pose=pose, mode=mode)
        rows.append({"path": str(p), "gate_pass": ok, "gate_reasons": reasons, "score": score, "vlm": None})
    rows.sort(key=lambda r: (not r["gate_pass"], r["score"]))
    if use_vlm:
        ref = R.reference_image(character, mode)
        # 1심 통과분 상위 vlm_top 장 + (통과가 없으면) 점수 상위 1장
        targets = [r for r in rows if r["gate_pass"]][:vlm_top] or rows[:1]
        for r in targets:
            r["vlm"] = V.review(r["path"], ref, character, intent)
            log(f"JUDGE_VLM {os.path.basename(r['path'])}: {r['vlm'].get('verdict')} {r['vlm'].get('failed')}")
    return rows


def pick(rows):
    def vpass(r):
        return bool(r["vlm"] and r["vlm"].get("verdict") == "pass")
    both = [r for r in rows if r["gate_pass"] and vpass(r)]
    if both:
        return min(both, key=lambda r: r["score"]), False
    ranked = sorted(rows, key=lambda r: (not vpass(r), not r["gate_pass"], r["score"]))
    return ranked[0], True


def summarize(r):
    g = "1심 통과" if r["gate_pass"] else "1심 탈락(" + "; ".join(r["gate_reasons"][:2]) + ")"
    v = r["vlm"]
    if not v:
        return f"{g} · 점수 {r['score']:.2f}"
    if v.get("status") != "ok":
        return f"{g} · 2심 오류"
    return f"{g} · 2심 {'통과' if v['verdict'] == 'pass' else '탈락 ' + ','.join(v['failed'])}"


def sheet(panels, out_path, thumb_w=220):
    """panels: [(컷 번호, rows, 채택 row, needs_human)] → 판정 시트 PNG."""
    try:
        f = ImageFont.truetype(_FONT, 13)
        fb = ImageFont.truetype(_FONT, 16)
    except OSError:
        f = fb = ImageFont.load_default()
    cols = max(len(rows) for _, rows, _, _ in panels)
    th = int(thumb_w * 1216 / 832)
    W = 90 + cols * (thumb_w + 8)
    H = len(panels) * (th + 70) + 10
    s = Image.new("RGB", (W, H), (248, 246, 244))
    d = ImageDraw.Draw(s)
    for pi, (n, rows, chosen, human) in enumerate(panels):
        y = 10 + pi * (th + 70)
        d.text((8, y + 4), f"{n}컷", fill=(20, 20, 20), font=fb)
        if human:
            d.text((8, y + 26), "사람확인", fill=(176, 42, 42), font=f)
        for ci, r in enumerate(rows):
            x = 90 + ci * (thumb_w + 8)
            im = Image.open(r["path"]).convert("RGB").resize((thumb_w, th))
            s.paste(im, (x, y))
            color = (26, 122, 60) if r is chosen else (180, 180, 180)
            d.rectangle([x - 2, y - 2, x + thumb_w + 1, y + th + 1], outline=color, width=4 if r is chosen else 1)
            d.text((x, y + th + 4), os.path.basename(r["path"]), fill=(20, 20, 20), font=f)
            msg = summarize(r)
            d.text((x, y + th + 22), msg[:30], fill=color if r is chosen else (90, 90, 90), font=f)
            d.text((x, y + th + 38), msg[30:60], fill=color if r is chosen else (90, 90, 90), font=f)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    s.save(out_path)
    return out_path
