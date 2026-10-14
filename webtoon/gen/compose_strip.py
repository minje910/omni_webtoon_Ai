# -*- coding: utf-8 -*-
"""조판 — 컷 이미지 + 한글 대사를 합쳐 '완성본' 세로 스트립 PNG 를 만든다.

앱은 캐시 JSON 을 읽어 화면에서 대사를 오버레이하지만(§9 한글 깨짐 방지 규칙),
공유·검수용으로 대사까지 박힌 한 장짜리 완성본이 필요해서 따로 굽는다.
대사는 그림 위가 아니라 **컷 아래 대사칸**에 넣는다 — 그림을 가리지 않고,
SDXL 이 못 그리는 한글을 시스템 폰트로 또렷하게 찍기 위해서다.

단독 실행:
    py -3.12 webtoon/gen/compose_strip.py <캐시.json> [--episode kang_glucose]
"""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# 앱과 같은 한글 폰트를 쓴다(main.py _register_korean_font 후보와 동일 순서).
FONT_CANDIDATES = [
    r"C:\Windows\Fonts\malgun.ttf",
    r"C:\Windows\Fonts\NanumGothic.ttf",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
]
FONT_BOLD_CANDIDATES = [r"C:\Windows\Fonts\malgunbd.ttf"] + FONT_CANDIDATES

# 앱 theme.py 팔레트와 맞춘 색(0~255 환산).
BG = (242, 245, 250)
SURFACE = (255, 255, 255)
INK = (33, 38, 51)
MUTED = (122, 133, 148)
PRIMARY = (51, 115, 235)
BORDER = (222, 227, 237)

WIDTH = 900          # 완성본 가로 폭
MARGIN = 28          # 바깥 여백
GAP = 22             # 컷 사이 간격
PAD = 20             # 대사칸 안쪽 여백


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    for p in (FONT_BOLD_CANDIDATES if bold else FONT_CANDIDATES):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def wrap(draw: ImageDraw.ImageDraw, text: str, font, max_w: int) -> list:
    """글자 단위 줄바꿈(한국어는 공백이 적어 단어 단위로는 안 맞는다)."""
    lines, cur = [], ""
    for ch in text:
        if ch == "\n":
            lines.append(cur)
            cur = ""
            continue
        if draw.textlength(cur + ch, font=font) <= max_w:
            cur += ch
        else:
            lines.append(cur)
            cur = ch.lstrip()
    if cur:
        lines.append(cur)
    return lines


def _text_block(draw, text, font, x, y, max_w, fill, leading: int) -> int:
    """줄바꿈해서 그리고, 다음 y 를 돌려준다."""
    for line in wrap(draw, text, font, max_w):
        draw.text((x, y), line, font=font, fill=fill)
        y += leading
    return y


def compose(cache: dict, out_path, episode: dict = None) -> str:
    """캐시(§5) + 에피소드 메타 → 완성본 PNG. 반환: 저장 경로."""
    episode = episode or {}
    speakers = [p.get("speaker", "") for p in episode.get("panels", [])]
    title = episode.get("title") or cache.get("topic", "오늘의 건강 웹툰")

    f_title = _font(34, bold=True)
    f_topic = _font(19)
    f_speak = _font(20, bold=True)
    f_line = _font(23)
    f_know = _font(20)
    f_know_h = _font(21, bold=True)

    inner = WIDTH - MARGIN * 2
    scratch = ImageDraw.Draw(Image.new("RGB", (10, 10)))

    # ── 1차 패스: 높이 계산 ──────────────────────────────────────────────
    head_h = 34 + 12 + 26 + 18
    blocks = []          # (이미지 표시 크기, 대사 줄들, 대사칸 높이)
    for i, panel in enumerate(cache["panels"]):
        path = panel.get("image_path")
        if path and Path(path).exists():
            with Image.open(path) as im:
                w, h = im.size
            disp = (inner, int(h * inner / w))
        else:
            disp = (inner, 260)      # 이미지 없으면 플레이스홀더 칸
        lines = wrap(scratch, panel.get("caption", ""), f_line, inner - PAD * 2)
        cap_h = PAD + 26 + 6 + len(lines) * 32 + PAD
        blocks.append((disp, lines, cap_h))

    know = cache.get("knowledge") or ""
    know_lines = wrap(scratch, know, f_know, inner - PAD * 2)
    know_h = PAD + 28 + know_lines.__len__() * 29 + PAD if know else 0

    total = (MARGIN + head_h
             + sum(d[1] + c for d, _, c in blocks) + GAP * (len(blocks) - 1)
             + (GAP + know_h if know else 0) + MARGIN)

    # ── 2차 패스: 실제 그리기 ────────────────────────────────────────────
    img = Image.new("RGB", (WIDTH, total), BG)
    d = ImageDraw.Draw(img)
    y = MARGIN

    d.text((MARGIN, y), title, font=f_title, fill=INK)
    y += 34 + 12
    d.text((MARGIN, y), cache.get("topic", ""), font=f_topic, fill=PRIMARY)
    y += 26 + 18

    for i, ((dw, dh), lines, cap_h) in enumerate(blocks):
        panel = cache["panels"][i]
        path = panel.get("image_path")
        # 컷 그림
        if path and Path(path).exists():
            with Image.open(path) as im:
                img.paste(im.convert("RGB").resize((dw, dh), Image.LANCZOS),
                          (MARGIN, y))
        else:
            d.rectangle([MARGIN, y, MARGIN + dw, y + dh], fill=SURFACE, outline=BORDER)
            ph = f"[{i+1}컷 이미지]"
            d.text((MARGIN + dw / 2 - d.textlength(ph, font=f_line) / 2,
                    y + dh / 2 - 14), ph, font=f_line, fill=MUTED)
        # 컷 번호 뱃지
        d.rectangle([MARGIN, y, MARGIN + 54, y + 34], fill=PRIMARY)
        d.text((MARGIN + 18, y + 6), str(i + 1), font=f_speak, fill=SURFACE)
        y += dh

        # 대사칸
        d.rectangle([MARGIN, y, MARGIN + dw, y + cap_h], fill=SURFACE, outline=BORDER)
        ty = y + PAD
        sp = speakers[i] if i < len(speakers) else ""
        if sp:
            d.text((MARGIN + PAD, ty), sp, font=f_speak, fill=PRIMARY)
        ty += 26 + 6
        for line in lines:
            d.text((MARGIN + PAD, ty), line, font=f_line, fill=INK)
            ty += 32
        y += cap_h + (GAP if i < len(blocks) - 1 else 0)

    # 오늘의 건강 지식
    if know:
        y += GAP
        d.rectangle([MARGIN, y, MARGIN + inner, y + know_h], fill=SURFACE, outline=BORDER)
        ty = y + PAD
        d.text((MARGIN + PAD, ty), "오늘의 건강 지식", font=f_know_h, fill=PRIMARY)
        ty += 28
        _text_block(d, know, f_know, MARGIN + PAD, ty, inner - PAD * 2, INK, 29)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return str(out_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cache", help="data/comics/<user>/<date>.json 경로")
    ap.add_argument("--episode", default=None, help="에피소드 id(화자·제목 표시용)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cache = json.loads(Path(args.cache).read_text(encoding="utf-8"))
    ep = {}
    if args.episode:
        p = Path(args.episode)
        if not p.exists():
            p = Path(__file__).resolve().parents[1] / "episodes" / f"{args.episode}.json"
        ep = json.loads(p.read_text(encoding="utf-8"))
    out = args.out or str(Path(args.cache).with_name(Path(args.cache).stem + "_strip.png"))
    print("STRIP_SAVED:", compose(cache, out, ep))


if __name__ == "__main__":
    main()
