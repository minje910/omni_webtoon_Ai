"""캐릭터 LoRA 합격 검사 — "시드가 달라도 같은 얼굴인가".

데이터셋 1번 컷과 같은 밑그림·표정으로 시드 4개를 LoRA 없이/있이 뽑아 2줄 비교 시트를 만든다.
LoRA 줄의 4장이 서로 같은 사람으로 읽히고, 확정 컷(데이터셋 시드)과도 같으면 합격.

  py -3.12 webtoon/gen/lora_check.py --char kang --lora webtoon/lora/kangbujang-000006.safetensors
  (--skip-base: LoRA 없는 줄 생략, 에폭별 파일 여러 개를 비교할 때)
"""
import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
import build_episode as be  # noqa: E402
import generate  # noqa: E402
import lora_dataset as ld  # noqa: E402

OUT = ld.WEB / "out" / "episodes" / "lora_check"


def jobs_for(char: str, seeds: list, trigger: str | None, tag: str) -> list:
    cfg = json.loads(ld.CONFIG.read_text(encoding="utf-8"))
    ep = be.load_episode(f"lora_{char}")
    lay = be.load_layout(f"lora_{char}")
    ep = {**ep, "panels": ep["panels"][:1]}
    lay = {**lay, "panels": lay["panels"][:1]}
    jobs = []
    for s in seeds:
        j = be.build_jobs(cfg, ep, OUT, f"{char}_{tag}_{s}", s, lay)[0]
        if trigger:
            j["prompt"] = f"{trigger}, " + j["prompt"]
            j["meta"]["prompt"] = j["prompt"]
        jobs.append(j)
    return cfg, jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--char", required=True, choices=list(ld.CHARS))
    ap.add_argument("--lora", required=True)
    ap.add_argument("--lora-scale", type=float, default=0.8)
    ap.add_argument("--seeds", default=None, help="기본: 데이터셋 시드 + 3개 다른 시드")
    ap.add_argument("--skip-base", action="store_true")
    a = ap.parse_args()
    c = ld.CHARS[a.char]
    seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else [c["seed"], 111, 4242, 7777]
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    if not a.skip_base:
        cfg, jobs = jobs_for(a.char, seeds, None, "base")
        generate.run_generation(cfg, jobs)
        rows.append(("LoRA 없음", [j["out_path"] for j in jobs]))
    name = Path(a.lora).stem
    cfg, jobs = jobs_for(a.char, seeds, c["trigger"], name)
    generate.run_generation(cfg, jobs, lora=a.lora, lora_scale=a.lora_scale)
    rows.append((f"{name} ×{a.lora_scale}", [j["out_path"] for j in jobs]))

    tw, th = 300, 438
    sheet = Image.new("RGB", (tw * len(seeds), (th + 34) * len(rows)), "white")
    d = ImageDraw.Draw(sheet)
    try:
        f = ImageFont.truetype("malgun.ttf", 20)
    except OSError:
        f = ImageFont.load_default()
    for r, (label, paths) in enumerate(rows):
        y = r * (th + 34)
        for k, p in enumerate(paths):
            sheet.paste(Image.open(p).convert("RGB").resize((tw, th), Image.LANCZOS), (k * tw, y + 34))
            d.text((k * tw + 6, y + 6), f"{label} · seed {seeds[k]}", fill=(0, 0, 0), font=f)
    out = OUT / f"{a.char}_{name}_check.png"
    sheet.save(out)
    print(f"CHECK_SHEET: {out}")


if __name__ == "__main__":
    main()
