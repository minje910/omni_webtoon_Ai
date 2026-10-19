# -*- coding: utf-8 -*-
"""
배경 세트 생성 — 장소별 '사람 없는 배경'을 한 번 만들어 두고 에피소드마다 재사용한다.

인물 컷은 계속 단색 배경으로 그리고(인물 품질 유지), compose_background.py 가 인물을 오려
이 배경 위에 얹는다. 설정은 style.json 의 background_style_tags / background_negative /
backgrounds[<장소>] 에서 읽는다.

    py -3.12 webtoon/gen/build_background.py --location pharmacy --variants 3 --seed 500
    → webtoon/out/backgrounds/pharmacy/pharmacy_v1.png ...
    # 실사 참고(구도·색만): --ref 사진 --ref-crop x1,y1,x2,y2 --ref-erase x1,y1,x2,y2 --strengths 0.6,0.7,0.8
    # 확정: --select 12  → pharmacy_v12.png 를 pharmacy.png 로(레이아웃 "background" 가 이것을 쓴다)
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate  # noqa: E402  (같은 폴더의 생성 유틸 재사용)
from PIL import Image, ImageFilter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]          # webtoon/
STYLE = ROOT / "prompts" / "style.json"
OUT = ROOT / "out" / "backgrounds"


def bg_prompt(cfg: dict, location: str, mode: str = "gag") -> str:
    mode_tags = cfg.get("mode_tags", {}).get(mode, "")
    parts = [cfg["backgrounds"][location], mode_tags,
             cfg["background_style_tags"], cfg["quality_tags"]]
    return ", ".join(p for p in parts if p)


def prep_reference(path: str, crop: list, erase: list, size: tuple) -> Image.Image:
    """실사 참고 사진 → img2img 초기 이미지(구도·색 배치만 남긴 덩어리).

    crop 영역만 쓰고(사람·간판이 없는 곳), erase 박스는 주변색으로 메운다(사람·로고 잔여).
    세로 비율이 모자라면 위아래로 반복해 '선반 벽'을 늘린다. 평균이동+블러로 글자·상표를
    뭉개서 모델이 글씨를 따라 그리지 못하게 한다.
    """
    import cv2
    import numpy as np

    rgb = np.array(Image.open(path).convert("RGB"))
    if erase:
        m = np.zeros(rgb.shape[:2], np.uint8)
        for x1, y1, x2, y2 in erase:
            m[y1:y2, x1:x2] = 255
        rgb = cv2.inpaint(rgb, m, 9, cv2.INPAINT_TELEA)
    x1, y1, x2, y2 = crop
    rgb = rgb[y1:y2, x1:x2]
    W, H = size
    need_h = round(rgb.shape[1] * H / W)
    while rgb.shape[0] < need_h:                       # 세로 반복(선반 줄 추가)
        rgb = np.vstack([rgb, rgb])
    top = (rgb.shape[0] - need_h) // 2
    rgb = rgb[top:top + need_h]
    rgb = cv2.pyrMeanShiftFiltering(np.ascontiguousarray(rgb), 12, 40)
    img = Image.fromarray(rgb).resize(size, Image.LANCZOS)
    return img.filter(ImageFilter.GaussianBlur(6))


def _box(s: str) -> list:
    return [int(v) for v in s.split(",")]


def main() -> None:
    ap = argparse.ArgumentParser(description="장소 배경 세트 생성(사람 없음)")
    ap.add_argument("--location", required=True, help="style.json backgrounds 키")
    ap.add_argument("--variants", type=int, default=3)
    ap.add_argument("--start-variant", type=int, default=1)
    ap.add_argument("--seed", type=int, default=500)
    ap.add_argument("--mode", choices=["gag", "fact"], default="gag")
    ap.add_argument("--offload", default="sequential")
    ap.add_argument("--ref", default=None, help="실사 참고 사진(구도·색 배치만 차용, 글자·사람 제거)")
    ap.add_argument("--ref-crop", type=_box, default=None, help="쓸 영역 px: x1,y1,x2,y2")
    ap.add_argument("--ref-erase", type=_box, action="append", default=[],
                    help="지울 박스 px: x1,y1,x2,y2 (여러 번 가능)")
    ap.add_argument("--select", type=int, default=None,
                    help="생성 없이 확정: <장소>_v<N>.png → <장소>.png")
    ap.add_argument("--strengths", default="0.7",
                    help="--ref 사용 시 img2img 강도들(쉼표). 각 강도 × variants 장 생성")
    args = ap.parse_args()

    if args.select is not None:
        src = OUT / args.location / f"{args.location}_v{args.select}.png"
        dst = OUT / args.location / f"{args.location}.png"
        shutil.copyfile(src, dst)                      # PNG 메타(시드·프롬프트)도 그대로 따라간다
        print(f"SELECTED: {src.name} -> {dst}")
        return

    cfg = json.loads(STYLE.read_text(encoding="utf-8"))
    if args.location not in cfg.get("backgrounds", {}):
        sys.exit(f"style.json backgrounds 에 '{args.location}' 이 없습니다: "
                 f"{list(cfg.get('backgrounds', {}))}")
    s = cfg["sampling"]
    prompt = bg_prompt(cfg, args.location, args.mode)
    negative = cfg["background_negative"]
    out_dir = OUT / args.location
    init = None
    strengths = [None]
    if args.ref:
        w, h = s["width"], s["height"]
        crop = args.ref_crop or [0, 0, *Image.open(args.ref).size]
        init = prep_reference(args.ref, crop, args.ref_erase, (w, h))
        out_dir.mkdir(parents=True, exist_ok=True)
        init.save(out_dir / f"{args.location}_ref_prep.png")
        print(f"REF_PREP: {out_dir / f'{args.location}_ref_prep.png'}")
        strengths = [float(x) for x in args.strengths.split(",")]
    jobs = []
    v = args.start_variant
    for st in strengths:
        for k in range(args.variants):
            seed = args.seed + k
            job = {
                "prompt": prompt, "negative": negative, "seed": seed,
                "desaturate": (args.mode == "fact"),
                "out_path": str(out_dir / f"{args.location}_v{v}.png"),
                "meta": {"model": cfg["model"]["filename"], "prompt": prompt,
                         "negative_prompt": negative, "seed": seed, "steps": s["steps"],
                         "cfg": s["cfg"], "size": f"{s['width']}x{s['height']}",
                         "sampler": "euler_a", "location": args.location, "mode": args.mode},
            }
            if init is not None:
                job.update(init_image=init, strength=st)
                job["meta"].update(ref=Path(args.ref).name, ref_crop=crop,
                                   ref_erase=args.ref_erase, strength=st)
            jobs.append(job)
            v += 1
    print(f"PROMPT: {prompt}")
    generate.run_generation(cfg, jobs, offload=args.offload)


if __name__ == "__main__":
    main()
