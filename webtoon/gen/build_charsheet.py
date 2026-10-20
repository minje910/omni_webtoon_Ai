"""캐릭터 시트(턴어라운드) 생성 — 한 캔버스에 여러 각도를 그려 기준 이미지로 쓴다.

한 번의 생성 안에서는 같은 인물로 그려지는 경향이 강하다는 점을 이용한다.
결과는 (1) 각도 컷의 img2img 밑그림, (2) 캐릭터 LoRA 데이터셋 출발점으로 쓴다.
시트 종류(body/head/angle)·태그·크기는 style.json charsheet_* / charsheets 에서 읽는다.

사용:
    python webtoon/gen/build_charsheet.py --character kang_manager oh_pharmacist --kinds body head angle --seeds 2000 3000 4000
"""

import argparse
import json
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from generate import CONFIG, OUT_DIR, run_generation

SHEET_DIR = OUT_DIR / "charsheets"


def sheet_negative(cfg: dict) -> str:
    """기본 negative 에서 '여러 모습 금지' 태그를 빼고 시트용 금지어를 더한다."""
    remove = set(cfg.get("charsheet_negative_remove", []))
    tags = [t.strip() for t in cfg["negative"].split(",")]
    kept = [t for t in tags if t and t not in remove]
    return ", ".join(kept + [cfg.get("charsheet_negative_extra", "")])


def sheet_prompt(cfg: dict, character: str, kind: str, rating: str = "general") -> str:
    # 태그 순서: 캐릭터 -> rating -> 디테일(각도) -> 스타일 -> 품질
    parts = [cfg["characters"][character], rating, cfg["charsheets"][kind]["views"],
             cfg["charsheet_style_tags"], cfg["quality_tags"]]
    return ", ".join(p for p in parts if p)


def incontext_canvas(cfg: dict, ref_path: str):
    """왼쪽에 확정 컷(원본 비율 유지)을, 오른쪽은 기준 컷 배경색으로 비운 캔버스와 마스크."""
    from PIL import ImageFilter
    ic = cfg["charsheet_incontext"]
    W, H = ic["width"], ic["height"]
    ref = Image.open(ref_path).convert("RGB")
    ref = ref.resize((round(ref.width * H / ref.height), H), Image.LANCZOS)
    split = min(ref.width, round(W * ic["ref_frac"]))
    bg = ref.getpixel((4, 4))  # 단색 배경 가정: 왼쪽 위 모서리 색
    canvas = Image.new("RGB", (W, H), bg)
    canvas.paste(ref.crop(((ref.width - split) // 2, 0, (ref.width + split) // 2, H)), (0, 0))
    mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask).rectangle([split + ic["mask_blur"], 0, W, H], fill=255)
    return canvas, mask.filter(ImageFilter.GaussianBlur(ic["mask_blur"])), split


def run_incontext(cfg: dict, jobs: list, offload: str) -> list:
    """jobs: [{prompt, negative, seed, canvas, mask, split, out_path, meta}] 를 인페인팅.
    확정 컷 영역은 생성 후 원본 픽셀로 되돌려 붙여 '불변'을 보장한다."""
    import torch
    from diffusers import EulerAncestralDiscreteScheduler, StableDiffusionXLInpaintPipeline
    from huggingface_hub import hf_hub_download
    from PIL import PngImagePlugin
    from generate import _enable_offload, build_compel, encode

    ic = cfg["charsheet_incontext"]
    ckpt = hf_hub_download(repo_id=cfg["model"]["repo"], filename=cfg["model"]["filename"])
    pipe = StableDiffusionXLInpaintPipeline.from_single_file(
        ckpt, torch_dtype=torch.float16, use_safetensors=True)
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    compel = build_compel(pipe)
    encoded = [encode(compel, j["prompt"], j["negative"]) for j in jobs]
    del compel
    pipe.text_encoder.to("cpu"); pipe.text_encoder_2.to("cpu")
    torch.cuda.empty_cache()
    _enable_offload(pipe, offload)

    outs = []
    for j, (cond, pooled, ncond, npooled) in zip(jobs, encoded):
        g = torch.Generator(device="cuda").manual_seed(int(j["seed"]))
        t1 = time.perf_counter()
        img = pipe(prompt_embeds=cond, pooled_prompt_embeds=pooled,
                   negative_prompt_embeds=ncond, negative_pooled_prompt_embeds=npooled,
                   image=j["canvas"], mask_image=j["mask"],
                   width=ic["width"], height=ic["height"], strength=ic["strength"],
                   num_inference_steps=cfg["sampling"]["steps"],
                   guidance_scale=cfg["sampling"]["cfg"], generator=g).images[0]
        img.paste(j["canvas"].crop((0, 0, j["split"], ic["height"])), (0, 0))
        out = Path(j["out_path"])
        out.parent.mkdir(parents=True, exist_ok=True)
        meta = PngImagePlugin.PngInfo()
        for k, v in j["meta"].items():
            meta.add_text(k, str(v))
        img.save(out, pnginfo=meta)
        outs.append(str(out))
        print(f"GEN_SECONDS: {time.perf_counter()-t1:.1f}  SAVED: {out}")
    print(f"PEAK_VRAM_GB: {torch.cuda.max_memory_allocated()/1024**3:.2f}")
    return outs


def contact_sheet(paths: list, out: Path, thumb_w: int = 900) -> None:
    """검수용: 결과를 세로로 이어 붙이고 파일명을 라벨로 단다."""
    ims = [Image.open(p).convert("RGB") for p in paths]
    ims = [im.resize((thumb_w, round(im.height * thumb_w / im.width))) for im in ims]
    label_h = 34
    H = sum(im.height + label_h for im in ims)
    sheet = Image.new("RGB", (thumb_w, H), "white")
    d = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("malgun.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    y = 0
    for p, im in zip(paths, ims):
        d.text((8, y + 5), Path(p).stem, fill="black", font=font)
        sheet.paste(im, (0, y + label_h))
        y += im.height + label_h
    sheet.save(out)
    print(f"CONTACT: {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--character", nargs="+", default=["kang_manager"])
    ap.add_argument("--kinds", nargs="+", default=["body", "head"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[2000, 3000, 4000])
    ap.add_argument("--offload", choices=["sequential", "model", "none"], default="sequential")
    ap.add_argument("--ref", default=None,
                    help="인컨텍스트 모드: 확정 컷 경로(--character 1개). --kinds 는 charsheet_incontext.views 키")
    args = ap.parse_args()

    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    negative = sheet_negative(cfg)
    s = cfg["sampling"]

    if args.ref:
        ic = cfg["charsheet_incontext"]
        ch = args.character[0]
        canvas, mask, split = incontext_canvas(cfg, args.ref)
        jobs = []
        for view in args.kinds:
            prompt = ", ".join([cfg["characters"][ch], "general", ic["views"][view],
                                ic["style_tags"], cfg["quality_tags"]])
            for seed in args.seeds:
                jobs.append({
                    "prompt": prompt, "negative": negative, "seed": seed,
                    "canvas": canvas, "mask": mask, "split": split,
                    "out_path": str(SHEET_DIR / ch / f"ic_{view}_s{seed}.png"),
                    "meta": {"model": cfg["model"]["filename"], "prompt": prompt,
                             "negative_prompt": negative, "seed": seed, "steps": s["steps"],
                             "cfg": s["cfg"], "size": f"{ic['width']}x{ic['height']}",
                             "sampler": "euler_a", "ref": args.ref, "view": view},
                })
        t0 = time.perf_counter()
        paths = run_incontext(cfg, jobs, args.offload)
        print(f"TOTAL_SECONDS: {time.perf_counter()-t0:.1f}")
        contact_sheet(paths, SHEET_DIR / ch / "_contact_ic.png")
        return

    jobs = []
    for ch in args.character:
        for kind in args.kinds:
            k = cfg["charsheets"][kind]
            prompt = sheet_prompt(cfg, ch, kind)
            for seed in args.seeds:
                jobs.append({
                    "prompt": prompt, "negative": negative, "seed": seed,
                    "width": k["width"], "height": k["height"],
                    "out_path": str(SHEET_DIR / ch / f"{kind}_s{seed}.png"),
                    "meta": {"model": cfg["model"]["filename"], "prompt": prompt,
                             "negative_prompt": negative, "seed": seed, "steps": s["steps"],
                             "cfg": s["cfg"], "size": f"{k['width']}x{k['height']}",
                             "sampler": "euler_a", "charsheet": kind},
                })

    t0 = time.perf_counter()
    paths = run_generation(cfg, jobs, offload=args.offload)
    print(f"TOTAL_SECONDS: {time.perf_counter()-t0:.1f}")

    for ch in args.character:
        mine = [p for p in paths if Path(p).parent.name == ch]
        if mine:
            contact_sheet(mine, SHEET_DIR / ch / "_contact.png")


if __name__ == "__main__":
    main()
