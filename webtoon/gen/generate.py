"""Animagine XL 4.0 (Opt) 생성 스크립트 — 4GB VRAM 대응.

프롬프트 태그 순서: 캐릭터 -> 시리즈 -> rating -> 디테일 -> 스타일 -> 품질 태그
(Danbooru 학습 분포를 따르므로 순서를 어기면 품질이 떨어진다.)

사용:
    python webtoon/gen/generate.py --character tiger --scene "eating a rice ball, smiling" --seed 42
"""

import argparse
import json
import time
from pathlib import Path

import torch
from diffusers import EulerAncestralDiscreteScheduler, StableDiffusionXLPipeline
from huggingface_hub import hf_hub_download
from PIL import PngImagePlugin

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "webtoon" / "prompts" / "style.json"
OUT_DIR = ROOT / "webtoon" / "out"


def build_prompt(cfg: dict, character: str, scene: str, rating: str) -> str:
    parts = [
        cfg["characters"][character],
        rating,
        scene,
        cfg["style_tags"],
        cfg["quality_tags"],
    ]
    return ", ".join(p for p in parts if p)


def load_pipeline(cfg: dict, offload: str) -> StableDiffusionXLPipeline:
    ckpt = hf_hub_download(
        repo_id=cfg["model"]["repo"], filename=cfg["model"]["filename"]
    )
    pipe = StableDiffusionXLPipeline.from_single_file(
        ckpt, torch_dtype=torch.float16, use_safetensors=True
    )
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)

    # SDXL UNet은 fp16으로도 ~5.2GB라 4GB VRAM에 통째로 안 들어간다.
    # model_cpu_offload는 모듈 단위라 UNet 전체를 올리려다 shared memory로
    # 스필되고, 그 결과 스텝당 15초를 넘긴다(실측). sequential은 서브모듈
    # 단위로 올려서 스필을 피한다.
    if offload == "sequential":
        pipe.enable_sequential_cpu_offload()
    elif offload == "model":
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")

    pipe.enable_vae_slicing()
    pipe.enable_vae_tiling()
    return pipe


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--character", default="tiger")
    ap.add_argument("--scene", default="standing, looking at viewer")
    ap.add_argument("--rating", default="general")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--count", type=int, default=1)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--cfg", type=float)
    ap.add_argument("--width", type=int)
    ap.add_argument("--height", type=int)
    ap.add_argument(
        "--offload", choices=["sequential", "model", "none"], default="sequential"
    )
    args = ap.parse_args()

    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    s = cfg["sampling"]
    steps = args.steps or s["steps"]
    guidance = args.cfg or s["cfg"]
    width = args.width or s["width"]
    height = args.height or s["height"]

    prompt = build_prompt(cfg, args.character, args.scene, args.rating)
    negative = cfg["negative"]
    print("PROMPT:", prompt)

    t0 = time.perf_counter()
    pipe = load_pipeline(cfg, args.offload)
    t_load = time.perf_counter() - t0
    print(f"LOAD_SECONDS: {t_load:.1f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for i in range(args.count):
        seed = args.seed + i
        gen = torch.Generator(device="cuda").manual_seed(seed)
        t1 = time.perf_counter()
        image = pipe(
            prompt=prompt,
            negative_prompt=negative,
            width=width,
            height=height,
            num_inference_steps=steps,
            guidance_scale=guidance,
            generator=gen,
        ).images[0]
        t_gen = time.perf_counter() - t1

        # 시드와 프롬프트를 이미지에 박아둔다. 재현할 수 없는 좋은 컷은 없는 것과 같다.
        meta = PngImagePlugin.PngInfo()
        for k, v in {
            "model": cfg["model"]["filename"],
            "prompt": prompt,
            "negative_prompt": negative,
            "seed": str(seed),
            "steps": str(steps),
            "cfg": str(guidance),
            "size": f"{width}x{height}",
            "sampler": "euler_a",
        }.items():
            meta.add_text(k, v)

        path = OUT_DIR / f"{args.character}_{seed:06d}_{width}x{height}_{args.offload}.png"
        image.save(path, pnginfo=meta)
        print(f"GEN_SECONDS: {t_gen:.1f}  SAVED: {path}")

    if torch.cuda.is_available():
        peak = torch.cuda.max_memory_allocated() / 1024**3
        print(f"PEAK_VRAM_GB: {peak:.2f}")


if __name__ == "__main__":
    main()
