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
from PIL import Image, PngImagePlugin

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "webtoon" / "prompts" / "style.json"
OUT_DIR = ROOT / "webtoon" / "out"


def build_prompt(cfg: dict, character: str, scene: str, rating: str,
                 style: str = "mascot", mode: str = "none") -> str:
    # style: 'mascot'=기존 chibi(style_tags), 'omnibus'=일상툰(omnibus_style_tags)
    if style == "omnibus":
        style_tags = cfg.get("omnibus_style_tags", cfg["style_tags"])
    else:
        style_tags = cfg["style_tags"]
    # mode: 개그/팩트 이중 톤(바이블 §4). none 이면 미적용.
    mode_tags = cfg.get("mode_tags", {}).get(mode, "") if mode in ("gag", "fact") else ""
    parts = [
        cfg["characters"][character],
        rating,
        scene,
        mode_tags,
        style_tags,
        cfg["quality_tags"],
    ]
    return ", ".join(p for p in parts if p)


def _load_lora(pipe, lora_path: str, scale: float) -> None:
    """LoRA/LyCORIS 가중치를 파이프라인에 병합.

    manhwa-style 등 **LyCORIS(LoKr)** 는 diffusers 기본 로더가 못 읽으므로
    lycoris.kohya 로 병합한다(설치 필요). 실패 시 표준 LoRA 로더로 폴백.
    반드시 sequential offload '전에' 호출한다.
    """
    from safetensors.torch import load_file
    sd = load_file(lora_path)
    try:
        from lycoris.kohya import create_network_from_weights
        te = [pipe.text_encoder, pipe.text_encoder_2]
        net, _ = create_network_from_weights(
            scale, None, None, te, pipe.unet, weights_sd=sd, for_inference=True)
        net.merge_to(te, pipe.unet, sd, torch.float16, "cpu")
        print(f"LORA_MERGED(lycoris): {lora_path} scale={scale}")
        return
    except Exception as e:  # noqa: BLE001
        print(f"lycoris 병합 실패, diffusers 로더 시도: {e}")
    try:
        pipe.load_lora_weights(lora_path)
        pipe.fuse_lora(lora_scale=scale)
        print(f"LORA_FUSED(diffusers): {lora_path} scale={scale}")
    except Exception as e:  # noqa: BLE001
        print(f"LORA 로드 실패(무시하고 진행): {e}")


def _enable_offload(pipe, offload: str) -> None:
    """UNet 오프로딩 활성화(+VAE 슬라이싱)."""
    if offload == "sequential":
        pipe.enable_sequential_cpu_offload()
    elif offload == "model":
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    pipe.enable_vae_slicing()
    pipe.enable_vae_tiling()


def load_pipeline(cfg: dict, offload: str, lora: str = None,
                  lora_scale: float = 0.8,
                  defer_offload: bool = False) -> StableDiffusionXLPipeline:
    ckpt = hf_hub_download(
        repo_id=cfg["model"]["repo"], filename=cfg["model"]["filename"]
    )
    pipe = StableDiffusionXLPipeline.from_single_file(
        ckpt, torch_dtype=torch.float16, use_safetensors=True
    )
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)

    # LoRA(예: manhwa-style)는 오프로딩 활성화 '전에' 로드/병합해야 한다.
    if lora:
        _load_lora(pipe, lora, lora_scale)

    # defer_offload=True 면 여기서 offload 를 켜지 않는다. compel 로 프롬프트를
    # 먼저 인코딩해야 하는데, sequential offload 는 텍스트 인코더를 meta 로 보내
    # compel 이 못 돌리기 때문(2단계 파이프라인). 호출측이 인코딩 후 _enable_offload().
    #
    # SDXL UNet은 fp16으로도 ~5.2GB라 4GB VRAM에 통째로 안 들어간다.
    # sequential 은 서브모듈 단위로 올려 스필을 피한다(실측 컷당 ~127초, 피크 3.26GB).
    if not defer_offload:
        _enable_offload(pipe, offload)
    return pipe


# ─────────────────────────────────────────────────────────────────────────
# compel 롱프롬프트: CLIP 77토큰 벽을 넘어 캐릭터 상수+장면+스타일+배경을 다 담는다.
# (feature)1.3 같은 가중치도 지원 → 캐리커처 특징을 강조해 인식 일관성↑.
# ─────────────────────────────────────────────────────────────────────────

def _pad_pair(a, b):
    """두 conditioning 텐서를 시퀀스 길이(dim=1) 기준 같은 길이로 제로패드."""
    import torch.nn.functional as F
    L = max(a.shape[1], b.shape[1])
    if a.shape[1] < L:
        a = F.pad(a, (0, 0, 0, L - a.shape[1]))
    if b.shape[1] < L:
        b = F.pad(b, (0, 0, 0, L - b.shape[1]))
    return a, b


def build_compel(pipe):
    """compel 준비. 텍스트 인코더를 GPU 로 올려야 하므로 offload '전에' 호출."""
    from compel import Compel, ReturnedEmbeddingsType
    pipe.text_encoder.to("cuda")
    pipe.text_encoder_2.to("cuda")
    return Compel(
        tokenizer=[pipe.tokenizer, pipe.tokenizer_2],
        text_encoder=[pipe.text_encoder, pipe.text_encoder_2],
        returned_embeddings_type=ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED,
        requires_pooled=[False, True],
        truncate_long_prompts=False,
        device="cuda",
    )


def encode(compel, prompt: str, negative: str):
    """(cond, pooled, ncond, npooled) 반환. 길이 제한 없음."""
    cond, pooled = compel(prompt)
    ncond, npooled = compel(negative)
    cond, ncond = _pad_pair(cond, ncond)
    return cond, pooled, ncond, npooled


def _load_ip_adapter(pipe, ip: dict) -> None:
    """IP-Adapter(화풍 기준 그림). mode=style 이면 InstantStyle 방식으로 SDXL up_blocks.0
    attentions.1 에만 주입 → 화풍(선·채색)만 따르고 얼굴·구도는 덜 끌려온다.
    오프로딩·img2img 변환 '전에' 불러야 image_encoder 가 컴포넌트로 함께 넘어간다."""
    pipe.load_ip_adapter(ip["repo"], subfolder=ip["subfolder"], weight_name=ip["weight"],
                         image_encoder_folder=ip["image_encoder_folder"])
    _set_ip_scale(pipe, ip)


def _set_ip_scale(pipe, ip: dict) -> None:
    s = ip.get("scale", 0.6)
    if ip.get("mode", "style") == "style":
        pipe.set_ip_adapter_scale({"up": {"block_0": [0.0, s, 0.0]}})
    else:
        pipe.set_ip_adapter_scale(s)


def run_generation(cfg: dict, jobs: list, offload: str = "sequential",
                   lora: str = None, lora_scale: float = 0.8, ip_adapter: dict = None) -> list:
    """
    jobs: [{prompt, negative?, seed, out_path, width?, height?, steps?, cfg?,
            desaturate?, meta?, init_image?, strength?}]  각 job 을 compel 롱프롬프트로 생성·저장.
    2단계: (1) offload 전에 모든 프롬프트 인코딩 → (2) offload 켜고 UNet 생성.
    compel 미설치 시 기존(잘림) 경로로 폴백.

    init_image(PIL) 가 있으면 img2img(덩어리 밑그림 → 구도 고정). 실제 디노이즈 스텝이
    steps×strength 로 줄지 않게 명목 스텝을 steps/strength 로 늘린다. 한 배치 안에서
    txt2img·img2img 를 섞지 않는다(파이프라인 하나만 오프로딩하기 위해).
    """
    s = cfg["sampling"]
    pipe = load_pipeline(cfg, offload, lora=lora, lora_scale=lora_scale, defer_offload=True)
    ip_image = None
    if ip_adapter:
        _load_ip_adapter(pipe, ip_adapter)
        ip_image = Image.open(ip_adapter["image"]).convert("RGB")
    i2i = [j.get("init_image") is not None for j in jobs]
    if any(i2i):
        if not all(i2i):
            raise ValueError("한 배치에서 txt2img 와 img2img(init_image) job 을 섞을 수 없습니다")
        from diffusers import StableDiffusionXLImg2ImgPipeline
        pipe = StableDiffusionXLImg2ImgPipeline(**pipe.components)
        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
        if ip_adapter:
            _set_ip_scale(pipe, ip_adapter)

    use_compel = True
    encoded = []
    try:
        compel = build_compel(pipe)
        for j in jobs:
            encoded.append(encode(compel, j["prompt"], j.get("negative", cfg["negative"])))
        del compel
        pipe.text_encoder.to("cpu"); pipe.text_encoder_2.to("cpu")
        torch.cuda.empty_cache()
    except Exception as e:  # noqa: BLE001
        print(f"compel 사용 불가, 기본 경로로 폴백: {e}")
        use_compel = False

    _enable_offload(pipe, offload)

    out_paths = []
    for idx, j in enumerate(jobs):
        gen = torch.Generator(device="cuda").manual_seed(int(j["seed"]))
        steps = j.get("steps", s["steps"])
        kw = dict(guidance_scale=j.get("cfg", s["cfg"]), generator=gen)
        if ip_image is not None:
            kw["ip_adapter_image"] = ip_image
        if j.get("init_image") is not None:
            st = j.get("strength", 0.85)
            kw.update(image=j["init_image"], strength=st, num_inference_steps=round(steps / st))
        else:
            kw.update(width=j.get("width", s["width"]), height=j.get("height", s["height"]),
                      num_inference_steps=steps)
        t1 = time.perf_counter()
        if use_compel:
            cond, pooled, ncond, npooled = encoded[idx]
            img = pipe(prompt_embeds=cond, pooled_prompt_embeds=pooled,
                       negative_prompt_embeds=ncond, negative_pooled_prompt_embeds=npooled,
                       **kw).images[0]
        else:
            img = pipe(prompt=j["prompt"], negative_prompt=j.get("negative", cfg["negative"]),
                       **kw).images[0]
        t_gen = time.perf_counter() - t1

        if j.get("desaturate"):
            from PIL import ImageEnhance
            img = ImageEnhance.Color(img).enhance(0.35)
            img = ImageEnhance.Brightness(img).enhance(0.92)

        out = Path(j["out_path"])
        out.parent.mkdir(parents=True, exist_ok=True)
        if j.get("meta"):
            meta = PngImagePlugin.PngInfo()
            for k, v in j["meta"].items():
                meta.add_text(k, str(v))
            img.save(out, pnginfo=meta)
        else:
            img.save(out)
        out_paths.append(str(out))
        print(f"GEN_SECONDS: {t_gen:.1f}  SAVED: {out}")

    if torch.cuda.is_available():
        print(f"PEAK_VRAM_GB: {torch.cuda.max_memory_allocated()/1024**3:.2f}")
    return out_paths


DEFAULT_FACE_MASKS = [
    # 눈썹+눈 밴드(코끝·볼·윤곽 제외): 눈꺼풀·눈썹 위치/각도만 변한다.
    # 경계는 반드시 '눈에서 떨어진' 곳에 둔다 — 경계가 눈에 걸치면 그 선을 따라
    # 색 아티팩트(눈 밑 얼룩)가 생긴다. 실제 눈 범위는 y 0.155~0.22 이므로
    # 하단을 0.235 까지 내려 눈을 완전히 품고, 코(0.24~)는 여전히 밖에 둔다.
    # 왼쪽도 왼눈에 너무 붙으면 뒤틀리므로 0.34 로 여유를 준다.
    (0.34, 0.090, 0.66, 0.235),
    # 입 박스(턱 제외): 입 모양·입꼬리만 변한다.
    (0.40, 0.225, 0.62, 0.300),
]


def run_face_diffs(cfg: dict, base_path: str, jobs: list,
                   mask_boxes=None, mask_blur: int = 12,
                   strength: float = 0.85, steps: int = 30) -> list:
    """표정 차분(差分): 기준 스프라이트에서 '표정 부위만' 인페인팅으로 교체.

    얼굴 기준점 고정 원칙(웹툰 모델시트 방식):
    - 마스크 밖 = 픽셀 불변: 코, 얼굴 윤곽, 턱, 볼, 헤어라인, 귀, 좌우 비율.
    - 마스크 안 = 표정 근육만: 눈꺼풀, 눈썹 위치/각도, 동공 방향, 입 모양/입꼬리.
    마스크를 눈 밴드 + 입 박스로 분리해 코·중앙선이 절대 다시 그려지지 않게 한다.
    strength 를 낮춰(0.85) 기존 눈·눈썹 구조가 가이드로 남게 한다(재발명 방지).
    jobs: [{prompt, seed, out_path}]  mask_boxes: [(x1,y1,x2,y2)] 비율 좌표 목록.
    """
    from PIL import Image, ImageDraw, ImageFilter
    from diffusers import StableDiffusionXLInpaintPipeline

    ckpt = hf_hub_download(repo_id=cfg["model"]["repo"], filename=cfg["model"]["filename"])
    pipe = StableDiffusionXLInpaintPipeline.from_single_file(
        ckpt, torch_dtype=torch.float16, use_safetensors=True)
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.enable_sequential_cpu_offload()
    pipe.vae.enable_slicing(); pipe.vae.enable_tiling()

    base = Image.open(base_path).convert("RGB")
    W, H = base.size

    def _build_mask(boxes):
        m = Image.new("L", (W, H), 0)
        dd = ImageDraw.Draw(m)
        for x1, y1, x2, y2 in boxes:
            dd.rectangle([int(W*x1), int(H*y1), int(W*x2), int(H*y2)], fill=255)
        return m.filter(ImageFilter.GaussianBlur(mask_blur))

    default_mask = _build_mask(mask_boxes or DEFAULT_FACE_MASKS)

    outs = []
    for j in jobs:
        g = torch.Generator(device="cuda").manual_seed(int(j["seed"]))
        t1 = time.perf_counter()
        # job 별 strength 허용: 표정 변화폭에 맞춰 개입 정도를 조절한다.
        # 미세 표정(무표정·걱정)은 낮게 → 기준 컷의 좌우 대칭 눈 구조가 보존된다.
        # 큰 표정(당황: 눈 크게 뜨기)은 높게 → 변화가 실제로 반영된다.
        s = float(j.get("strength", strength))
        # job 별 마스크 허용: 표정에 따라 '건드리면 안 되는 부위'가 다르다.
        # 예) 당황은 눈을 마스크에서 빼야 한다 — surprised 태그가 동공 축소를 유발하므로,
        #     눈썹·입만 바꾸고 눈동자는 기준 픽셀 그대로 남긴다.
        mask = _build_mask(j["mask_boxes"]) if j.get("mask_boxes") else default_mask
        img = pipe(prompt=j["prompt"], negative_prompt=j.get("negative", cfg["negative"]),
                   image=base, mask_image=mask, width=W, height=H,
                   strength=s, num_inference_steps=steps,
                   guidance_scale=cfg["sampling"]["cfg"], generator=g).images[0]
        out = Path(j["out_path"])
        out.parent.mkdir(parents=True, exist_ok=True)
        img.save(out)
        outs.append(str(out))
        print(f"DIFF_SECONDS: {time.perf_counter()-t1:.1f}  SAVED: {out}")
    return outs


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
    ap.add_argument("--style", choices=["mascot", "omnibus"], default="mascot",
                    help="mascot=chibi(tiger), omnibus=일상툰 캐스트용")
    ap.add_argument("--mode", choices=["none", "gag", "fact"], default="none",
                    help="개그(데포르메)/팩트(리얼·저채도) 이중 톤")
    ap.add_argument("--lora", default=None, help="LoRA .safetensors 경로")
    ap.add_argument("--lora-scale", type=float, default=0.8)
    args = ap.parse_args()

    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    s = cfg["sampling"]
    steps = args.steps or s["steps"]
    guidance = args.cfg or s["cfg"]
    width = args.width or s["width"]
    height = args.height or s["height"]

    prompt = build_prompt(cfg, args.character, args.scene, args.rating,
                          style=args.style, mode=args.mode)
    negative = cfg["negative"]
    print("PROMPT:", prompt)

    _lora = "_lora" if args.lora else ""
    jobs = []
    for i in range(args.count):
        seed = args.seed + i
        jobs.append({
            "prompt": prompt, "negative": negative, "seed": seed,
            "width": width, "height": height, "steps": steps, "cfg": guidance,
            "desaturate": (args.mode == "fact"),
            "out_path": str(OUT_DIR / f"{args.character}_{args.mode}{_lora}_{seed:06d}_{width}x{height}.png"),
            "meta": {"model": cfg["model"]["filename"], "prompt": prompt,
                     "negative_prompt": negative, "seed": seed, "steps": steps,
                     "cfg": guidance, "size": f"{width}x{height}", "sampler": "euler_a"},
        })

    t0 = time.perf_counter()
    run_generation(cfg, jobs, offload=args.offload, lora=args.lora, lora_scale=args.lora_scale)
    print(f"TOTAL_SECONDS: {time.perf_counter()-t0:.1f}")


if __name__ == "__main__":
    main()
