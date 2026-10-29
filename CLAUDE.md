# omni_webtoon_Ai

AI 이미지 생성으로 웹툰을 제작·연재하기 위한 프로젝트.

## 저장소 현황 (중요)

현 시점 저장소에 커밋된 코드는 **웹툰과 무관한 SDG 균형식단 웹 앱**이다
(`package.json` = `sdgs-dishes-server`, `server.js` + `public/index.html`).
웹툰 생성 파이프라인은 `webtoon/` 이하에 신규로 추가하며, 기존 SDG 앱은 건드리지 않는다.

## 모델 결정 — Animagine XL 4.0 (Opt)

**베이스 모델: `cagliostrolab/animagine-xl-4.0` (Opt 버전)**

> **함정 주의:** Opt 버전은 diffusers 폴더 구조(`unet/`, `vae/` …)로 제공되지 **않는다**.
> 저장소의 폴더 구조는 일반 버전이고, Opt는 `animagine-xl-4.0-opt.safetensors` 단일 파일로만 존재한다.
> 따라서 `from_pretrained()`를 쓰면 **조용히 일반 버전이 로드된다.**
> 반드시 `hf_hub_download`로 해당 파일을 받아 **`from_single_file()`** 로 로드할 것.

### 왜 이 모델인가

1. **라이선스가 상업 연재에 안전하다.** Stability AI의 원본 **CreativeML Open RAIL++-M**을
   추가 제약 없이 그대로 채택했다. 모델 카드에서 확인한 내용:
   - 허용: 상업적 이용, 수정, 배포, 개인 사용
   - 금지: 불법 행위, 유해 콘텐츠, 차별, 착취
   - 의무: 라이선스 사본 포함, 변경 사항 명시, 고지 보존
   - 생성 이미지를 상업 프로젝트·클라이언트 작업·제품/서비스에 사용 가능
   → 웹툰 연재(광고/유료화 포함)에 제약 없음.
   (참고: Animagine XL **3.1**은 Fair AI Public License 계열이라 조건이 다르다. 3.1로 내려가지 말 것.)
2. **Danbooru 태그 기반이라 목표 스타일 재현에 적합하다.**
   `chibi`, `animal ears`, `tiger ears`, `flat color`, `thick outlines`, `pastel colors`
   조합으로 목표 톤에 접근 가능.
3. **Zero 버전이 LoRA 학습 베이스로 설계되어 있어** 스타일 LoRA 전략과 맞물린다.

### 배포 시 라이선스 의무

- 리포지토리에 `LICENSE-animagine.md` (CreativeML Open RAIL++-M 원문 사본)를 둔다.
- 파인튜닝/LoRA를 배포하면 변경 사항을 명시한다.
- 연재물 크레딧에 모델 출처를 표기한다.

## 하드웨어 제약 (계획을 좌우함)

| 항목 | 값 |
|---|---|
| GPU | RTX 3050 Ti Laptop |
| VRAM | **4 GB** |
| PyTorch | 2.5.1+cu121, CUDA 사용 가능 |

### 반드시 `enable_sequential_cpu_offload()`를 쓸 것 (실측 근거)

SDXL UNet은 fp16으로도 약 **5.2GB**(2.6B 파라미터 × 2바이트)라 **UNet 하나가 4GB VRAM에 안 들어간다.**

- `enable_model_cpu_offload()`는 **모듈 단위** 오프로딩이라 UNet을 통째로 GPU에 올리려 한다.
  → 4GB 초과 → Windows WDDM이 shared system RAM으로 스필 → 매 스텝 PCIe 왕복.
- `enable_sequential_cpu_offload()`는 **서브모듈 단위**라 UNet 일부만 상주한다. → 스필 없음.

832×1216 / 28 steps / Euler a / CFG 5 실측:

| 오프로딩 | 이미지당 | 스텝당 | 피크 VRAM |
|---|---|---|---|
| `model_cpu_offload` | 463초 | 15.7초 | 5.20 GB (**초과, 스필**) |
| **`sequential_cpu_offload`** | **107초** | **2.9초** | **3.26 GB** ✅ |

같은 시드에서 두 방식의 결과 이미지는 **픽셀 단위로 동일**하다. 오프로딩은 품질에 영향이 없다.
→ **1화(60~80컷) 기준 약 2시간.** 로컬 야간 배치로 충분히 감당 가능하다.

- **LoRA 학습**: 4GB에서 SDXL LoRA 학습은 **불가능**하다고 본다.
  → 학습은 **Colab T4(16GB) 또는 RunPod 등 외부 GPU**에서 수행하고, 산출된 `.safetensors`만
  로컬로 가져와 추론에 얹는다. 이 전제를 깨는 계획은 세우지 않는다.
- ComfyUI가 diffusers 스크립트보다 저VRAM 처리가 낫다. 생성 품질/속도가 문제되면 ComfyUI로 전환 검토.

## 생성 파라미터 (모델 카드 권장값 — 기본값으로 고정)

| 항목 | 값 |
|---|---|
| Sampler | Euler Ancestral (Euler a) |
| CFG Scale | 4–7 (**5** 권장) |
| Steps | 25–28 (**28** 권장) |
| Resolution | **832×1216** (2:3 세로, 웹툰 컷에 적합) 또는 1024×1024 |

### 프롬프트 태그 순서 (반드시 지킬 것)

```
1girl/1boy/1other, 캐릭터명, 시리즈, rating, 기타 디테일, 품질 태그
```

- 품질 태그: `masterpiece, high score, great score, absurdres`
- 네거티브 프롬프트(기본):
  ```
  lowres, bad anatomy, bad hands, text, error, missing finger, extra digits,
  fewer digits, cropped, worst quality, low quality, low score, bad score,
  average score, signature, watermark, username, blurry
  ```

이 순서를 어기면 Danbooru 태그 학습 분포에서 벗어나 품질이 급격히 떨어진다.

## 스타일 일관성 전략

웹툰은 **회차 간 캐릭터·화풍이 흔들리지 않는 것**이 생명이다. 우선순위 순:

1. **고정 시드 + 고정 프롬프트 템플릿** — 캐릭터별 태그 세트를 파일로 고정하고 재사용.
2. **스타일 LoRA 학습** — 참조 이미지 20~40장으로 화풍을 고정. (외부 GPU에서 학습)
3. **캐릭터 LoRA** — 주요 등장인물별로 별도 학습. 스타일 LoRA와 함께 로드.

## 디렉터리 구조 (계획)

```
webtoon/
  prompts/          # 캐릭터·씬별 프롬프트 템플릿 (YAML/JSON)
  gen/              # 생성 스크립트 (diffusers)
  lora/             # 학습된 LoRA .safetensors + 학습 설정
  dataset/          # LoRA 학습용 참조 이미지 + 캡션 (git-ignore)
  out/              # 생성 결과물 (git-ignore)
  panels/           # 컷 배치·조판 결과
```

## 작업 원칙

- **이미지를 사용자에게 보여주기 전 [webtoon/REVIEW_CHECKLIST.md](webtoon/REVIEW_CHECKLIST.md)로 먼저 검사한다(필수).**
- 모델 가중치, 데이터셋, 생성 이미지는 커밋하지 않는다 (`.gitignore`에 추가).
- 생성 스크립트는 **파라미터를 코드에 하드코딩하지 말고** 설정 파일에서 읽는다.
  시드·프롬프트·steps를 매번 바꿔가며 실험하기 때문이다.
- 모든 생성 결과에는 **시드와 프롬프트를 메타데이터로 함께 저장**한다.
  재현 불가능한 좋은 컷은 없는 것과 같다.
