# -*- coding: utf-8 -*-
"""
로컬 LLM/VLM 한 개로 스토리 작성·자체 비평·그림 판독을 모두 처리한다.

- 모델: story_config.json 의 model_id (기본 Qwen3-VL-4B-Instruct, Apache-2.0 → 상업 이용 가능)
- 4GB VRAM 규칙: bitsandbytes 4bit(nf4)로 올린다(약 3GB). SDXL 과 GPU 를 같이 쓸 수 없으므로
  글쓰기/판독이 끝나면 unload() 로 반드시 비운다.
- 학습한 스토리 LoRA 어댑터(story_config.adapter)가 있으면 얹는다(3단계 튜닝 결과).

공개 API
    chat(messages, images=None, ...) -> str
    chat_json(messages, ...)        -> dict | None   (응답에서 첫 JSON 객체를 꺼냄, 실패 시 1회 재요청)
    unload()
"""
import json
import os
import re
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(HERE, "story_config.json")

_model = None
_proc = None
_kind = None
_cfg = None


def config():
    global _cfg
    if _cfg is None:
        with open(CONFIG_PATH, encoding="utf-8") as f:
            _cfg = json.load(f)
    return _cfg


def _spec(kind):
    """kind='story' → 글쓰기 모델(텍스트 전용 가능), 'vision' → 그림 판독 VLM."""
    cfg = config()
    if kind == "story":
        return cfg.get("story_model_id") or cfg["model_id"], cfg.get("story_max_gpu_gib")
    return cfg["model_id"], None


def _allow_explicit_head_dim():
    """transformers 5 의 LlamaConfig 검사는 hidden_size % heads == 0 을 요구하지만, Kanana 2.1B 는
    head_dim=128 을 명시(1792 = 14×128, 헤드 24개)한 정상 모델이라 거부된다. head_dim 이 명시된
    경우만 통과시키도록 이 프로세스 안에서 검사기를 바꾼다(라이브러리 파일은 건드리지 않음)."""
    try:
        from transformers.models.llama.configuration_llama import LlamaConfig
    except ImportError:
        return

    def validate_architecture(self):
        if not getattr(self, "head_dim", None) and self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(f"hidden size {self.hidden_size} / heads {self.num_attention_heads}")
    vals = getattr(LlamaConfig, "__class_validators__", None)
    if isinstance(vals, list):
        LlamaConfig.__class_validators__ = [validate_architecture if v.__name__ == "validate_architecture"
                                            else v for v in vals]


def _load(kind="vision"):
    """모델 하나만 GPU 에 둔다(4GB). 다른 종류가 올라가 있으면 내리고 바꾼다."""
    global _model, _proc, _kind
    mid, max_gpu = _spec(kind)
    if _model is not None and _kind == mid:
        return
    unload()
    import torch
    from transformers import (AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor,
                              AutoTokenizer, BitsAndBytesConfig)

    cfg = config()
    t0 = time.time()
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                           bnb_4bit_compute_dtype=torch.bfloat16,
                           bnb_4bit_use_double_quant=not max_gpu,   # CPU 분할 시 이중 양자화는 bnb 오류
                           llm_int8_enable_fp32_cpu_offload=bool(max_gpu))
    if mid == cfg["model_id"]:          # VLM (Qwen3-VL)
        _proc = AutoProcessor.from_pretrained(
            mid, min_pixels=cfg["vision_min_pixels"], max_pixels=cfg["vision_max_pixels"])
        _model = AutoModelForImageTextToText.from_pretrained(
            mid, quantization_config=q, device_map="cuda:0", dtype=torch.bfloat16)
    else:                               # 텍스트 전용 (예: Kanana)
        _allow_explicit_head_dim()
        _proc = AutoTokenizer.from_pretrained(mid)
        kw = {"device_map": "cuda:0"}
        if max_gpu:                     # GPU 에 다 안 들어가면 일부 층을 CPU RAM 에 둔다(느림)
            kw = {"device_map": "auto", "max_memory": {0: f"{max_gpu}GiB", "cpu": "40GiB"}}
        _model = AutoModelForCausalLM.from_pretrained(mid, quantization_config=q,
                                                      dtype=torch.bfloat16, **kw)
    _kind = mid
    adapter = cfg.get("adapter")
    if adapter and kind == "story":
        ap = adapter if os.path.isabs(adapter) else os.path.join(HERE, adapter)
        if os.path.isdir(ap):
            from peft import PeftModel
            _model = PeftModel.from_pretrained(_model, ap)
            print(f"[llm] 스토리 LoRA 어댑터 적용: {ap}", flush=True)
    _model.eval()
    print(f"[llm] {mid} 4bit 로드 {time.time() - t0:.0f}s, "
          f"VRAM {torch.cuda.memory_allocated() / 2**30:.2f}GB", flush=True)


def unload():
    """GPU 를 SDXL 에 돌려주기 위해 모델을 내린다."""
    global _model, _proc, _kind
    if _model is None:
        return
    import gc

    import torch
    _model = None
    _proc = None
    _kind = None
    gc.collect()
    torch.cuda.empty_cache()


def _to_qwen(messages, images):
    """[{'role','content':str}] (+ 마지막 user 에 붙일 이미지 경로들) → Qwen 채팅 형식."""
    out = []
    for i, m in enumerate(messages):
        content = [{"type": "text", "text": m["content"]}]
        if images and i == len(messages) - 1 and m["role"] == "user":
            content = [{"type": "image", "image": p} for p in images] + content
        out.append({"role": m["role"], "content": content})
    return out


def chat(messages, images=None, max_new_tokens=None, temperature=None, kind=None):
    """images 가 있으면 VLM, 없으면 글쓰기 모델(story_model_id)로 답한다."""
    import torch
    kind = kind or ("vision" if images else "story")
    _load(kind)
    cfg = config()
    max_new_tokens = max_new_tokens or cfg["max_new_tokens"]
    temperature = cfg["temperature"] if temperature is None else temperature
    gen = dict(max_new_tokens=max_new_tokens, repetition_penalty=1.05)
    if temperature and temperature > 0:
        gen.update(do_sample=True, temperature=temperature, top_p=0.9, top_k=40)
    else:
        gen.update(do_sample=False)
    if hasattr(_proc, "image_processor"):
        msgs = _to_qwen(messages, images)
        if images:
            from PIL import Image
            for m in msgs:
                for c in m["content"]:
                    if c["type"] == "image" and isinstance(c["image"], str):
                        c["image"] = Image.open(c["image"]).convert("RGB")
        inputs = _proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                           return_dict=True, return_tensors="pt").to(_model.device)
    else:
        inputs = _proc.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           return_dict=True, return_tensors="pt").to(_model.device)
        gen["pad_token_id"] = _proc.pad_token_id or _proc.eos_token_id
    with torch.inference_mode():
        out = _model.generate(**inputs, **gen)
    new = out[:, inputs["input_ids"].shape[1]:]
    return _proc.batch_decode(new, skip_special_tokens=True)[0].strip()


def extract_json(text):
    """응답에서 첫 JSON 객체를 꺼낸다(코드펜스·앞뒤 잡담 허용)."""
    if not text:
        return None
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    while start != -1:
        depth = 0
        in_str = esc = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    # 끝 괄호를 빠뜨린 응답(작은 모델에서 흔함) — 닫아서 한 번 더
    first = text.find("{")
    if first != -1:
        tail = text[first:].rstrip().rstrip(",")
        for extra in ("}", "]}", '"}', '"]}'):
            try:
                return json.loads(tail + extra)
            except json.JSONDecodeError:
                continue
    return None


def chat_json(messages, images=None, max_new_tokens=None, temperature=None, retries=1, kind=None):
    msgs = list(messages)
    for attempt in range(retries + 1):
        raw = chat(msgs, images=images, max_new_tokens=max_new_tokens, temperature=temperature, kind=kind)
        data = extract_json(raw)
        if isinstance(data, dict):
            return data
        msgs = msgs + [{"role": "assistant", "content": raw},
                       {"role": "user", "content": "형식이 틀렸습니다. 설명 없이 올바른 JSON 객체 하나만 다시 출력하세요."}]
    return None
