"""Animagine XL 4.0 Opt 가중치 다운로드.

Opt 버전은 diffusers 폴더 구조로 제공되지 않고 단일 safetensors 파일로만 존재한다.
from_pretrained()를 쓰면 일반(non-opt) 버전을 받게 되므로 이 파일을 직접 받아
from_single_file()로 로드해야 한다.
"""

from huggingface_hub import hf_hub_download

REPO = "cagliostrolab/animagine-xl-4.0"
FILENAME = "animagine-xl-4.0-opt.safetensors"  # 6.94 GB

if __name__ == "__main__":
    path = hf_hub_download(repo_id=REPO, filename=FILENAME)
    print("DOWNLOADED:", path)
