# -*- coding: utf-8 -*-
"""에피소드 빌더 — 로컬 SDXL 4컷 생성 → 앱 캐시(JSON) + 대사 합성 완성본.

CLAUDE.md §5 의 콘텐츠 계약을 그대로 만들어 주는 배치 스크립트다.
파이프라인을 1회만 로드해 4컷을 연속 생성하므로 컷마다 generate.py 를 따로
돌리는 것보다 훨씬 빠르다(모델 로드 비용을 한 번만 낸다).

**일관성 전략**(omni CLAUDE.md '스타일 일관성 전략' 1번 = 고정 시드 + 고정 템플릿):
  - 한 세트 안의 모든 컷이 **같은 시드**를 쓴다. 컷마다 시드를 벌리면 얼굴이
    딴사람이 된다(실측: 머리색·얼굴형 드리프트).
  - 캐릭터 태그에는 표정을 넣지 않는다(style.json). 표정은 에피소드의
    `expression` 으로만 주어, 상수(외모)와 변수(표정)를 분리한다.
  - 프레이밍(`framing`)도 전 컷 공통으로 고정한다.
  - `--variants N` 으로 시드가 다른 세트를 N개 뽑고, 눈으로 고른 뒤
    `--finalize V` 로 확정한다(세트 단위로 골라야 세트 내 일관성이 유지된다).

대본(대사/지식/공포문구/실천방안)은 `webtoon/episodes/<id>.json` 에 있고, 이
스크립트는 '그림 + 캐시 조립 + 조판'만 담당한다. OpenAI 키 없이 동작한다.

사용:
    py -3.12 webtoon/gen/build_episode.py --episode kang_glucose --variants 2
    py -3.12 webtoon/gen/build_episode.py --episode kang_glucose --finalize 1
    py -3.12 webtoon/gen/build_episode.py --episode kang_glucose --dry-run
    py -3.12 webtoon/gen/build_episode.py --episode kang_glucose --layout kang_glucose --variants 2

`--layout` 을 주면 컷마다 레이아웃(webtoon/layouts/<id>.json)으로 덩어리 밑그림을 그려
img2img(strength 기본 0.85, 2026-10-14 비교 최선)로 생성한다 → 머리 위치·크기·소품 손이
4컷 내내 레이아웃대로 고정된다. 검토용 밑그림·말풍선 시트는 webtoon/out/episodes/ 에 남는다
(앱 캐시의 image_path 는 여전히 말풍선 없는 원본 — 대사 오버레이는 앱/조판이 맡는다).
"""

import argparse
import json
import shutil
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "webtoon" / "prompts" / "style.json"
EPISODES_DIR = ROOT / "webtoon" / "episodes"
# 앱(표시 측) 루트. 캐시 JSON·PNG 가 여기 data/ 아래로 들어간다.
DEFAULT_APP_ROOT = ROOT.parent / "health_webtoon_app"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate  # noqa: E402  (같은 폴더의 생성 유틸 재사용)
import compose_strip  # noqa: E402  (대사 오버레이 조판)

LAYOUTS_DIR = ROOT / "webtoon" / "layouts"
REVIEW_DIR = ROOT / "webtoon" / "out" / "episodes"


def load_layout(name: str) -> dict:
    p = Path(name)
    if not p.exists():
        p = LAYOUTS_DIR / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8"))


def panel_layout(layout: dict, ep: dict, i: int) -> dict:
    """에피소드 레이아웃에서 i번 컷(1부터)을 layout_test 함수들이 받는 1컷 형태로 펼친다."""
    entry = next((x for x in layout["panels"] if x["panel"] == i), None)
    if entry is None:
        raise ValueError(f"레이아웃에 {i}번 컷이 없습니다(--layout 은 전 컷을 덮어야 함)")
    panel = ep["panels"][i - 1]
    return {"canvas": layout["canvas"], **entry,
            "bubbles": entry.get("bubbles") or [{"text": panel["caption"],
                                                 "speaker": panel["character"]}]}


def load_episode(name: str) -> dict:
    """에피소드 id 또는 파일 경로로 대본 JSON 을 읽는다."""
    p = Path(name)
    if not p.exists():
        p = EPISODES_DIR / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8"))


def _storage(app_root: Path):
    """앱의 storage_service 를 그대로 재사용(데이터 계약 단일 출처 존중)."""
    sys.path.insert(0, str(app_root))
    from app.services import storage_service
    return storage_service


def panel_prompt(cfg: dict, ep: dict, panel: dict) -> str:
    """컷 프롬프트. 순서: 캐릭터(상수) → rating → 표정 → 장면 → 프레이밍 → 스타일 → 품질.

    표정을 장면보다 앞에 두어, 같은 시드에서도 표정이 확실히 반영되게 한다.
    """
    detail = ", ".join(x for x in (panel.get("expression", ""),
                                   panel.get("scene", ""),
                                   panel.get("framing") or ep.get("framing", "")) if x)
    return generate.build_prompt(
        cfg, panel["character"], detail, panel.get("rating", "general"),
        style="omnibus", mode=panel.get("mode", "gag"),
    )


def build_jobs(cfg: dict, ep: dict, out_dir: Path, stem: str, seed: int,
               layout: dict = None, strength: float = None) -> list:
    """한 세트(4컷)의 생성 job. **세트 내 전 컷이 동일 시드** — 일관성의 핵심.

    layout 이 있으면 컷마다 덩어리 밑그림을 init_image 로 붙인다(img2img).
    """
    jobs = []
    s = cfg["sampling"]
    if layout is not None:
        import layout_test
        strength = strength or layout.get("strength", 0.85)
    for i, panel in enumerate(ep["panels"], start=1):
        mode = panel.get("mode", "gag")
        prompt = panel_prompt(cfg, ep, panel)
        negative = cfg["negative"]
        if panel.get("negative_extra"):
            negative = negative + ", " + panel["negative_extra"]
        jobs.append({
            "prompt": prompt,
            "negative": negative,
            # 세트 공통 시드. 단독 인물 컷(4컷 오약사 등)은 seed_offset 으로 확정 시드를 따로 맞춘다
            "seed": seed + panel.get("seed_offset", 0),
            "desaturate": (mode == "fact"),     # 팩트 컷은 톤 다운(바이블 §4)
            "out_path": str(out_dir / f"{stem}_{i}.png"),
            "meta": {
                "model": cfg["model"]["filename"], "prompt": prompt,
                "negative_prompt": negative, "seed": seed + panel.get("seed_offset", 0),
                "steps": s["steps"], "cfg": s["cfg"],
                "size": f"{s['width']}x{s['height']}", "sampler": "euler_a",
                "episode": ep.get("id", ""), "panel": i, "mode": mode,
                "character": panel["character"],
            },
        })
        if layout is not None:
            pl = panel_layout(layout, ep, i)
            jobs[-1]["init_image"] = layout_test.draw_blocking(pl)
            jobs[-1]["strength"] = strength
            jobs[-1]["layout"] = pl
            jobs[-1]["meta"].update(method="blocking_img2img", strength=strength,
                                    layout=json.dumps(pl, ensure_ascii=False))
    return jobs


def review_sheets(ep: dict, jobs: list) -> None:
    """레이아웃 생성 결과 검토: 밑그림 시트 1장 + 세트별 '말풍선 얹은' 시트.

    말풍선은 생성 이미지에서 얼굴을 다시 검출해 배치한다(layout_test 규칙 그대로).
    앱 데이터 폴더를 어지럽히지 않게 전부 webtoon/out/episodes/<id>/ 에 쓴다.
    """
    import layout_test
    rdir = REVIEW_DIR / ep.get("id", "episode")
    rdir.mkdir(parents=True, exist_ok=True)
    sets = {}
    for j in jobs:
        sets.setdefault(Path(j["out_path"]).stem.rsplit("_", 1)[0], []).append(j)
    sketches = []
    for j in next(iter(sets.values())):
        sp = rdir / f"sketch_{j['meta']['panel']}.png"
        j["init_image"].save(sp)
        sketches.append(sp)
    layout_test.contact_sheet(sketches, [f"{p.stem[-1]}컷 밑그림" for p in sketches],
                              rdir / "sketches.png")
    for stem, js in sets.items():
        finals = []
        for j in js:
            src = Path(j["out_path"])
            pl = j["layout"]
            detected = {}
            for ch in pl["characters"]:
                try:
                    hd = layout_test.detect_head(src, ch["pose"])
                except Exception as e:  # noqa: BLE001  검출 실패는 레이아웃 폴백
                    print(f"DETECT_FAIL {src.name}: {e}")
                    hd = None
                print(f"DETECT {src.name} {ch['id']}: {hd['src'] if hd else 'FAIL -> 레이아웃 폴백'}")
                if hd:
                    detected[ch["id"]] = hd
            dst = rdir / f"{src.stem}_bubble.png"
            for p in layout_test.render_bubbles(pl, src, dst, detected=detected):
                print(f"BUBBLE {dst.name}: font={p['font_size']} overlap_face={p['overlap']}")
            finals.append(dst)
        sheet = rdir / f"{stem}_review.png"
        layout_test.contact_sheet(finals, [f"{j['meta']['panel']}컷 seed {j['seed']}" for j in js],
                                  sheet)
        print(f"REVIEW_SHEET: {sheet}")


def build_cache(ep: dict, image_paths: list) -> dict:
    """CLAUDE.md §5 콘텐츠 계약 형태로 조립. 이미지가 없으면 image_path=null."""
    panels = []
    for i, panel in enumerate(ep["panels"]):
        path = image_paths[i] if i < len(image_paths) else None
        entry = {"caption": panel["caption"], "image_path": path}
        if panel.get("bubble"):   # 말풍선 종류(앱 bubble.py) — 없으면 앱이 일반 대사로 그린다
            entry["bubble"] = panel["bubble"]
        panels.append(entry)
    return {
        "topic": ep["topic"],
        "knowledge": ep["knowledge"],
        "panels": panels,
        "fear_text": ep["fear_text"],
        "action_plan": ep["action_plan"],
        "params": ep.get("params", {"panels": len(panels), "fear_level": 3,
                                    "quality": "standard"}),
        "source": "local",
        "note": None,
        "episode_id": ep.get("id"),
        # 스토리 AI 가 쓴 대본이면 그 기록(모델·사실·초안·점수) — 만족도와 이어 학습 데이터로 쓴다
        **({"story_meta": {**ep["story_meta"], "episode_id": ep.get("id")}} if ep.get("story_meta") else {}),
    }


def _skin_warm(path: Path, entry: dict) -> None:
    """팩트 컷 피부 '혈색 약' 자동 보정(11-23 확정 레시피, gen/skin_warm.py). 실패해도 확정은 계속."""
    try:
        import skin_warm
        from judge import metrics as JM
        from PIL import Image
        chars = entry.get("characters") or [{}]
        pose = chars[0].get("pose") or {"nose": [0.5, 0.44]}
        face, _ = JM.face_box(path, pose)
        wrists = [pose[k] for k in ("r_wrist", "l_wrist") if pose.get(k) and pose[k][1] < 0.95]
        img = Image.open(path)
        before = skin_warm.face_saturation(img, face)
        out, _ = skin_warm.warm(img, face, wrists)
        out.save(path)
        print(f"SKIN_WARM: {path.name} 얼굴 채도 {before:.3f} → {skin_warm.face_saturation(out, face):.3f}")
    except Exception as e:  # noqa: BLE001
        print(f"SKIN_WARM_SKIP {path.name}: {type(e).__name__}: {e}")


def finalize(ep: dict, storage, out_dir: Path, day: str, variant,
             user: str, update_user: bool, compose: bool, layout: dict = None) -> None:
    """고른 세트를 확정: 최종 파일명으로 복사(+배경 합성) → 캐시 저장 → 완성본 조판.

    layout 의 컷에 "background": "<장소>" 가 있으면 단색 배경 인물 컷을 오려 확정 배경
    (build_background.py --select)에 얹은 것을 최종 컷으로 쓴다. 세트 원본(v*)은 그대로 둔다.

    variant 는 정수(세트 전체) 또는 컷별 세트 번호 리스트(예: [4,4,5,4]).
    한 컷만 다시 뽑아 끼워 넣을 때 쓴다 — 시드·태그가 같으면 섞어도 일관성이 유지된다.
    """
    n = len(ep["panels"])
    variants = variant if isinstance(variant, list) else [variant] * n
    finals = []
    for i in range(1, n + 1):
        src = out_dir / f"{day}_v{variants[i-1]}_{i}.png"
        dst = out_dir / f"{day}_{i}.png"
        entry = next((x for x in (layout or {}).get("panels", []) if x["panel"] == i), {})
        if entry.get("background"):
            import compose_background as cb
            bg = cb.selected_background(entry["background"])
            c = json.loads(CONFIG.read_text(encoding="utf-8")).get("background_compose", {})
            fact = ep["panels"][i - 1].get("mode") == "fact"
            cb.compose(src, bg, c, desaturate=fact).save(dst)
            print(f"BACKGROUND: {i}컷 <- {bg.name}")
        else:
            shutil.copyfile(src, dst)
        if ep["panels"][i - 1].get("mode") == "fact" and not ep.get("no_skin_warm"):
            _skin_warm(dst, entry)
        finals.append(str(dst))

    cache = build_cache(ep, finals)
    cache_path = out_dir / f"{day}.json"
    storage.write_json_atomic(str(cache_path), cache)
    print(f"CACHE_SAVED: {cache_path}")

    if update_user:
        u = storage.load_user(user)
        p = cache["params"]
        storage.record_comic(u, cache["topic"], p.get("panels", len(finals)),
                             p.get("fear_level", 3), p.get("quality", "standard"))
        u["last_comic_date"] = day   # --date 로 과거/미래를 지정한 경우까지 맞춘다
        storage.save_user(u)
        print(f"USER_UPDATED: {user} last_comic_date={day}")

    if compose:
        strip = compose_strip.compose(cache, out_dir / f"{day}_strip.png", ep)
        print(f"STRIP_SAVED: {strip}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", required=True, help="에피소드 id 또는 JSON 경로")
    ap.add_argument("--user", default="demo-kang")
    ap.add_argument("--date", default=None, help="캐시 날짜(YYYY-MM-DD). 기본=오늘")
    ap.add_argument("--app-root", default=str(DEFAULT_APP_ROOT))
    ap.add_argument("--seed", type=int, default=None,
                    help="세트 0 의 시드. 생략 시 에피소드의 \"seed\"(확정 때 쓴 추천 시드), 그것도 없으면 1000")
    ap.add_argument("--variants", type=int, default=1,
                    help="시드가 다른 세트를 N개 생성(눈으로 고르기용)")
    ap.add_argument("--seed-step", type=int, default=1000, help="세트 간 시드 간격")
    ap.add_argument("--start-variant", type=int, default=0,
                    help="세트 번호 시작값(기존 세트를 덮지 않고 이어서 뽑을 때)")
    ap.add_argument("--finalize", default=None,
                    help="생성 없이 확정. 세트 번호(예: 4) 또는 컷별 목록(예: 4,4,5,4)")
    ap.add_argument("--only-panels", default=None,
                    help="이 컷 번호만 생성(예: 3 또는 2,3). 나머지는 건드리지 않는다")
    ap.add_argument("--pick", type=int, default=0, help="생성 후 자동 확정할 세트")
    ap.add_argument("--offload", choices=["sequential", "model", "none"],
                    default="sequential")   # 4GB VRAM 기본값
    ap.add_argument("--lora", default=None)
    ap.add_argument("--lora-scale", type=float, default=0.8)
    ap.add_argument("--layout", default=None,
                    help="컷별 레이아웃 id/경로 → 덩어리 밑그림 img2img 로 구도 고정")
    ap.add_argument("--strength", type=float, default=None,
                    help="밑그림 img2img strength(기본=레이아웃 값, 없으면 0.85)")
    ap.add_argument("--auto-pick", action="store_true",
                    help="그림 판독 AI 로 컷마다 세트를 골라 자동 확정(--variants 2 이상 권장)")
    ap.add_argument("--no-vlm", action="store_true", help="--auto-pick 에서 2심(로컬 VLM) 생략")
    ap.add_argument("--dry-run", action="store_true", help="프롬프트만 출력하고 종료")
    ap.add_argument("--no-compose", action="store_true", help="완성본 조판 생략")
    ap.add_argument("--no-user-update", action="store_true",
                    help="last_comic_date 를 건드리지 않는다")
    args = ap.parse_args()

    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    ep = load_episode(args.episode)
    layout = load_layout(args.layout) if args.layout else None
    storage = _storage(Path(args.app_root))

    day = args.date or date.today().isoformat()
    out_dir = Path(storage.comics_dir_for(args.user))

    def parse_variant(text):
        parts = [int(x) for x in str(text).split(",")]
        return parts if len(parts) > 1 else parts[0]

    if args.finalize is not None:
        finalize(ep, storage, out_dir, day, parse_variant(args.finalize), args.user,
                 not args.no_user_update, not args.no_compose, layout)
        return

    only = None
    if args.only_panels:
        only = {int(x) for x in args.only_panels.split(",")}

    all_jobs = []
    s0 = args.start_variant
    for v in range(s0, s0 + args.variants):
        seed = (args.seed if args.seed is not None else ep.get("seed", 1000)) + (v - s0) * args.seed_step
        jobs = build_jobs(cfg, ep, out_dir, f"{day}_v{v}", seed, layout, args.strength)
        if only:
            jobs = [j for j in jobs if j["meta"]["panel"] in only]
        all_jobs += jobs

    for j in all_jobs:
        m = j["meta"]
        print("\n[" + Path(j["out_path"]).stem + f"] seed={j['seed']} mode={m['mode']}")
        print("  ", j["prompt"])
        if j.get("init_image") is not None:
            print(f"   [blocking img2img strength={j['strength']}]")
    if args.dry_run:
        if layout is not None:   # 밑그림만 미리 확인
            import layout_test
            rdir = REVIEW_DIR / ep.get("id", "episode")
            rdir.mkdir(parents=True, exist_ok=True)
            paths = []
            for j in all_jobs[:len(ep["panels"])]:
                sp = rdir / f"sketch_{j['meta']['panel']}.png"
                j["init_image"].save(sp)
                paths.append(sp)
            layout_test.contact_sheet(paths, [f"{p.stem[-1]}컷 밑그림" for p in paths],
                                      rdir / "sketches.png")
            print(f"SKETCHES: {rdir / 'sketches.png'}")
        return

    t0 = time.perf_counter()
    generate.run_generation(cfg, all_jobs, offload=args.offload,
                            lora=args.lora, lora_scale=args.lora_scale)
    print(f"TOTAL_SECONDS: {time.perf_counter()-t0:.1f}")
    if layout is not None:
        review_sheets(ep, all_jobs)

    if only:
        # 세트가 불완전하므로 자동 확정하지 않는다. 컷별로 골라 --finalize 로 확정할 것.
        print("PARTIAL_DONE: --finalize 로 컷별 세트를 골라 확정하세요 (예: --finalize 4,4,5,4)")
        return

    pick = parse_variant(args.pick)
    if args.auto_pick:
        pick = auto_pick(ep, layout, out_dir, day, range(s0, s0 + args.variants),
                         use_vlm=not args.no_vlm)
    finalize(ep, storage, out_dir, day, pick, args.user,
             not args.no_user_update, not args.no_compose, layout)


def auto_pick(ep: dict, layout: dict, out_dir: Path, day: str, variants, use_vlm=True) -> list:
    """그림 판독 AI(gen/judge)로 컷마다 세트를 고른다 → finalize 에 넘길 컷별 세트 번호 리스트.

    1심(확정본 대비 수치) → 2심(로컬 VLM 체크리스트). 둘 다 통과한 후보가 없는 컷은
    가장 나은 후보를 쓰되 '사람 확인 필요'로 기록한다(파이프라인은 멈추지 않는다).
    결과: out/episodes/<id>/judge_sheet.png, judge.json
    """
    import gc

    import torch

    from judge import core as J
    from judge import vlm as JV
    gc.collect()
    torch.cuda.empty_cache()    # SDXL 이 쓰던 VRAM 을 VLM 에 넘긴다
    chosen, sheet_rows, report = [], [], []
    for i, panel in enumerate(ep["panels"], start=1):
        paths = [out_dir / f"{day}_v{v}_{i}.png" for v in variants]
        paths = [p for p in paths if p.exists()]
        pose = None
        if layout is not None:
            entry = next((x for x in layout["panels"] if x["panel"] == i), None)
            if entry and entry.get("characters"):
                pose = entry["characters"][0].get("pose")
        rows = J.judge_panel(paths, panel["character"], panel.get("mode"),
                             panel.get("expression", ""), pose=pose, use_vlm=use_vlm)
        best, human = J.pick(rows)
        v = int(Path(best["path"]).stem.split("_v")[1].split("_")[0])
        chosen.append(v)
        sheet_rows.append((i, rows, best, human))
        report.append({"panel": i, "chosen_variant": v, "needs_human": human,
                       "candidates": [{"path": r["path"], "gate_pass": r["gate_pass"],
                                       "gate_reasons": r["gate_reasons"], "score": round(r["score"], 3),
                                       "vlm": {k: r["vlm"].get(k) for k in ("verdict", "failed", "worst")}
                                       if r["vlm"] else None} for r in rows]})
        print(f"AUTO_PICK: {i}컷 → v{v}{'  (사람 확인 필요)' if human else ''}", flush=True)
    JV.unload()
    rdir = REVIEW_DIR / ep.get("id", "episode")
    rdir.mkdir(parents=True, exist_ok=True)
    J.sheet(sheet_rows, rdir / "judge_sheet.png")
    (rdir / "judge.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"JUDGE_SHEET: {rdir / 'judge_sheet.png'}")
    return chosen


if __name__ == "__main__":
    main()
