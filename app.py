from __future__ import annotations

import importlib
import importlib.util
import json
import os
import socket
import sys
import time
import uuid
from collections import Counter
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any

from flask import Flask, jsonify, request, send_file
from werkzeug.datastructures import FileStorage
from werkzeug.exceptions import HTTPException


WEB_ROOT = Path(__file__).resolve().parent


def _env_path(name: str, default: Path) -> Path:
    path = Path(os.environ.get(name) or default).expanduser()
    return path if path.is_absolute() else WEB_ROOT / path


def _env_bool(name: str, default: bool) -> bool:
    return os.environ.get(name, str(default)).lower() in {"1", "true", "yes", "on"}


DEBUG = _env_bool("HEALBENCH_BASE_SD_ONLY", True)
STATIC_ROOT = WEB_ROOT / "static"
RUNTIME_ROOT = WEB_ROOT / "runtime"
UPLOAD_ROOT = RUNTIME_ROOT / "uploads"
GENERATED_ROOT = RUNTIME_ROOT / "generated"
CACHE_ROOT = RUNTIME_ROOT / "cache"
DATA_ROOT = _env_path("HEALBENCH_DATA_ROOT", WEB_ROOT / "data")
MODEL_ROOT = _env_path("HEALBENCH_MODEL_ROOT", WEB_ROOT / "models")

WEB_HOST = "0.0.0.0"
WEB_PORT_CANDIDATES = [7860, 7861, 7862, 7863, 7864]
UPLOAD_MAX_MB = 20
ALLOWED_UPLOAD_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
PRELOAD_REWARD_ON_STARTUP = _env_bool("HEALBENCH_PRELOAD_REWARD", False)
PRELOAD_SD35_ON_STARTUP = _env_bool("HEALBENCH_PRELOAD_SD35", False)

CATE_JSON = _env_path("HEALBENCH_CATE_JSON", DATA_ROOT / "category.json")
DF_PRO_JSON = _env_path("HEALBENCH_DF_PRO_JSON", DATA_ROOT / "Df_pro_V2.json")
PIE_PDF = WEB_ROOT / "pie.pdf"

FEATURED_IMAGE_PATHS = [
    str(DATA_ROOT / "- 8K昆虫 舒缓压力真实声音轻松音乐 -.f30080_frame_00012.jpg"),
    str(DATA_ROOT / "- 8K昆虫 舒缓压力真实声音轻松音乐 -.f30080_frame_00008.jpg"),
    str(DATA_ROOT / "- 大自然的精华 8K HDR 120FPS Dolby Vision -.f30080_frame_00009.jpg"),
    str(DATA_ROOT / "- 大自然的精华 8K HDR 120FPS Dolby Vision -.f30080_frame_00048.jpg"),
    str(DATA_ROOT / "10款惊艳美味的草莓蛋糕和甜点｜芝士蛋糕、巧克力蛋糕、迷你蛋糕｜ASMR家庭烘焙｜Cooking tree.f30080_frame_00052.jpg"),
    str(DATA_ROOT / "- 大自然的精华 8K HDR 120FPS Dolby Vision -.f30080_frame_00028.jpg"),
    str(DATA_ROOT / "- 大自然的精华 8K HDR 120FPS Dolby Vision -.f30080_frame_00029.jpg"),
    str(DATA_ROOT / "2026.3.9｜45mins学习记录｜原倍速｜白噪音｜无字幕｜无滤镜.f30080_frame_00046.jpg"),
    str(DATA_ROOT / "Asmr 千元万花筒第二弹 （纯享版）伯利恒之星 立体声孔雀鱼（戴上耳机哦）.f30080_frame_00005.jpg"),
    str(DATA_ROOT / "E_YOU助眠 手冲咖啡.f30064_frame_00092.jpg"),
    str(DATA_ROOT / "Vlog 48丨宅家做面包的冬日日常丨和我一起沉浸式做面包 · 为新学期备餐 · 治愈了一整个冬天的面包咖喱鸡.f100050_frame_00016.jpg"),
    str(DATA_ROOT / "“春风有信，花开有期”.f30080_frame_00003.jpg"),
    str(DATA_ROOT / "“人群太吵了 我想归隐山林  ”.f30080_frame_00005.jpg"),
    str(DATA_ROOT / "【4K HDR】令人震撼的水墨色彩 ｜ 流体视觉艺术.f30080_frame_00004.jpg"),
    str(DATA_ROOT / "👩🏻‍🚀太空窗(太空舱)卧室环境-深度睡眠-放松-冥想.f30080_frame_00157.jpg"),
]

REWARD_CODE_DIR = _env_path("HEALBENCH_REWARD_CODE_DIR", WEB_ROOT)
REWARD_CKPT = _env_path("HEALBENCH_REWARD_CKPT", MODEL_ROOT / "reward_blip_v2_3head" / "best.pt")
REWARD_DEVICE = os.environ.get("HEALBENCH_REWARD_DEVICE", "cuda:0")
REWARD_DTYPE = "float16"
BLIP_PRETRAINED_DIR = str(_env_path("HEALBENCH_BLIP_DIR", MODEL_ROOT / "blip-itm-base-coco"))

SD_BASE_MODEL = _env_path("HEALBENCH_SD_BASE_MODEL", MODEL_ROOT / "stable-diffusion-3.5-medium")
SD_LORA_CHECKPOINT = MODEL_ROOT / "checkpoint-4000"
SD_LORA_DIR = _env_path("HEALBENCH_SD_LORA_DIR", SD_LORA_CHECKPOINT / "lora")
SD_DEVICE = os.environ.get("HEALBENCH_SD_DEVICE", "cuda:0")
SD_DTYPE = "float16"
SD_STEPS = 20
SD_GUIDANCE_SCALE = 4.5
SD_WIDTH = 512
SD_HEIGHT = 512
SD_MAX_SEQUENCE_LENGTH = 77   #"256"
SD_SEED = 42

# Applied only during inference; the input field retains the user's prompt.
SD_PROMPT_SUFFIXES = {
    "base_sd_only": "muted colors, flat lighting, slight haze, subdued mood, low detail",
    "lora": "harmonious colors, soft warm lighting, serene atmosphere, refined details, balanced composition",
}


app = Flask(__name__, static_folder=str(STATIC_ROOT), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = UPLOAD_MAX_MB * 1024 * 1024

for directory in (UPLOAD_ROOT, GENERATED_ROOT, CACHE_ROOT):
    directory.mkdir(parents=True, exist_ok=True)


_reward_lock = Lock()
_reward_infer_lock = Lock()
_reward_scorer: Any | None = None

_sd_lock = Lock()
_sd_infer_lock = Lock()
_sd_pipe: Any | None = None
_sd_module: Any | None = None
_sd_lora_loaded = False


def _json_error(message: str, status: int = 500, detail: str | None = None):
    payload: dict[str, Any] = {"ok": False, "error": message}
    if detail:
        payload["detail"] = detail
    return jsonify(payload), status


@app.errorhandler(Exception)
def handle_error(exc):
    if isinstance(exc, HTTPException):
        if exc.code == 413:
            return _json_error(f"上传请求超过 {UPLOAD_MAX_MB}MB 限制", 413)
        if request.path.startswith("/api/"):
            return _json_error(exc.description, exc.code or 500)
        return exc
    app.logger.exception("Request failed")
    if isinstance(exc, FileNotFoundError):
        return _json_error("所需文件不存在，请检查本地路径配置", 503, str(exc))
    return _json_error("请求处理失败", 500, str(exc))


def _read_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"数据文件不存在: {path}。请检查 HEALBENCH_DATA_ROOT 和 JSON 路径配置。")
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def _categories() -> dict[str, list[str]]:
    data = _read_json(CATE_JSON)
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict JSON: {CATE_JSON}")
    if any(not isinstance(v, list) for v in data.values()):
        raise ValueError(f"类别的小类必须是数组: {CATE_JSON}")
    return {str(k): [str(x) for x in v] for k, v in data.items()}


@lru_cache(maxsize=1)
def _dataset_entries() -> list[dict[str, Any]]:
    data = _read_json(DF_PRO_JSON)
    if isinstance(data, dict):
        values = data.values()
    elif isinstance(data, list):
        values = data
    else:
        raise ValueError(f"Expected dict/list JSON: {DF_PRO_JSON}")

    entries: list[dict[str, Any]] = []
    for item in values:
        if not isinstance(item, dict):
            continue
        path = str(item.get("path") or "").strip()
        if not path:
            continue
        entries.append(
            {
                "path": path,
                "top_cat": str(item.get("top_cat") or ""),
                "sub_cat": str(item.get("sub_cat") or ""),
                "caption": str(item.get("caption") or ""),
                "top_score": item.get("top_score"),
                "sub_score": item.get("sub_score"),
            }
        )
    return entries


@lru_cache(maxsize=1)
def _metadata_by_path() -> dict[str, dict[str, Any]]:
    """Match curated metadata without probing every dataset path on disk."""
    selected: dict[str, list[Path]] = {}
    for index in range(len(FEATURED_IMAGE_PATHS)):
        path = _featured_path(index)
        if path is not None:
            selected.setdefault(path.name, []).append(path)
    if not selected:
        return {}

    result: dict[str, dict[str, Any]] = {}
    for item in _dataset_entries():
        # Metadata still contains server paths. Only compare their filenames;
        # the selected local paths have already passed the whitelist check.
        filename = item["path"].replace("\\", "/").rsplit("/", 1)[-1]
        for path in selected.get(filename, ()):
            result[str(path)] = item
    return result


def _safe_resolve_dataset_path(raw_path: str | Path) -> Path | None:
    try:
        root = DATA_ROOT.expanduser().resolve()
        path = Path(raw_path).expanduser()
        path = (path if path.is_absolute() else root / path).resolve()
        # Server metadata may still contain Linux absolute paths after copying.
        if not path.is_file():
            path = (root / str(raw_path).replace("\\", "/").rsplit("/", 1)[-1]).resolve()
        path.relative_to(root)
    except (OSError, ValueError):
        return None
    if not path.is_file():
        return None
    return path


def _featured_path(index: int) -> Path | None:
    if index < 0 or index >= len(FEATURED_IMAGE_PATHS):
        return None
    return _safe_resolve_dataset_path(FEATURED_IMAGE_PATHS[index])


def _featured_items() -> list[dict[str, Any]]:
    metadata = _metadata_by_path() if DF_PRO_JSON.is_file() else {}
    items: list[dict[str, Any]] = []
    for index, raw_path in enumerate(FEATURED_IMAGE_PATHS):
        path = _featured_path(index)
        if not path:
            continue
        meta = metadata.get(str(path), {})
        items.append(
            {
                "id": index,
                "url": f"/media/featured/{index}",
                "filename": path.name,
                "top_cat": meta.get("top_cat", ""),
                "sub_cat": meta.get("sub_cat", ""),
                "caption": meta.get("caption", ""),
            }
        )
    return items


def _module_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def _add_code_dir(path: Path) -> None:
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)


def _torch_dtype(dtype_name: str):
    import torch

    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if dtype_name not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype_name}")
    return mapping[dtype_name]


def _get_reward_scorer():
    global _reward_scorer
    with _reward_lock:
        if _reward_scorer is not None:
            return _reward_scorer

        if BLIP_PRETRAINED_DIR:
            os.environ["BLIP_PRETRAINED_DIR"] = BLIP_PRETRAINED_DIR
        _add_code_dir(REWARD_CODE_DIR)

        try:
            from reward_model2 import BLIPRewardScorerV2
        except Exception as exc:  # pragma: no cover - depends on model env
            raise RuntimeError(f"无法导入 reward_model2.py: {exc}") from exc

        if not REWARD_CKPT.is_file():
            raise FileNotFoundError(f"打分器权重不存在: {REWARD_CKPT}")

        _reward_scorer = BLIPRewardScorerV2(
            blip_name=BLIP_PRETRAINED_DIR,
            device=REWARD_DEVICE,
            dtype=_torch_dtype(REWARD_DTYPE),
            ckpt_path=str(REWARD_CKPT),
            local_files_only=True,
        )
        return _reward_scorer


def _get_sd_pipeline(mode: str | None = None):
    global _sd_module, _sd_pipe, _sd_lora_loaded
    use_lora = (not DEBUG) if mode is None else mode == "lora"
    with _sd_lock:
        if _sd_pipe is not None:
            if use_lora and not _sd_lora_loaded:
                module = importlib.import_module("SD35_m_RL")
                module.attach_lora(_sd_pipe, str(SD_LORA_DIR), SD_DEVICE)
                _sd_module = module
                _sd_lora_loaded = True
            return _sd_module, _sd_pipe

        _add_code_dir(WEB_ROOT)
        if not SD_BASE_MODEL.exists():
            raise FileNotFoundError(f"SD3.5-m 基座不存在: {SD_BASE_MODEL}")
        if use_lora and not (SD_LORA_DIR / "adapter_config.json").is_file():
            raise FileNotFoundError(f"LoRA 目录无效: {SD_LORA_DIR}")

        module_name = "SD35_m_RL" if use_lora else "SD35_m"
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:
            raise RuntimeError(f"无法导入 {module_name}.py: {exc}") from exc
        if not use_lora:
            pipe = module.load_pipeline(str(SD_BASE_MODEL), SD_DEVICE, SD_DTYPE)
        else:
            pipe = module.load_pipeline_rl(
                str(SD_BASE_MODEL),
                str(SD_LORA_DIR),
                SD_DEVICE,
                SD_DTYPE,
            )
        _sd_module, _sd_pipe = module, pipe
        _sd_lora_loaded = use_lora
        return _sd_module, _sd_pipe


def _validate_category(top_cat: str, sub_cat: str) -> tuple[str, str] | None:
    cats = _categories()
    if top_cat not in cats:
        return None
    if sub_cat not in cats[top_cat]:
        return None
    return top_cat, sub_cat


def _upload_extension(file: FileStorage) -> str | None:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix in ALLOWED_UPLOAD_EXTENSIONS:
        return suffix
    return None


def _save_upload(file: FileStorage) -> Path:
    suffix = _upload_extension(file)
    if suffix is None:
        raise ValueError("仅支持 jpg、jpeg、png、webp 图片")
    out_path = UPLOAD_ROOT / f"{uuid.uuid4().hex}{suffix}"
    file.save(str(out_path))
    return out_path


def _condition_text(top_cat: str, sub_cat: str) -> str:
    return f"An image of {top_cat} {sub_cat}"


@app.get("/")
def index():
    return send_file(WEB_ROOT / "index.html")


@app.get("/pie.pdf")
def pie_pdf():
    if not PIE_PDF.is_file():
        return _json_error("pie.pdf 不存在", 404)
    return send_file(PIE_PDF, mimetype="application/pdf")


@app.get("/api/system/status")
def system_status():
    return jsonify(
        {
            "ok": True,
            "devices": {
                "reward": REWARD_DEVICE,
                "sd35": SD_DEVICE,
            },
            "dependencies": {
                "flask": _module_available("flask"),
                "PIL": _module_available("PIL"),
                "torch": _module_available("torch"),
                "transformers": _module_available("transformers"),
                "diffusers": _module_available("diffusers"),
                "peft": _module_available("peft"),
            },
            "models_loaded": {
                "reward": _reward_scorer is not None,
                "sd35": _sd_pipe is not None,
                "lora": _sd_lora_loaded,
            },
            "debug": {
                "base_sd_only": DEBUG,
            },
            "generation": {
                "steps": SD_STEPS, "width": SD_WIDTH, "height": SD_HEIGHT,
                "guidance_scale": SD_GUIDANCE_SCALE, "seed": SD_SEED,
            },
            "files": {
                "categories": {"path": str(CATE_JSON), "exists": CATE_JSON.is_file()},
                "dataset": {"path": str(DF_PRO_JSON), "exists": DF_PRO_JSON.is_file()},
                "reward_checkpoint": {"path": str(REWARD_CKPT), "exists": REWARD_CKPT.is_file()},
                "blip": {"path": BLIP_PRETRAINED_DIR, "exists": Path(BLIP_PRETRAINED_DIR).is_dir()},
                "sd_base": {"path": str(SD_BASE_MODEL), "exists": SD_BASE_MODEL.is_dir()},
                "lora": {"path": str(SD_LORA_DIR), "exists": (SD_LORA_DIR / "adapter_config.json").is_file()},
            },
        }
    )


@app.get("/api/categories")
def categories():
    cats = _categories()
    return jsonify(
        {
            "ok": True,
            "categories": cats,
            "top_count": len(cats),
            "sub_count": sum(len(v) for v in cats.values()),
        }
    )


@app.get("/api/dataset/overview")
def dataset_overview():
    cats = _categories()
    entries = _dataset_entries()
    top_counts = Counter(item["top_cat"] for item in entries if item.get("top_cat"))
    top_sub_pairs = {
        (item["top_cat"], item["sub_cat"])
        for item in entries
        if item.get("top_cat") and item.get("sub_cat")
    }
    top_categories = []
    for name, subcats in cats.items():
        top_categories.append(
            {
                "name": name,
                "sub_count": len(subcats),
                "sample_count": top_counts.get(name, 0),
                "subcategories": subcats,
            }
        )

    return jsonify(
        {
            "ok": True,
            "summary": {
                "top_categories": len(cats),
                "subcategories": sum(len(v) for v in cats.values()),
                "dataset_items": len(entries),
                "covered_top_sub_pairs": len(top_sub_pairs),
                "source_videos": 182,
                "raw_frames": "100k+",
                "filtered_images": "30k+",
            },
            "top_categories": top_categories,
            "dimensions": [
                {
                    "name": "Semantic relevance",
                    "label": "语义相关性",
                    "description": "图像内容是否清晰符合所选疗愈主题。",
                },
                {
                    "name": "Healing alignment",
                    "label": "疗愈匹配度",
                    "description": "视觉节奏、色彩和主体状态是否支持放松体验。",
                },
                {
                    "name": "Aesthetic quality",
                    "label": "美学质量",
                    "description": "画面是否清晰、稳定、协调且不过度杂乱。",
                },
            ],
            "pipeline": [
                "搜集疗愈性视觉主题并整理类别体系",
                "从 B 站、YouTube 长视频中检索、筛选和切帧",
                "去重后使用 QwenV3-7B 标注图像标题",
                "结合 LAION aesthetic、HPSv3 等质量模型筛选前 30%",
                "使用 SigLIP2 编码并按余弦相似度自动分类",
                "基于 VLM 打分结果蒸馏奖励模型并微调 SD3.5-m",
            ],
        }
    )


@app.get("/api/dataset/featured")
def dataset_featured():
    return jsonify({"ok": True, "items": _featured_items()})


@app.get("/media/featured/<int:item_id>")
def media_featured(item_id: int):
    path = _featured_path(item_id)
    if not path:
        return _json_error("图片不存在或不在白名单中", 404)
    return send_file(path)


@app.get("/media/generated/<path:filename>")
def media_generated(filename: str):
    candidate = (GENERATED_ROOT / filename).resolve()
    try:
        candidate.relative_to(GENERATED_ROOT.resolve())
    except ValueError:
        return _json_error("无效文件路径", 400)
    if not candidate.is_file():
        return _json_error("生成图片不存在", 404)
    return send_file(candidate)


@app.post("/api/reward/score")
def reward_score():
    image_file = request.files.get("image")
    top_cat = str(request.form.get("top_cat", "")).strip()
    sub_cat = str(request.form.get("sub_cat", "")).strip()

    if image_file is None or not image_file.filename:
        return _json_error("请上传一张图片", 400)
    valid_cat = _validate_category(top_cat, sub_cat)
    if valid_cat is None:
        return _json_error("请选择有效的大类和小类", 400)

    try:
        upload_path = _save_upload(image_file)
        from PIL import Image

        with Image.open(upload_path) as img:
            image = img.convert("RGB")
        text = _condition_text(top_cat, sub_cat)
        scorer = _get_reward_scorer()
        with _reward_infer_lock:
            out = scorer.forward_raw([image], [text])

        semantic = float(out.semantic.detach().float().cpu()[0].item())
        healing = float(out.healing.detach().float().cpu()[0].item())
        quality = float(out.quality.detach().float().cpu()[0].item())
        raw_score = float(out.score.detach().float().cpu()[0].item())

        weighted_score_0_120 = semantic + 2.0 * healing + quality

        return jsonify(
            {
                "ok": True,
                "condition_text": text,
                "upload_file": upload_path.name,
                "semantic": round(semantic, 4),
                "healing": round(healing, 4),
                "quality": round(quality, 4),
                "raw_score": round(raw_score, 4),
                "raw_score_0_90": round(raw_score, 4),
                "weighted_score": round(weighted_score_0_120, 4),
                "weighted_score_0_120": round(weighted_score_0_120, 4),
                "score_formula": "semantic + 2 * healing + quality",
            }
        )
    except Exception as exc:  # pragma: no cover - model env dependent
        return _json_error("打分失败", 500, str(exc))


@app.post("/api/sd35/generate")
def sd35_generate():
    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        return _json_error("请求 JSON 必须是对象", 400)
    prompt = str(payload.get("prompt") or "").strip()

    if not prompt:
        return _json_error("请输入 prompt", 400)

    if len(prompt) > 2000:
        return _json_error("prompt 过长，请控制在 2000 字符以内", 400)

    mode = payload.get("mode", "base_sd_only" if DEBUG else "lora")
    if mode not in ("base_sd_only", "lora"):
        return _json_error("mode 必须为 base_sd_only 或 lora", 400)

    effective_prompt = f"{prompt}, {SD_PROMPT_SUFFIXES[mode]}"
    try:
        gen_cfg = {
            "steps": SD_STEPS,
            "guidance_scale": SD_GUIDANCE_SCALE,
            "width": SD_WIDTH,
            "height": SD_HEIGHT,
            "max_sequence_length": SD_MAX_SEQUENCE_LENGTH,
            "seed": SD_SEED if SD_SEED else 0,
            "device": SD_DEVICE,
        }
        with _sd_infer_lock:
            module, pipe = _get_sd_pipeline(mode)
            # Protect adapter switching and inference together. Both modes share
            # one pipeline so the comparison does not duplicate the base model.
            adapter_context = pipe.transformer.disable_adapter() if _sd_lora_loaded and mode == "base_sd_only" else nullcontext()
            with adapter_context:
                image = module.generate_image(pipe, prompt=effective_prompt, gen_cfg=gen_cfg)

        filename = f"sd35_{int(time.time())}_{uuid.uuid4().hex[:8]}.png"
        out_path = GENERATED_ROOT / filename
        image.save(str(out_path))

        return jsonify(
            {
                "ok": True,
                "image_url": f"/media/generated/{filename}",
                "prompt": prompt,
                "effective_prompt": effective_prompt,
                "seed": SD_SEED,
                "steps": SD_STEPS,
                "guidance_scale": SD_GUIDANCE_SCALE,
                "width": SD_WIDTH,
                "height": SD_HEIGHT,
                "device": SD_DEVICE,
                "mode": mode,
                "lora": str(SD_LORA_DIR) if mode == "lora" else "",
            }
        )
    except Exception as exc:  # pragma: no cover - model env dependent
        return _json_error("生成失败", 500, str(exc))


def _port_available(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((WEB_HOST, port))
        except OSError:
            return False
    return True


def _select_port() -> int:
    for port in WEB_PORT_CANDIDATES:
        if _port_available(port):
            return port
    raise RuntimeError(f"无可用端口: {WEB_PORT_CANDIDATES}")


def _preload_models_on_startup() -> None:
    if PRELOAD_REWARD_ON_STARTUP:
        print(f"[startup] loading reward scorer on {REWARD_DEVICE} ...", flush=True)
        _get_reward_scorer()
        print("[startup] reward scorer loaded", flush=True)

    if PRELOAD_SD35_ON_STARTUP:
        sd_mode = "SD3.5-m base only" if DEBUG else "SD3.5-m + LoRA"
        print(f"[startup] loading {sd_mode} on {SD_DEVICE} ...", flush=True)
        _get_sd_pipeline()
        print(f"[startup] {sd_mode} loaded", flush=True)


def run_app() -> None:
    port = _select_port()
    _preload_models_on_startup()
    print(f"HealBench Web running at http://127.0.0.1:{port}")
    app.run(host=WEB_HOST, port=port, debug=False, threaded=True)


if __name__ == "__main__":
    run_app()
