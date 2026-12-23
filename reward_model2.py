from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BlipForImageTextRetrieval, BlipProcessor


@dataclass
class RewardOutputV3:
    semantic: torch.Tensor  # [B]
    healing: torch.Tensor  # [B]
    quality: torch.Tensor  # [B]
    score: torch.Tensor  # [B] = semantic + healing + quality


def _resolve_local_files_only(explicit: Optional[bool]) -> bool:
    """默认仅使用本地缓存，避免离线环境仍去访问 Hugging Face Hub。"""
    if explicit is not None:
        return explicit
    env = os.environ.get("BLIP_LOCAL_FILES_ONLY", "").strip().lower()
    if env in ("0", "false", "no"):
        return False
    if env in ("1", "true", "yes"):
        return True
    return True


def _resolve_pretrained_path_for_from_pretrained(
    repo_id_or_path: str,
    local_only: bool,
) -> str:
    """
    传给 `from_pretrained` 的字符串：本地目录或 Hub repo id。

    离线时（local_only=True）必须把 Hub id 解析成**本地 snapshot 目录**；否则部分
    transformers 版本仍会对 huggingface.co 发 HEAD（即使用 local_files_only=True）。

    可选环境变量：BLIP_PRETRAINED_DIR — 直接指向已含 config.json 的模型目录（优先级最高）。
    """
    rid = repo_id_or_path
    if os.path.isdir(rid) and os.path.isfile(os.path.join(rid, "config.json")):
        return os.path.abspath(rid)
    override = os.environ.get("BLIP_PRETRAINED_DIR", "").strip()
    if override and os.path.isdir(override) and os.path.isfile(
        os.path.join(override, "config.json")
    ):
        return os.path.abspath(override)
    if not local_only:
        return rid
    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:
        raise RuntimeError(
            "离线加载 BLIP 需要 huggingface_hub（pip install huggingface_hub）。"
        ) from e
    try:
        return snapshot_download(rid, local_files_only=True)
    except Exception as e:
        raise RuntimeError(
            f"离线未找到 {rid!r} 的本地快照。可设置 BLIP_PRETRAINED_DIR 指向含 config.json 的目录。"
            f" 原始错误: {e}"
        ) from e


def _from_pretrained_local_files_kw(pretrained_src: str, local_only: bool) -> bool:
    """传给 Transformers 的 local_files_only：本地目录时强制 True。"""
    if os.path.isdir(pretrained_src) and os.path.isfile(
        os.path.join(pretrained_src, "config.json")
    ):
        return True
    return bool(local_only)


def _make_mlp(in_dim: int, hidden_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, hidden_dim // 2),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim // 2, 1),
    )


class BLIPRewardModelV2(nn.Module):
    """
    三头可解释奖励模型（语义/疗愈/质量）：
    - Backbone：BLIP ITM 表征（vision/text CLS token）
    - 融合：concat(img, txt, img*txt)
    - 3 个独立回归头，各自预测 component 分数
    - 最终：score = semantic + healing + quality
    """

    def __init__(
        self,
        blip_name: str = "Salesforce/blip-itm-base-coco",
        hidden_dim: int = 512,
        dropout: float = 0.1,
        semantic_scale: float = 30.0,
        healing_scale: float = 30.0,
        quality_scale: float = 30.0,
        local_files_only: Optional[bool] = None,
    ) -> None:
        super().__init__()
        _local = _resolve_local_files_only(local_files_only)
        pretrained_src = _resolve_pretrained_path_for_from_pretrained(blip_name, _local)
        lf_kw = _from_pretrained_local_files_kw(pretrained_src, _local)
        self.backbone = BlipForImageTextRetrieval.from_pretrained(
            pretrained_src,
            local_files_only=lf_kw,
        )
        proj_dim = self.backbone.config.image_text_hidden_size

        fused_dim = proj_dim * 3
        self.input_ln = nn.LayerNorm(fused_dim)

        self.head_sem = _make_mlp(fused_dim, hidden_dim, dropout)
        self.head_heal = _make_mlp(fused_dim, hidden_dim, dropout)
        self.head_qual = _make_mlp(fused_dim, hidden_dim, dropout)

        self.semantic_scale = float(semantic_scale)
        self.healing_scale = float(healing_scale)
        self.quality_scale = float(quality_scale)

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,  # kept for API compatibility
    ) -> RewardOutputV3:
        vision_outputs = self.backbone.vision_model(pixel_values=pixel_values)
        text_outputs = self.backbone.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        image_embeds = vision_outputs.last_hidden_state  # [B, Limg, D]
        text_embeds = text_outputs.last_hidden_state  # [B, Ltxt, D]

        # CLS token（主流做法：用位置 0 token 作为全局语义表征）
        img_feat = F.normalize(self.backbone.vision_proj(image_embeds[:, 0, :]), dim=-1)
        txt_feat = F.normalize(self.backbone.text_proj(text_embeds[:, 0, :]), dim=-1)

        fused = torch.cat([img_feat, txt_feat, img_feat * txt_feat], dim=-1)  # [B, 3*proj]
        x = self.input_ln(fused)

        sem_raw = self.head_sem(x).squeeze(-1)
        heal_raw = self.head_heal(x).squeeze(-1)
        qual_raw = self.head_qual(x).squeeze(-1)

        # 约束到各自分量范围（与 labels 范围一致更稳）
        semantic = torch.sigmoid(sem_raw) * self.semantic_scale
        healing = torch.sigmoid(heal_raw) * self.healing_scale
        quality = torch.sigmoid(qual_raw) * self.quality_scale

        score = semantic + healing + quality
        return RewardOutputV3(
            semantic=semantic,
            healing=healing,
            quality=quality,
            score=score,
        )


def _blip_debug_enabled() -> bool:
    return os.environ.get("BLIP_REWARD_DEBUG", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _blip_debug_interval() -> int:
    try:
        return max(1, int(os.environ.get("BLIP_REWARD_DEBUG_INTERVAL", "1")))
    except ValueError:
        return 1


def _blip_debug_print_this_rank() -> bool:
    """多卡时默认只让 LOCAL_RANK==0 打印，避免同一条被打印 4 遍；设 BLIP_REWARD_DEBUG_ALL_RANKS=1 则每进程都打。"""
    if os.environ.get("BLIP_REWARD_DEBUG_ALL_RANKS", "").strip().lower() in (
        "1",
        "true",
        "yes",
    ):
        return True
    lr = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
    try:
        return int(lr) == 0
    except ValueError:
        return True


class BLIPRewardScorerV2:
    """推理封装：`score` 返回与训练时一致的总分 `semantic + healing + quality`（各分量约 0–30，总和约 0–90）。

    调试：须 ``export BLIP_REWARD_DEBUG=1``（默认不打印）。
    ``BLIP_REWARD_DEBUG_INTERVAL``：每隔几次 forward 打一行；多卡默认仅 ``LOCAL_RANK=0`` 打印，
    需要每卡都打时设 ``BLIP_REWARD_DEBUG_ALL_RANKS=1``。建议同时 ``export PYTHONUNBUFFERED=1``。
    """

    def __init__(
        self,
        blip_name: str = "Salesforce/blip-itm-base-coco",
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
        ckpt_path: Optional[str] = None,
        local_files_only: Optional[bool] = None,
    ) -> None:
        self.device = device
        _local = _resolve_local_files_only(local_files_only)
        pretrained_src = _resolve_pretrained_path_for_from_pretrained(blip_name, _local)
        lf_kw = _from_pretrained_local_files_kw(pretrained_src, _local)
        self.processor = BlipProcessor.from_pretrained(
            pretrained_src,
            local_files_only=lf_kw,
            use_fast=False
        )
        self.model = BLIPRewardModelV2(
            blip_name=pretrained_src,
            local_files_only=_local,
        ).to(device=device, dtype=dtype)
        if ckpt_path:
            ckpt = torch.load(ckpt_path, map_location=device)
            state = ckpt.get("model_state_dict", ckpt)
            self.model.load_state_dict(state, strict=False)
        self.model.eval()
        self._debug_forward_count = 0

    @torch.no_grad()
    def forward_raw(self, images, texts: list[str]) -> RewardOutputV3:
        """单次前向，返回三头原始分（约 0–30）及 score=semantic+healing+quality（约 0–90）。"""
        batch = self.processor(
            images=images,
            text=texts,
            return_tensors="pt",
            padding=True,
        ).to(self.device)
        out = self.model(
            pixel_values=batch["pixel_values"],
            input_ids=batch["input_ids"],
            attention_mask=batch.get("attention_mask"),
        )
        self._maybe_debug_log_components(out, "forward_raw()")
        return out

    def _maybe_debug_log_components(self, out: RewardOutputV3, tag: str) -> None:
        """设置 BLIP_REWARD_DEBUG=1 时打印三头原始分（约 0–30）及总分；BLIP_REWARD_DEBUG_INTERVAL 控制每隔几次 forward 打一次。"""
        if not _blip_debug_enabled():
            return
        if not _blip_debug_print_this_rank():
            return
        self._debug_forward_count += 1
        if self._debug_forward_count % _blip_debug_interval() != 0:
            return
        sem = out.semantic.detach().float().cpu()
        heal = out.healing.detach().float().cpu()
        qual = out.quality.detach().float().cpu()
        tot = out.score.detach().float().cpu()
        n = sem.numel()
        print(
            f"[BLIP_REWARD_DEBUG] {tag} batch={n} "
            f"semantic(mean/min/max)={sem.mean():.3f}/{sem.min():.3f}/{sem.max():.3f} "
            f"healing(mean/min/max)={heal.mean():.3f}/{heal.min():.3f}/{heal.max():.3f} "
            f"quality(mean/min/max)={qual.mean():.3f}/{qual.min():.3f}/{qual.max():.3f} "
            f"score_total(mean)={tot.mean():.3f}",
            flush=True,
        )

    @torch.no_grad()
    def score(self, images, texts: list[str]) -> torch.Tensor:
        out = self.forward_raw(images, texts)
        return out.score

    @torch.no_grad()
    def score_weighted(
        self,
        images,
        texts: list[str],
        w_semantic: float = 1.0,
        w_healing: float = 2.0,
        w_quality: float = 1.0,
        normalize_weights: bool = True,
    ) -> torch.Tensor:
        """
        三头加权和。默认 semantic : healing : quality = 1 : 2 : 1。

        - normalize_weights=True：返回 (w_s*S + w_h*H + w_q*Q) / (w_s+w_h+w_q)，量级与单头相近（约 0–30）。
        - normalize_weights=False：返回 w_s*S + w_h*H + w_q*Q（与简单相加同量纲时权重需自行把握）。
        """
        out = self.forward_raw(images, texts)
        s = out.semantic
        h = out.healing
        q = out.quality
        if normalize_weights:
            denom = w_semantic + w_healing + w_quality
            denom = denom if denom > 0 else 1.0
            return (w_semantic * s + w_healing * h + w_quality * q) / denom
        return w_semantic * s + w_healing * h + w_quality * q


def main() -> None:
    # 只做结构自检（需要 torch + transformers 在线/本地缓存）
    from PIL import Image
    import numpy as np

    blip_name = "Salesforce/blip-itm-base-coco"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = BLIPRewardModelV2(blip_name=blip_name).to(device)
    model.eval()

    dummy_img = Image.fromarray(
        np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    ).convert("RGB")
    texts = ["A photo of a flower field with calm healing atmosphere."]
    processor = BlipProcessor.from_pretrained(blip_name)
    batch = processor(
        images=[dummy_img], text=texts, return_tensors="pt", padding=True
    ).to(device)

    with torch.no_grad():
        out = model(
            pixel_values=batch["pixel_values"],
            input_ids=batch["input_ids"],
            attention_mask=batch.get("attention_mask"),
        )
    print(
        f"semantic={out.semantic.item():.2f} healing={out.healing.item():.2f} "
        f"quality={out.quality.item():.2f} score={out.score.item():.2f}"
    )


if __name__ == "__main__":
    main()
