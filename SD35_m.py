
from __future__ import annotations

import torch
from diffusers import StableDiffusion3Pipeline


def _torch_dtype(dtype_name: str) -> torch.dtype:
    """
    Convert dtype string to PyTorch dtype.
    """
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }

    if dtype_name not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype_name}")

    return mapping[dtype_name]


def load_pipeline(
    base_model_path: str,
    device: str,
    dtype_name: str,
) -> StableDiffusion3Pipeline:
    """
    Load Stable Diffusion 3.5 Medium for RTX 4060 Laptop 8GB.

    Low-VRAM strategy:
    - Use FP16
    - Disable T5-XXL (text_encoder_3)
    - Disable tokenizer_3
    - Use CPU model offload
    - Do NOT move the whole pipeline to CUDA
    """

    compute_dtype = _torch_dtype(dtype_name)

    print("=" * 60)
    print("[SD3.5] Loading Stable Diffusion 3.5 Medium")
    print(f"[SD3.5] Model path : {base_model_path}")
    print(f"[SD3.5] Device     : {device}")
    print(f"[SD3.5] Dtype      : {compute_dtype}")
    print("[SD3.5] T5-XXL     : disabled")
    print("[SD3.5] CPU offload: enabled")
    print("=" * 60)

    # ---------------------------------------------------------
    # Load SD3.5 Medium
    #
    # text_encoder_3 is the large T5-XXL encoder.
    # It is disabled to reduce RAM / VRAM requirements.
    # ---------------------------------------------------------

    pipe = StableDiffusion3Pipeline.from_pretrained(
        base_model_path,
        torch_dtype=compute_dtype,
        text_encoder_3=None,
        tokenizer_3=None,
        local_files_only=True,
    )

    # ---------------------------------------------------------
    # IMPORTANT FOR RTX 4060 8GB
    #
    # Do NOT do:
    #
    #     pipe.to("cuda")
    #
    # That attempts to keep the complete SD3.5 pipeline in
    # VRAM and can easily cause CUDA out-of-memory.
    #
    # CPU model offload keeps inactive modules in system RAM
    # and moves them to the GPU only when required.
    # ---------------------------------------------------------

    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA device requested but torch.cuda.is_available() is False"
            )

        gpu_id = 0

        # Support cuda:0 / cuda:1 etc.
        if ":" in device:
            try:
                gpu_id = int(device.split(":", 1)[1])
            except ValueError:
                gpu_id = 0

        print(f"[SD3.5] Enabling model CPU offload -> cuda:{gpu_id}")

        pipe.enable_model_cpu_offload(
            gpu_id=gpu_id,
        )

    else:
        # CPU-only fallback.
        print("[SD3.5] CUDA not requested; pipeline will run on CPU.")

    print("=" * 60)
    print("[SD3.5] Pipeline loaded successfully")

    if torch.cuda.is_available():
        gpu_id = 0

        if device.startswith("cuda") and ":" in device:
            try:
                gpu_id = int(device.split(":", 1)[1])
            except ValueError:
                gpu_id = 0

        props = torch.cuda.get_device_properties(gpu_id)

        total_vram = props.total_memory / (1024 ** 3)
        allocated_vram = torch.cuda.memory_allocated(gpu_id) / (1024 ** 3)
        reserved_vram = torch.cuda.memory_reserved(gpu_id) / (1024 ** 3)

        print(f"[SD3.5] GPU        : {props.name}")
        print(f"[SD3.5] Total VRAM : {total_vram:.2f} GB")
        print(f"[SD3.5] Allocated  : {allocated_vram:.2f} GB")
        print(f"[SD3.5] Reserved   : {reserved_vram:.2f} GB")

    print("=" * 60)

    return pipe


def generate_image(pipe, prompt: str, gen_cfg: dict):
    """Generate with the base pipeline or a pipeline with LoRA attached."""
    seed = int(gen_cfg.get("seed", 0))
    device = str(gen_cfg.get("device", "cuda:0"))
    gen_device = device if device.startswith("cuda") and torch.cuda.is_available() else "cpu"
    generator = torch.Generator(device=gen_device).manual_seed(seed)
    return pipe(
        prompt=prompt,
        prompt_2=prompt,
        prompt_3=prompt,
        num_inference_steps=int(gen_cfg.get("steps", 20)),
        guidance_scale=float(gen_cfg.get("guidance_scale", 4.5)),
        width=int(gen_cfg.get("width", 512)),
        height=int(gen_cfg.get("height", 512)),
        max_sequence_length=int(gen_cfg.get("max_sequence_length", 77)),
        generator=generator,
    ).images[0]
