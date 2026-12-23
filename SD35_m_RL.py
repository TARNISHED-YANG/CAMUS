from __future__ import annotations

from peft import PeftModel

import SD35_m

def attach_lora(pipe, lora_dir: str, device: str):
    """Attach once, then rebuild offload hooks around the wrapped transformer."""
    if isinstance(pipe.transformer, PeftModel):
        return pipe
    pipe.remove_all_hooks()
    pipe.to("cpu")
    try:
        pipe.transformer = PeftModel.from_pretrained(
            pipe.transformer,
            lora_dir,
            is_trainable=False,
        )
    finally:
        if device.startswith("cuda"):
            gpu_id = int(device.split(":", 1)[1]) if ":" in device else 0
            pipe.enable_model_cpu_offload(gpu_id=gpu_id)
    return pipe


def load_pipeline_rl(
    base_model_path: str,
    lora_dir: str,
    device: str,
    dtype_name: str,
):
    """Load SD3.5-medium with Flow-GRPO LoRA attached to the transformer."""
    pipe = SD35_m.load_pipeline(base_model_path, device, dtype_name)
    return attach_lora(pipe, lora_dir, device)


def generate_image(pipe, prompt: str, gen_cfg: dict):
    return SD35_m.generate_image(pipe, prompt, gen_cfg)
