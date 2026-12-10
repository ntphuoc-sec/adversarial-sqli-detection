#optional, dont use this file if you don't want to support GPU inference
"""Select a torch device for Day 5 pipelines (CNN inference only).

Design choice: GPU-only if a usable GPU backend exists, otherwise CPU.

If you ever need a throughput benchmark on a larger model, revisit this
decision — but for T14 this is the right trade-off.
"""
from __future__ import annotations

from typing import Tuple

_VALID_PREFS = ("auto", "cpu", "cuda", "mps")


def _import_torch():
    try:
        import torch  # noqa: PLC0415
    except ImportError:
        return None
    return torch


def select_device(prefer: str = "auto") -> Tuple[str, str]:
    """Return (device_str, human_reason). Never raises; falls back to CPU."""
    prefer = (prefer or "auto").lower()
    if prefer not in _VALID_PREFS:
        return "cpu", f"unknown prefer={prefer!r}; falling back to CPU"

    torch = _import_torch()
    if torch is None:
        return "cpu", "torch is not installed; using CPU"

    if prefer == "cpu":
        return "cpu", "user requested CPU"

    if prefer == "cuda":
        if torch.cuda.is_available():
            try:
                name = torch.cuda.get_device_name(0)
            except Exception:  # noqa: BLE001
                name = "<unknown>"
            return "cuda", f"user requested CUDA; device0={name}"
        return "cpu", (
            "user requested CUDA but torch.cuda.is_available() is False; "
            "falling back to CPU (see cuda_diagnostic())"
        )

    if prefer == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps", "user requested MPS and it is available"
        return "cpu", "user requested MPS but it is not available; falling back to CPU"

    # auto
    if torch.cuda.is_available():
        try:
            name = torch.cuda.get_device_name(0)
            free, total = torch.cuda.mem_get_info(0)
            mem = f"{free / 1e9:.1f}/{total / 1e9:.1f} GB free"
        except Exception:  # noqa: BLE001
            name, mem = "<unknown>", "memory info unavailable"
        return "cuda", f"CUDA available ({name}, {mem}); GPU-only mode"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps", "MPS available; GPU-only mode"
    return "cpu", "no GPU backend available; using CPU"


def cuda_diagnostic() -> str:
    """Explain in one string why CUDA is or isn't usable."""
    torch = _import_torch()
    if torch is None:
        return "torch not installed"
    lines = [
        f"torch={torch.__version__}",
        f"torch.cuda.is_available()={torch.cuda.is_available()}",
    ]
    if torch.cuda.is_available():
        lines.append(f"device_count={torch.cuda.device_count()}")
        try:
            lines.append(f"device0={torch.cuda.get_device_name(0)}")
        except Exception:  # noqa: BLE001
            pass
    elif "+cpu" in torch.__version__:
        lines.append(
            "This is a CPU-only torch build. To use the discrete GPU, install "
            "a CUDA build, e.g.:"
        )
        lines.append(
            "  pip install --upgrade --force-reinstall torch "
            "--index-url https://download.pytorch.org/whl/cu121"
        )
        lines.append(
            "Match cuXXX to your NVIDIA driver; run `nvidia-smi` to check."
        )
    return "\n".join(lines)


__all__ = ["select_device", "cuda_diagnostic"]

# -----------------
#chỉnh thêm các file sau nếu muốn chạy file này
#
# file: src/rl/train_policy.py
# python
# # Thêm import cạnh các import src.* hiện có
# from src.utils.device import cuda_diagnostic, select_device

# # Trong main(), thêm argument:
# parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"],
#                     help="auto: GPU nếu có, fallback CPU; cpu/cuda/mps: ép cứng")

# # Thay 2 dòng:
# #   predictor = CNNPredictor(args.checkpoint)
# #   checkpoint_md5 = _file_md5(args.checkpoint)
# # bằng:
# device_str, device_reason = select_device(args.device)
# print(f"[device] {device_str} — {device_reason}")
# if device_str == "cpu" and args.device == "cuda":
#     print(cuda_diagnostic())
# predictor = CNNPredictor(args.checkpoint, device=device_str)
# checkpoint_md5 = _file_md5(args.checkpoint)

# # Trong JSON policy output, thêm 1 dòng:
# "device": device_str,

# file: src/rl/build_adversarial_set.py
# Tương tự:

# python
# from src.utils.device import cuda_diagnostic, select_device

# parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])

# # Thay:
# #   predictor = CNNPredictor(args.checkpoint)
# # bằng:
# device_str, device_reason = select_device(args.device)
# print(f"[device] {device_str} — {device_reason}")
# if device_str == "cpu" and args.device == "cuda":
#     print(cuda_diagnostic())
# predictor = CNNPredictor(args.checkpoint, device=device_str)

# # Trong JSON output, thêm:
# "device": device_str,

# -----------------