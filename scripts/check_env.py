"""Check that Python, PyTorch, the GPU and the main libraries are ready.

Run from the project folder:
    .venv\\Scripts\\python scripts\\check_env.py
"""

import importlib
import platform
import sys


def version_of(package_name: str) -> str:
    """Return a package's version, or 'not installed'."""
    try:
        module = importlib.import_module(package_name)
        return getattr(module, "__version__", "unknown")
    except ImportError:
        return "not installed"


def main() -> None:
    print("=== System ===")
    print(f"Python         : {sys.version.split()[0]} ({sys.executable})")
    print(f"OS             : {platform.system()} {platform.release()}")

    print("\n=== Libraries ===")
    for name in ("torch", "torchvision", "ultralytics", "cv2", "gradio", "imageio_ffmpeg"):
        label = "opencv" if name == "cv2" else name
        print(f"{label:<15}: {version_of(name)}")

    print("\n=== GPU ===")
    try:
        import torch
    except ImportError:
        print("PyTorch is not installed, so the GPU can't be checked.")
        return

    if not torch.cuda.is_available():
        print("CUDA available: False  ->  training and detection will run on the CPU (slow).")
        print("Common causes: CPU-only PyTorch was installed, or the NVIDIA driver is missing.")
        return

    props = torch.cuda.get_device_properties(0)
    print("CUDA available: True")
    print(f"GPU name      : {props.name}")
    print(f"GPU memory    : {props.total_memory / 1024**3:.1f} GB")
    print(f"CUDA (torch)  : {torch.version.cuda}")

    # Small test: multiply two matrices on the GPU to confirm it really works.
    a = torch.randn(1024, 1024, device="cuda")
    b = torch.randn(1024, 1024, device="cuda")
    (a @ b).sum().item()
    print("GPU test      : passed")


if __name__ == "__main__":
    main()
