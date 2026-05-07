"""
Beginner-friendly environment checker for the FantasyID project.

What this script checks:
1) Python version (must be 3.10+)
2) PyTorch installation + version
3) CUDA availability (True/False)
4) GPU name (if CUDA is available)
5) ultralytics installation
6) OpenCV installation
7) Final summary of readiness
"""

import importlib
import platform
import sys


def check_python_version(missing):
    """Check if Python is version 3.10 or newer."""
    current = sys.version_info
    version_text = platform.python_version()
    ok = current >= (3, 10)
    print(f"Python version: {version_text} (>= 3.10 required) -> {ok}")
    if not ok:
        missing.append("Python 3.10+")


def check_torch_and_cuda(missing):
    """Check PyTorch installation, CUDA support, and GPU name."""
    try:
        torch = importlib.import_module("torch")
        print(f"PyTorch installed: True (version: {torch.__version__})")

        cuda_available = torch.cuda.is_available()
        print(f"CUDA available: {cuda_available}")

        if cuda_available:
            # GPU index 0 = first GPU in your system.
            gpu_name = torch.cuda.get_device_name(0)
            print(f"GPU name: {gpu_name}")
        else:
            print("GPU name: Not available (CUDA is False)")
    except ImportError:
        print("PyTorch installed: False")
        print("CUDA available: False")
        print("GPU name: Not available (PyTorch missing)")
        missing.append("torch")


def check_package(import_name, display_name, missing):
    """Generic package checker using import name and display label."""
    try:
        module = importlib.import_module(import_name)
        version = getattr(module, "__version__", "unknown")
        print(f"{display_name} installed: True (version: {version})")
    except ImportError:
        print(f"{display_name} installed: False")
        missing.append(display_name)


def main():
    missing = []

    print("=== FantasyID Environment Check ===")
    check_python_version(missing)
    check_torch_and_cuda(missing)
    check_package("ultralytics", "ultralytics", missing)
    check_package("cv2", "opencv-python", missing)

    print("\n=== Summary ===")
    if not missing:
        try:
            print("✅ Environment ready!")
        except UnicodeEncodeError:
            print("[OK] Environment ready!")
    else:
        try:
            print(f"❌ Missing: {', '.join(missing)}")
        except UnicodeEncodeError:
            print(f"[MISSING] {', '.join(missing)}")


if __name__ == "__main__":
    main()
