"""Save Python, torch/CUDA, GPU, and installed-package state for reproducibility."""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import ctypes

import torch

PROJECT = Path(__file__).resolve().parents[1]


def hardware_snapshot() -> dict:
    cpu_name = platform.processor()
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                cpu_name = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass

    memory = {"total_bytes": None, "available_bytes": None}
    if sys.platform == "win32":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            memory = {"total_bytes": status.ullTotalPhys, "available_bytes": status.ullAvailPhys}
    return {"cpu_name": cpu_name, "logical_processors": os.cpu_count(), "memory": memory}


def main():
    result = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version,compute_cap",
                             "--format=csv,noheader"], capture_output=True, text=True)
    bundled_java = PROJECT / "tools/jre/bin/java.exe"
    java = str(bundled_java) if bundled_java.is_file() else shutil.which("java")
    java_version = subprocess.run([java, "-version"], capture_output=True, text=True).stderr.strip() if java else None
    disk = shutil.disk_usage(PROJECT)
    snapshot = {"python": sys.version, "python_executable": sys.executable,
                "platform": platform.platform(), "torch": torch.__version__,
                "torchvision": __import__("torchvision").__version__,
                "torch_cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
                "java_version": java_version,
                "hardware": hardware_snapshot(),
                "workspace_disk": {"total_bytes": disk.total, "free_bytes": disk.free},
                "cuda_devices": [{"name": torch.cuda.get_device_name(i),
                                  "memory_bytes": torch.cuda.get_device_properties(i).total_memory}
                                 for i in range(torch.cuda.device_count())],
                "nvidia_smi": result.stdout.strip() if result.returncode == 0 else result.stderr.strip()}
    output = PROJECT / "environment"
    output.mkdir(exist_ok=True)
    (output / "environment.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True)
    (output / "pip-freeze.txt").write_text(freeze.stdout, encoding="utf-8")
    print(json.dumps(snapshot, indent=2))


if __name__ == "__main__":
    main()
