"""Offline preflight. Check the loaded runtime, not just package metadata."""

import importlib.metadata as md
import json
import sys
from pathlib import Path

import torch


def inspect():
    expected = {
        "python": "3.11",
        "torch_runtime": "2.10.0+cu128",
        "cuda": "12.8",
        "cudnn": 91002,
        "cuda_available": True,
        "matmul_tf32": False,
        "cudnn_tf32": True,
    }
    versions = {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "torch_runtime": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available() and torch.cuda.device_count() > 0,
        "cudnn": torch.backends.cudnn.version(),
        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
    }
    for line in Path(__file__).with_name("requirements.txt").read_text().splitlines():
        if "==" in line:
            name, requirement = line.split("==")
            expected[name] = requirement
            try:
                versions[name] = md.version(name)
            except md.PackageNotFoundError:
                versions[name] = None
    if versions["cuda_available"]:
        versions["gpu"] = torch.cuda.get_device_name(0)
    mismatch = {
        k: {"expected": v, "actual": versions[k]}
        for k, v in expected.items()
        if versions[k] != v
    }
    return {"loaded": versions, "mismatches": mismatch}


if __name__ == "__main__":
    status = inspect()
    print(json.dumps(status, indent=2))
    raise SystemExit(int(bool(status["mismatches"])))
