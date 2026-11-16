from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def command_version(command: str, args: list[str]) -> dict[str, object]:
    path = shutil.which(command)
    if path is None:
        return {"available": False, "path": None, "output": None}
    try:
        result = subprocess.run(
            [path, *args],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        output = (result.stdout or result.stderr).strip()
        return {
            "available": True,
            "path": path,
            "exit_code": result.returncode,
            "output": output[:4000],
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": True, "path": path, "error": str(exc)}


def main() -> None:
    commands = {
        "nvidia_smi": command_version("nvidia-smi", []),
        "nvcc": command_version("nvcc", ["--version"]),
        "docker": command_version("docker", ["version"]),
        "java": command_version("java", ["-version"]),
        "maven": command_version("mvn", ["-version"]),
        "git": command_version("git", ["--version"]),
    }
    packages = {}
    package_names = {
        "torch": "torch",
        "nanovllm": "nano-vllm",
        "transformers": "transformers",
        "flash_attn": "flash-attn",
        "triton": "triton",
        "xxhash": "xxhash",
        "pytest": "pytest",
    }
    for module_name, distribution_name in package_names.items():
        spec = importlib.util.find_spec(module_name)
        packages[module_name] = {"available": spec is not None}
        if spec is not None:
            try:
                packages[module_name]["version"] = importlib.metadata.version(
                    distribution_name
                )
            except importlib.metadata.PackageNotFoundError:
                packages[module_name]["version"] = None
    if packages["torch"]["available"]:
        import torch

        packages["torch"].update(
            {
                "version": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "cuda_version": torch.version.cuda,
            }
        )
        if torch.cuda.is_available():
            properties = torch.cuda.get_device_properties(0)
            packages["torch"].update(
                {
                    "gpu_name": properties.name,
                    "gpu_total_memory_bytes": properties.total_memory,
                    "gpu_capability": list(torch.cuda.get_device_capability(0)),
                }
            )

    report = {
        "schema_version": 1,
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": sys.version,
        "python_executable": sys.executable,
        "logical_cpus": os.cpu_count(),
        "commands": commands,
        "packages": packages,
    }
    output = PROJECT / "reports" / "environment.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
