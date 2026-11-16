from __future__ import annotations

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
    for name in ("torch", "nanovllm", "pytest"):
        spec = importlib.util.find_spec(name)
        packages[name] = {"available": spec is not None}
    if packages["torch"]["available"]:
        import torch

        packages["torch"].update(
            {
                "version": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "cuda_version": torch.version.cuda,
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
