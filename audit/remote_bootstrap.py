"""Print the offline Linux bootstrap plan. No network or provider access."""

import argparse
import hashlib
import json
from pathlib import Path
import re


_UV = "0.9.18"
_CUDA = {
    "torch": ("2.7.1+cu126", "e1a8465165708c2e2e90786ade8a3e1b1d01eca1f022792cd397caad9d8c21bc"),
    "torchvision": ("0.22.1+cu126", "b49a0e0c10680e8ee8cb703227640a4b6376d5a285fe73b3254f304707cd8d2f"),
}

# Linux CPython 3.11 closure of remote_package_linux.lock. Install with
# --no-deps, then check the graph, so missing pins cannot cause extra downloads.
_TRANSITIVE = """
nvidia-cuda-nvrtc-cu12==12.6.77
nvidia-cuda-runtime-cu12==12.6.77
nvidia-cuda-cupti-cu12==12.6.80
nvidia-cudnn-cu12==9.5.1.17
nvidia-cublas-cu12==12.6.4.1
nvidia-cufft-cu12==11.3.0.4
nvidia-curand-cu12==10.3.7.77
nvidia-cusolver-cu12==11.7.1.2
nvidia-cusparse-cu12==12.5.4.2
nvidia-cusparselt-cu12==0.6.3
nvidia-nccl-cu12==2.26.2
nvidia-nvtx-cu12==12.6.77
nvidia-nvjitlink-cu12==12.6.85
nvidia-cufile-cu12==1.11.1.6
triton==3.3.1
filelock==3.19.1
typing-extensions==4.15.0
setuptools==80.9.0
sympy==1.14.0
networkx==3.5
jinja2==3.1.6
fsspec==2025.9.0
mpmath==1.3.0
markupsafe==3.0.2
matplotlib==3.10.6
opencv-python==4.12.0.88
pyyaml==6.0.2
scipy==1.16.1
py-cpuinfo==9.0.0
polars==1.32.3
ultralytics-thop==2.0.16
contourpy==1.3.3
cycler==0.12.1
fonttools==4.59.2
kiwisolver==1.4.9
packaging==25.0
pyparsing==3.2.3
python-dateutil==2.9.0.post0
six==1.17.0
pytz==2025.2
tzdata==2025.2
docstring-parser==0.17.0
charset-normalizer==3.4.3
idna==3.10
urllib3==2.6.3
certifi==2025.8.3
tqdm==4.67.1
hf-xet==1.1.9
"""


def _recipe():
    here = Path(__file__)
    source = here.with_name("remote_bootstrap_linux.py").read_bytes()
    lock = here.with_name("remote_package_linux.lock").read_bytes()
    versions = {}
    direct = []
    for is_direct, text in ((True, lock.decode("ascii")), (False, _TRANSITIVE)):
        for line in text.splitlines():
            if not line or line.startswith("#"):
                continue
            if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*==\d+(?:\.\d+)+(?:\.post\d+|\+cu126)?", line):
                raise ValueError("invalid bootstrap pin")
            name, version = line.split("==")
            if name in versions or ("+" in version and name not in _CUDA):
                raise ValueError("duplicate or unsupported bootstrap pin")
            versions[name] = version
            if is_direct:
                direct.append(name)
    if set(direct) != {"torch", "torchvision", "timm", "ultralytics", "pillow", "numpy",
                       "pandas", "simple-parsing", "requests", "huggingface-hub",
                       "safetensors", "psutil"}:
        raise ValueError("review bootstrap dependency closure")
    wheels = {}
    for name, (version, digest) in _CUDA.items():
        if versions.get(name) != version:
            raise ValueError("unexpected cu126 pin")
        filename = f"{name}-{version.replace('+', '%2B')}-cp311-cp311-manylinux_2_28_x86_64.whl"
        wheels[name] = f"https://download-r2.pytorch.org/whl/cu126/{filename}#sha256={digest}"

    data = {
        "target": "linux-x86_64-gnu",
        "python_version": "3.11.14",
        "cuda": "12.6",
        "uv_version": _UV,
        "uv_sha256": "3332188fd8d96a68e5001409a52156dced910bf1bc41ec3066534cffcd46eb68",
        "sources": {
            "uv": ("https://files.pythonhosted.org/packages/31/91/"
                   "1042d0966a30e937df500daed63e1f61018714406ce4023c8a6e6d2dcf7c/"
                   f"uv-{_UV}-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"),
            "python": "https://github.com/astral-sh/python-build-standalone/releases/download/20251209/",
            "pypi": "https://pypi.org/simple",
            "cu126": wheels,
        },
        "versions": versions,
        "direct": direct,
        "download_bytes": 6 * 1024**3,
        "timeout_s": 900,
        "lock_sha256": hashlib.sha256(lock).hexdigest(),
        "builder_sha256": hashlib.sha256(here.read_bytes()).hexdigest(),
        "installer_sha256": hashlib.sha256(source).hexdigest(),
    }
    # Only hash the inputs: the venv path and the receipt are derived values.
    key = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    data.update(recipe_sha256=key, python=f".wdv3-env/{key}/bin/python")
    return data, source


def plan():
    return _recipe()[0]


def script():
    data, source = _recipe()
    return source.decode("utf-8") + f"\nmain({data!r})\n"


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(plan(), indent=2, sort_keys=True))
