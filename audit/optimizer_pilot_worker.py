"""Memory-bounded harness around the real optimizer queue worker."""

import importlib
from pathlib import Path
import os
import sys
from types import ModuleType

from Scripts.optimizer_queue_worker import main
from Scripts.workflow_api import runtime_module


def load_network(target):
    """Keep the original FP32 values; allocate once instead of copying a second model."""
    import torch
    import timm
    from safetensors.torch import load_file

    torch.set_num_threads(3)
    checkpoint = target / "model.safetensors"
    with torch.device("meta"):
        model = timm.create_model(f"local-dir:{target}", pretrained=False).eval()
    state = load_file(checkpoint, device="cpu", backend="pread")
    model.load_state_dict(state, strict=True, assign=True)
    if any(tensor.is_meta for tensor in (*model.parameters(), *model.buffers())):
        raise RuntimeError("Huge has buffers absent from the checkpoint")
    if any(value.dtype != torch.float32 for value in model.parameters()):
        raise RuntimeError("Huge checkpoint is not consistently FP32")
    return model


if __name__ == "__main__":
    package = runtime_module().__package__
    resources = importlib.import_module(package + ".Scripts.tagger_resources")
    resources.load_network = load_network
    # Provide only ComfyUI's temp directory seam when the standalone package
    # has no folder_paths. The real Transformers child and worker remain in use.
    if importlib.util.find_spec("folder_paths") is None:
        folders = ModuleType("folder_paths")
        folders.get_temp_directory = lambda: os.environ["WDV3_PILOT_TEMP"]
        sys.modules["folder_paths"] = folders
    main(Path(sys.argv[1]))
