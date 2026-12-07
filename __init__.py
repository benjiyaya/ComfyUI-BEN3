"""ComfyUI-BEN3 — background removal nodes for PramaLLC/BEN3 (MIT)."""
import os
import sys

try:  # loaded as a package by ComfyUI's custom-node loader
    from .ben3_nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
except ImportError:  # loaded by path (older loaders / standalone tests)
    _HERE = os.path.dirname(os.path.realpath(__file__))
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    from ben3_nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
