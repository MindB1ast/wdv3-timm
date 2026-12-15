"""ComfyUI custom-node entry point."""
from .comfy_nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from importlib.util import find_spec

WEB_DIRECTORY = "./web"

if find_spec("comfy_api") is not None:
    from .comfy_ui_nodes import NODE_CLASSES
    for node in NODE_CLASSES:
        schema = node.GET_SCHEMA()
        NODE_CLASS_MAPPINGS[schema.node_id] = node
        NODE_DISPLAY_NAME_MAPPINGS[schema.node_id] = schema.display_name

from .comfy_preflight import register_preflight
register_preflight(NODE_CLASS_MAPPINGS)

try:
    from server import PromptServer
    from .comfy_manager import register
    register(PromptServer.instance)
except ImportError:
    pass
except Exception as exc:
    import logging
    logging.warning("WDV3 Manager unavailable: %s", exc)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
