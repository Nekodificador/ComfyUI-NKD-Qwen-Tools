from typing_extensions import override
from comfy_api.latest import ComfyExtension, io
from .nodes import NKDQwenPresampling, NKDQwenPostsampling
from .reference import NKDQwenReferenceControl

WEB_DIRECTORY = "./js"

_NODES = [NKDQwenPresampling, NKDQwenPostsampling, NKDQwenReferenceControl]


class NKDQwenToolsExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return _NODES


async def comfy_entrypoint() -> NKDQwenToolsExtension:
    return NKDQwenToolsExtension()


# Legacy mappings required for custom_nodes/ discovery
NODE_CLASS_MAPPINGS = {n.define_schema().node_id: n for n in _NODES}
NODE_DISPLAY_NAME_MAPPINGS = {n.define_schema().node_id: n.define_schema().display_name for n in _NODES}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
