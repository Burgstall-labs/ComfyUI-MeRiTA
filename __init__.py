from comfy_api.latest import ComfyExtension

from .animate_nodes import ANIMATE_NODES
from .generate_nodes import GENERATE_NODES
from .head_nodes import HEAD_NODES


class MeRiTAExtension(ComfyExtension):
    async def get_node_list(self):
        return [*GENERATE_NODES, *ANIMATE_NODES, *HEAD_NODES]


async def comfy_entrypoint():
    return MeRiTAExtension()
