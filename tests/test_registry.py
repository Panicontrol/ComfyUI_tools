import importlib.util
import re
import sys
from pathlib import Path

import pytest

import comfyui_tools

PACKAGE = Path(comfyui_tools.__file__).parent


def test_registry_is_not_empty():
    assert comfyui_tools.NODE_CLASS_MAPPINGS


def test_every_node_has_a_display_name():
    missing = set(comfyui_tools.NODE_CLASS_MAPPINGS) - set(
        comfyui_tools.NODE_DISPLAY_NAME_MAPPINGS
    )
    assert not missing


def test_node_contract():
    for node_id, node_class in comfyui_tools.NODE_CLASS_MAPPINGS.items():
        assert node_id.startswith("Tools"), node_id
        assert isinstance(node_class.INPUT_TYPES(), dict), node_id
        assert node_class.RETURN_TYPES, node_id
        assert callable(getattr(node_class, node_class.FUNCTION)), node_id
        assert node_class.CATEGORY.startswith("tools/"), node_id
        if hasattr(node_class, "RETURN_NAMES"):
            assert len(node_class.RETURN_NAMES) == len(node_class.RETURN_TYPES), node_id


def test_all_node_packs_are_discovered():
    categories = {
        node_class.CATEGORY for node_class in comfyui_tools.NODE_CLASS_MAPPINGS.values()
    }
    assert categories == {
        "tools/image",
        "tools/mask",
        "tools/text",
        "tools/logic",
        "tools/av",
        "tools/latent",
        "tools/video",
        "tools/shot",
    }


def test_every_file_that_defines_nodes_is_one_the_loader_takes():
    """The loader imports ``*_nodes`` modules only; a node file under another name loads nowhere, silently.
    (``_private`` modules are re-exported by a ``*_nodes`` module.)"""
    stray = [path.name for path in sorted(PACKAGE.glob("*.py"))
             if re.search(r"^NODE_CLASS_MAPPINGS\s*=", path.read_text(encoding="utf-8"), re.M)
             and not path.stem.endswith("_nodes") and not path.stem.startswith("_")]
    assert not stray, f"rename to *_nodes.py so the loader imports them: {stray}"


@pytest.mark.parametrize("node_id,name", [
    ("ToolsMiniMaxH3NoiseMask", "MiniMax H3 Noise Mask"),
    ("ToolsFILMInterpolate", "FILM Frame Interpolation (tools)"),
    ("ToolsUpscaleWithModelTiled", "Upscale With Model (tiled, tools)"),
])
def test_node_is_registered_the_way_comfyui_loads_the_pack(node_id, name):
    """ComfyUI imports the repository folder as a package and reads its two mappings."""
    root = PACKAGE.parent
    spec = importlib.util.spec_from_file_location("tools_pack_under_test", root / "__init__.py",
                                                  submodule_search_locations=[str(root)])
    pack = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = pack
    try:
        spec.loader.exec_module(pack)
        assert node_id in pack.NODE_CLASS_MAPPINGS
        assert pack.NODE_DISPLAY_NAME_MAPPINGS[node_id] == name
    finally:
        for key in [k for k in sys.modules if k == spec.name or k.startswith(spec.name + ".")]:
            del sys.modules[key]
