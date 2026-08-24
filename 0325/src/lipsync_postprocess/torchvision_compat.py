from __future__ import annotations

import sys
import types


def install_torchvision_compat() -> None:
    """Provide torchvision.transforms.functional_tensor for newer torchvision.

    Some basicsr/GFPGAN releases still import the removed
    ``torchvision.transforms.functional_tensor`` module. Newer torchvision keeps
    the implementation in ``torchvision.transforms.functional``. This small shim
    mirrors the symbols needed by basicsr without pinning an old torchvision.
    """

    module_name = "torchvision.transforms.functional_tensor"
    if module_name in sys.modules:
        return

    try:
        from torchvision.transforms import functional as functional
    except Exception:
        return

    shim = types.ModuleType(module_name)
    for name in dir(functional):
        if not name.startswith("__"):
            setattr(shim, name, getattr(functional, name))
    sys.modules[module_name] = shim

