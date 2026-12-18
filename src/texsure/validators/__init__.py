"""TexSure validator package with lazy exports."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "validate_latex": "texsure.validators.latex",
    "validate_markdown": "texsure.validators.markdown",
    "validate_math_notation": "texsure.validators.math_notation",
    "evaluate_editorial": "texsure.validators.editorial",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(module_name)
    value = getattr(module, name)
    globals()[name] = value
    return value
