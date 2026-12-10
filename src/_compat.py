"""Compatibility shim for torch-geometric on Python >= 3.14.

PyG 2.8.x calls ``typing._eval_type(value, globals, None)``. Python 3.15 made
``type_params`` a required positional argument, so building any ``MessagePassing``
layer raises::

    TypeError: _eval_type() missing 1 required positional argument: 'type_params'

Importing this module (before importing any PyG layer) restores the old behaviour
for the 3-argument call. On older Pythons the shim is a no-op.
"""
import inspect
import typing

_original = typing._eval_type

try:
    _needs_patch = "type_params" in inspect.signature(_original).parameters
except (TypeError, ValueError):  # pragma: no cover - builtins without a signature
    _needs_patch = False


if _needs_patch:
    def _eval_type_compat(t, globalns, localns=None, type_params=None, *args, **kwargs):
        try:
            return _original(t, globalns, localns,
                             type_params if type_params is not None else ())
        except TypeError:
            return _original(t, globalns, localns)

    typing._eval_type = _eval_type_compat
