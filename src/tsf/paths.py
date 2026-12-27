"""Path expansion for configs and roots.

Configs and scripts may name roots as environment variables (``${TSF_RUNS}``, ``${TSF_DATA}``,
``${TSF_COMPANION_RUNS}``, ``${TSF_COMPANION_CODE}``) so that the released code base carries no
machine-specific path. ``expand`` resolves them; a string with no ``$`` is returned unchanged, so an
absolute path behaves exactly as before. An unresolved variable is an error, never a silent literal.
"""
from __future__ import annotations

import os
import re

_UNRESOLVED = re.compile(r"\$\{?[A-Za-z_][A-Za-z0-9_]*\}?")


def expand(obj):
    """Expand ``$VAR``/``${VAR}`` in every string of a loaded config (dicts and lists recursively)."""
    if isinstance(obj, str):
        if "$" not in obj:
            return obj
        out = os.path.expandvars(obj)
        left = _UNRESOLVED.search(out)
        if left:
            raise SystemExit(f"unset environment variable {left.group(0)} in {obj!r} (see EXPERIMENTS.md, Environment)")
        return out
    if isinstance(obj, dict):
        return {k: expand(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [expand(v) for v in obj]
    return obj
