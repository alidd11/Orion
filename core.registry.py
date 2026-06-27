"""
core/registry.py — tool registry.
"""

import logging
logger = logging.getLogger(__name__)
_registry = {}


def register(*, name, description, input_schema, handler,
             requires_confirmation=False):
    _registry[name] = {
        "schema": {
            "name": name,
            "description": description,
            "input_schema": input_schema,
        },
        "handler": handler,
        "requires_confirmation": requires_confirmation,
    }
    logger.debug("Registered tool: %s", name)


def get_schemas():
    return [e["schema"] for e in _registry.values()]


def dispatch(name, inputs):
    if name not in _registry:
        return f"[Tool error: '{name}' not found]"
    try:
        return str(_registry[name]["handler"](**inputs))
    except Exception as e:
        logger.error("Tool '%s' failed: %s", name, e)
        return f"[Tool error: '{name}' failed — {e}]"


def requires_confirmation(name):
    return _registry.get(name, {}).get("requires_confirmation", False)
