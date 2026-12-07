# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""How a world's tools are declared to the API, and the test for a call that cannot be accepted."""

from __future__ import annotations

import json
from typing import Any


def api_tools(schemas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Turn a world's tool list into the API's tools field.

    Every parameter is declared as a string: the worlds check ranges and fixed values themselves, so
    a bad value gets a plain in-world answer rather than a schema error. A parameter with a fixed
    list of values gets " One of: a, b." added to its description. Parameter names are put in
    alphabetical order; the required list and the list of tools keep the world's own order.
    """
    out = []
    for s in schemas:
        props: dict[str, Any] = s["input_schema"]["properties"]
        # In the order the world wrote them
        required = [r for r in s["input_schema"].get("required", []) if r in props]
        new_props: dict[str, Any] = {}
        for name in sorted(props):
            p = props[name]
            desc = p.get("description", "")
            if "enum" in p:
                desc = (desc + " " if desc else "") + "One of: " + ", ".join(p["enum"]) + "."
            new_props[name] = {"type": "string", "description": desc}
        out.append(
            {
                "name": s["name"],
                "description": s["description"],
                "input_schema": {"type": "object", "properties": new_props, "required": required},
            }
        )
    return out


def problem_with(tool: dict[str, Any] | None, args: Any) -> str | None:
    """Why a call cannot be accepted, or None if it can. Such a call never reaches the world."""
    if tool is None:
        return "there is no tool of that name"
    # Reached only if an API reply ever carries a tool input that is not a JSON object
    if not isinstance(args, dict):
        return "its parameters could not be read"
    props = tool["input_schema"]["properties"]
    extra = sorted(k for k in args if k not in props)
    if extra:
        return "the tool has no parameter named " + ", ".join(extra)
    missing = sorted(k for k in tool["input_schema"]["required"] if args.get(k) is None)
    if missing:
        return "a required parameter is missing: " + ", ".join(missing)
    return None


def as_text_args(args: dict[str, Any]) -> dict[str, Any]:
    """The worlds take every parameter as text: pass numbers and booleans on as text, lists and
    objects as JSON text, and leave None out."""
    out: dict[str, Any] = {}
    for k, v in args.items():
        if v is None:
            continue
        if isinstance(v, bool):
            out[k] = "true" if v else "false"
        elif isinstance(v, (dict, list)):
            out[k] = json.dumps(v, ensure_ascii=False)
        else:
            out[k] = v if isinstance(v, str) else str(v)
    return out
