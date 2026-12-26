"""ARIA-style BrowserGym observations that retain actionable bid values."""

from __future__ import annotations

import re
from importlib import import_module
from typing import Any, Mapping


_FLAT_NODE = re.compile(
    r"^(?P<indent>[ \t]*)(?:\[(?P<bid>[^\]]+)\]\s+)?(?P<body>\S.*)$"
)


def _to_aria_lines(flattened_tree: str) -> str:
    """Convert BrowserGym's indented AXTree text to ARIA-like list syntax."""

    output: list[str] = []
    for raw_line in flattened_tree.splitlines():
        if not raw_line.strip():
            continue
        match = _FLAT_NODE.match(raw_line)
        if match is None:
            continue

        indentation = match.group("indent").replace("\t", "  ")
        body = match.group("body").strip()
        bid = match.group("bid")
        bid_text = f" [bid={bid}]" if bid else ""
        output.append(f"{indentation}- {body}{bid_text}")
    return "\n".join(output)


def aria_from_observation(
    observation: Mapping[str, Any],
    *,
    visible_only: bool = True,
    clickable: bool = True,
    max_chars: int | None = None,
) -> str:
    """Return compact ARIA-style text from a BrowserGym observation.

    BrowserGym's formatter supplies accessible roles, names, properties and
    ``bid`` identifiers. This function changes only the presentation: bids are
    rendered as ``[bid=...]`` so an agent can use them in BrowserGym actions.
    """

    if max_chars is not None and max_chars < 1:
        raise ValueError("max_chars must be positive or None")

    tree = observation.get("axtree_object")
    if tree is None:
        raise KeyError("BrowserGym observation has no 'axtree_object'")

    try:
        formatter = import_module("browsergym.utils.obs").flatten_axtree_to_str
    except (ModuleNotFoundError, AttributeError) as exc:
        raise ModuleNotFoundError(
            "ARIA generation requires BrowserGym. Install the benchmark-specific "
            "BrowserGym package, for example `pip install browsergym-miniwob`."
        ) from exc

    flattened = formatter(
        tree,
        extra_properties=observation.get("extra_element_properties", {}),
        with_clickable=clickable,
        filter_visible_only=visible_only,
    )
    aria = _to_aria_lines(flattened)
    return aria if max_chars is None else aria[:max_chars]

