"""Render a retrieved subgraph to a self-contained, offline HTML snippet.

Uses pyvis with `cdn_resources="in_line"` so the vis-network JS is inlined into
the HTML — no network access needed at render time. Seed entities (the vector
hits) are highlighted so you can see how the graph expansion fanned out from them.
"""
from __future__ import annotations

from pyvis.network import Network

from src.profile import active

# Color per node type, from the active profile (explicit overrides + a palette
# fallback for any type the profile doesn't name).
TYPE_COLORS = active().viz_colors()
SEED_BORDER = "#DE350B"  # red ring around vector-hit seed entities


def render_subgraph_html(nodes: list[dict], edges: list[dict],
                         height: str = "520px") -> str | None:
    """Return an HTML document string, or None if there's nothing to draw."""
    if not nodes:
        return None

    net = Network(
        height=height, width="100%", directed=True,
        bgcolor="#ffffff", font_color="#172B4D",
        cdn_resources="in_line", notebook=False,
    )
    # Gentle physics so the layout settles quickly and stays readable.
    net.barnes_hut(gravity=-8000, spring_length=140, spring_strength=0.04)

    known_ids = set()
    for n in nodes:
        known_ids.add(n["id"])
        color = TYPE_COLORS.get(n["type"], "#97A0AF")
        is_seed = n.get("seed")
        net.add_node(
            n["id"],
            label=n["label"],
            title=f"{n['type']}: {n['label']}" + (" (seed)" if is_seed else ""),
            color={"background": color,
                   "border": SEED_BORDER if is_seed else color},
            borderWidth=4 if is_seed else 1,
            size=26 if is_seed else 18,
            shape="dot",
        )

    seen = set()
    for e in edges:
        key = (e["source"], e["target"], e["type"])
        if key in seen or e["source"] not in known_ids or e["target"] not in known_ids:
            continue
        seen.add(key)
        net.add_edge(
            e["source"], e["target"],
            label=e["type"], title=e["type"],
            arrows="to", color="#B3BAC5", font={"size": 10, "color": "#5E6C84"},
        )

    return net.generate_html(notebook=False)


def legend_markdown() -> str:
    items = " ".join(
        f"<span style='color:{c};font-weight:600'>●</span> {t}"
        for t, c in TYPE_COLORS.items()
    )
    return (
        items
        + f" &nbsp;|&nbsp; <span style='color:{SEED_BORDER};font-weight:600'>◯</span>"
        " seed (vector hit)"
    )
