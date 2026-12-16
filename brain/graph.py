"""Build a conservative semantic graph of notes.

The graph is deliberately stricter than generic vector search. A note can have
at most TOP_K neighbors, and an edge is kept only when both notes consider each
other one of their strongest semantic neighbors. This prevents common-topic
words from turning the graph into a hairball.

Edges come from per-note KNN lookups through the sqlite-vec index (not an
O(n²) pairwise scan), so graph construction stays feasible with tens of
thousands of notes. Explicit [[wiki-links]] always become max-strength edges.
"""
import math
import random
from pathlib import Path
from brain import db

OUTPUT_PATH = Path("graph.html")
DEFAULT_THRESHOLD = 0.55
TOP_K = 5
# Above this many nodes, the server-side force layout (O(n²) per iteration)
# is skipped in favour of a client-side D3 layout in the generated HTML.
LAYOUT_NODE_LIMIT = 1500

def build_edges(min_similarity: float = DEFAULT_THRESHOLD, top_k: int = TOP_K) -> tuple[list[dict], list[dict]]:
    """Mutual top-k semantic edges, built from per-note KNN lookups.

    Same conservative semantics as before (mutual + threshold), but each
    note only queries its own nearest neighbours through the vector index
    instead of scoring every pair — O(n·k) instead of O(n²).
    """
    notes = db.all_note_paths()
    nodes = [{"id": i, "title": title, "path": path} for i, (path, title) in enumerate(notes)]
    n = len(notes)
    if n < 2:
        return nodes, []
    index = {path: i for i, (path, _title) in enumerate(notes)}

    neighbors: list[dict[int, float]] = []
    for i, (path, _title) in enumerate(notes):
        nbrs: dict[int, float] = {}
        for cand_path, _cand_title, sim in db.knn_neighbors(path, k=top_k, min_similarity=min_similarity):
            j = index.get(cand_path)
            if j is not None and j != i and (j not in nbrs or sim > nbrs[j]):
                nbrs[j] = sim
        neighbors.append(nbrs)

    # Explicit [[wiki-links]] always become max-strength edges, both ways.
    for i, (path, _title) in enumerate(notes):
        for link_path, _link_title in db.get_outgoing_links(path):
            j = index.get(link_path)
            if j is not None and j != i:
                neighbors[i][j] = max(neighbors[i].get(j, 0.0), 1.0)
                neighbors[j][i] = max(neighbors[j].get(i, 0.0), 1.0)

    edges = []
    for i in range(n):
        for j, sim in neighbors[i].items():
            if j <= i or i not in neighbors[j]:
                continue
            edges.append({"source": i, "target": j, "similarity": sim})
    edges.sort(key=lambda e: e["similarity"], reverse=True)
    return nodes, edges


def build_neighborhood(focus_path: str, depth: int = 2, per_node_k: int = 8,
                       max_nodes: int = 600) -> tuple[list[dict], list[dict]]:
    """Subgraph around one note: BFS over KNN neighbours + wiki-links.

    This is what the web graph uses by default — a full 50k-node graph is
    neither computable nor viewable, but any note's neighbourhood is cheap.
    """
    notes = dict(db.all_note_paths())  # path -> title
    if focus_path not in notes:
        return [], []

    seen: dict[str, int] = {focus_path: 0}
    order = [focus_path]
    frontier = [focus_path]
    for _ in range(depth):
        nxt = []
        for path in frontier:
            nbrs = db.knn_neighbors(path, k=per_node_k, min_similarity=0.35)
            linked = [p for p, _t in db.get_outgoing_links(path)]
            for cand_path, _t, sim in nbrs:
                if cand_path in notes and cand_path not in seen and len(seen) < max_nodes:
                    seen[cand_path] = len(order)
                    order.append(cand_path)
                    nxt.append(cand_path)
            for cand_path in linked:
                if cand_path in notes and cand_path not in seen and len(seen) < max_nodes:
                    seen[cand_path] = len(order)
                    order.append(cand_path)
                    nxt.append(cand_path)
        frontier = nxt
        if not frontier:
            break

    nodes = [{"id": seen[p], "title": notes[p], "path": p} for p in order]
    # Edges: mutual-KNN edges within the neighbourhood + all explicit links.
    edge_set: dict[tuple[int, int], float] = {}
    knn_map: dict[str, dict[str, float]] = {}
    for p in order:
        knn_map[p] = {c: s for c, _t, s in db.knn_neighbors(p, k=per_node_k, min_similarity=0.35) if c in seen}
    for p in order:
        i = seen[p]
        for c, s in knn_map[p].items():
            j = seen[c]
            if j != i and p in knn_map.get(c, {}):
                a, b = (i, j) if i < j else (j, i)
                edge_set[(a, b)] = max(edge_set.get((a, b), 0.0), s)
        for link_path, _t in db.get_outgoing_links(p):
            if link_path in seen:
                j = seen[link_path]
                a, b = (i, j) if i < j else (j, i)
                edge_set[(a, b)] = 1.0
    edges = [{"source": a, "target": b, "similarity": s}
             for (a, b), s in sorted(edge_set.items(), key=lambda kv: kv[1], reverse=True)]
    return nodes, edges

def layout(nodes: list[dict], edges: list[dict], width: int = 900, height: int = 700, iterations: int = 300) -> dict:
    n = len(nodes)
    if n == 0:
        return {}
    random.seed(42)
    pos = {node["id"]: [random.uniform(0, width), random.uniform(0, height)] for node in nodes}
    k = math.sqrt((width * height) / max(n, 1))
    for _ in range(iterations):
        disp = {nid: [0.0, 0.0] for nid in pos}
        ids = list(pos.keys())
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = ids[i], ids[j]
                dx = pos[a][0] - pos[b][0]; dy = pos[a][1] - pos[b][1]
                dist = math.sqrt(dx * dx + dy * dy) or 0.01
                force = (k * k) / dist
                fx, fy = (dx / dist) * force, (dy / dist) * force
                disp[a][0] += fx; disp[a][1] += fy
                disp[b][0] -= fx; disp[b][1] -= fy
        for edge in edges:
            a, b = edge["source"], edge["target"]
            dx = pos[a][0] - pos[b][0]; dy = pos[a][1] - pos[b][1]
            dist = math.sqrt(dx * dx + dy * dy) or 0.01
            force = (dist * dist) / k
            fx, fy = (dx / dist) * force, (dy / dist) * force
            disp[a][0] -= fx; disp[a][1] -= fy
            disp[b][0] += fx; disp[b][1] += fy
        for nid in pos:
            dx, dy = disp[nid]; dist = math.sqrt(dx * dx + dy * dy) or 0.01
            capped = min(dist, 10)
            pos[nid][0] += (dx / dist) * capped; pos[nid][1] += (dy / dist) * capped
            pos[nid][0] = min(max(pos[nid][0], 40), width - 40)
            pos[nid][1] = min(max(pos[nid][1], 40), height - 40)
    return pos

def render_html(nodes: list[dict], edges: list[dict], positions: dict, width: int = 900, height: int = 700) -> str:
    svg_edges = []
    for edge in edges:
        a, b = positions[edge["source"]], positions[edge["target"]]
        opacity = min(max(0.15 + (edge["similarity"] - DEFAULT_THRESHOLD) * 1.5, 0.1), 0.9)
        svg_edges.append(
            f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" stroke="#888" stroke-width="1.5" opacity="{opacity:.2f}" />'
        )
    svg_nodes = []
    for node in nodes:
        x, y = positions[node["id"]]
        title = (node["title"].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
        svg_nodes.append(
            f'<g><circle cx="{x:.1f}" cy="{y:.1f}" r="8" fill="#4f7cff" stroke="#1c3fb0" stroke-width="1.5" />'
            f'<text x="{x:.1f}" y="{y - 12:.1f}" text-anchor="middle" font-size="12" font-family="sans-serif" fill="#222">{title}</text></g>'
        )
    svg = (
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" '
        'style="background:#fafafa;border:1px solid #ddd;">' + ''.join(svg_edges) + ''.join(svg_nodes) + '</svg>'
    )
    return (
        '<!DOCTYPE html><html><head><meta charset="utf-8"><title>Second Brain — Note Graph</title>'
        '<style>body{font-family:sans-serif;margin:2rem;color:#222}h1{font-size:1.3rem}p{color:#555;font-size:.9rem}.graph-wrap{max-width:100%;overflow-x:auto}.graph-wrap svg{max-width:100%;height:auto;display:block}</style>'
        f'</head><body><h1>Your note graph</h1><p>{len(nodes)} notes, {len(edges)} conservative connections (≥{DEFAULT_THRESHOLD:.0%}, mutual top-{TOP_K}).</p>'
        f'<div class="graph-wrap">{svg}</div></body></html>'
    )

def _render_d3_html(nodes: list[dict], edges: list[dict]) -> str:
    """Standalone HTML with client-side D3 force layout (vendored, offline).

    Used when the vault is too large for the server-side Python layout.
    """
    import html as _html
    import json as _json
    d3_path = Path(__file__).parent / "static" / "d3.min.js"
    d3_js = d3_path.read_text(encoding="utf-8") if d3_path.is_file() else ""
    data = _json.dumps({
        "nodes": [{"id": n["id"], "title": n["title"]} for n in nodes],
        "edges": edges,
    })
    titles = ", ".join(_html.escape(n["title"]) for n in nodes[:5])
    return (
        '<!DOCTYPE html><html><head><meta charset="utf-8"><title>Second Brain — Note Graph</title>'
        '<style>body{font-family:sans-serif;margin:0;color:#222}'
        '#meta{padding:1rem 1.5rem;background:#f5f7ff;border-bottom:1px solid #dbe2ff;font-size:.9rem}'
        'svg{display:block;width:100vw;height:calc(100vh - 60px)}</style></head><body>'
        f'<div id="meta"><strong>Your note graph</strong> · {len(nodes)} notes, {len(edges)} connections '
        f'(e.g. {_html.escape(titles)}…). Drag to move · scroll to zoom.</div>'
        '<svg id="g"></svg>'
        f'<script>{d3_js}</script>'
        '<script>'
        f'const data = {data};'
        'const svg = d3.select("#g"), w = innerWidth, h = innerHeight - 60;'
        'const sim = d3.forceSimulation(data.nodes)'
        '.force("c", d3.forceCenter(w/2, h/2))'
        '.force("l", d3.forceLink(data.edges).id(d=>d.id).distance(90))'
        '.force("q", d3.forceManyBody().strength(-160));'
        'const link = svg.append("g").selectAll("line").data(data.edges).join("line")'
        '.attr("stroke","#9aa3b2").attr("opacity",0.4);'
        'const node = svg.append("g").selectAll("circle").data(data.nodes).join("circle")'
        '.attr("r",6).attr("fill","#4f7cff");'
        'const label = svg.append("g").selectAll("text").data(data.nodes).join("text")'
        '.text(d=>d.title.length>22?d.title.slice(0,21)+"…":d.title)'
        '.attr("font-size",10).attr("text-anchor","middle").attr("dy",-10);'
        'sim.on("tick",()=>{link.attr("x1",d=>d.source.x).attr("y1",d=>d.source.y)'
        '.attr("x2",d=>d.target.x).attr("y2",d=>d.target.y);'
        'node.attr("cx",d=>d.x).attr("cy",d=>d.y);'
        'label.attr("x",d=>d.x).attr("y",d=>d.y);});'
        '</script></body></html>'
    )


def generate_graph(min_similarity: float = DEFAULT_THRESHOLD) -> Path:
    nodes, edges = build_edges(min_similarity=min_similarity)
    if len(nodes) > LAYOUT_NODE_LIMIT:
        OUTPUT_PATH.write_text(_render_d3_html(nodes, edges), encoding="utf-8")
    else:
        positions = layout(nodes, edges)
        OUTPUT_PATH.write_text(render_html(nodes, edges, positions), encoding="utf-8")
    return OUTPUT_PATH
