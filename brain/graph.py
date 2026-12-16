"""Build a conservative semantic graph of notes.

The graph is deliberately stricter than generic vector search. A note can have
at most TOP_K neighbors, and an edge is kept only when both notes consider each
other one of their strongest semantic neighbors. This prevents common-topic
words from turning the graph into a hairball.
"""
import math
import random
from pathlib import Path
from brain.db import get_all_vectors, same_folder, FOLDER_BONUS

OUTPUT_PATH = Path("graph.html")
DEFAULT_THRESHOLD = 0.55
TOP_K = 5

def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))

def build_edges(min_similarity: float = DEFAULT_THRESHOLD, top_k: int = TOP_K) -> tuple[list[dict], list[dict]]:
    vectors = get_all_vectors()
    nodes = [{"id": i, "title": title, "path": path} for i, (path, title, _) in enumerate(vectors)]
    n = len(vectors)
    if n < 2:
        return nodes, []
    sims = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            s = _cosine(vectors[i][2], vectors[j][2])
            if same_folder(vectors[i][0], vectors[j][0]):
                s = min(1.0, s + FOLDER_BONUS)
            sims[i][j] = sims[j][i] = s
    neighbors: list[set[int]] = []
    for i in range(n):
        ranked = sorted(((sims[i][j], j) for j in range(n) if j != i), reverse=True)
        neighbors.append({j for s, j in ranked[:top_k] if s >= min_similarity})
    edges = []
    for i in range(n):
        for j in neighbors[i]:
            if j <= i or i not in neighbors[j]:
                continue
            edges.append({"source": i, "target": j, "similarity": sims[i][j]})
    edges.sort(key=lambda e: e["similarity"], reverse=True)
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

def generate_graph(min_similarity: float = DEFAULT_THRESHOLD) -> Path:
    nodes, edges = build_edges(min_similarity=min_similarity)
    positions = layout(nodes, edges)
    OUTPUT_PATH.write_text(render_html(nodes, edges, positions), encoding="utf-8")
    return OUTPUT_PATH
