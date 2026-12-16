"""Render legacy Markdown and rich HTML notes, including local math SVGs."""
import base64
from html import unescape
import re
from io import BytesIO

import markdown
from matplotlib.mathtext import math_to_image

_MATH_RE = re.compile(r"(?<!\\)(\$\$\s*(.+?)\s*\$\$|(?<!\$)\$\s*([^$\n]+?)\s*\$)", re.DOTALL)
_RICH_MATH_RE = re.compile(r'<span[^>]*data-math-delim="(\$\$|\$)"[^>]*data-math="([^"]*)"[^>]*>.*?</span>', re.I | re.S)


def _clean_tex(tex: str) -> str:
    """Normalize user-entered LaTeX before handing it to matplotlib mathtext."""
    tex = unescape(tex or "").strip()
    # Accept full delimiters even if an older note stored them inside data-math.
    if tex.startswith("$$") and tex.endswith("$$") and len(tex) >= 4:
        tex = tex[2:-2].strip()
    elif tex.startswith("$") and tex.endswith("$") and len(tex) >= 2:
        tex = tex[1:-1].strip()
    elif tex.startswith(r"\[") and tex.endswith(r"\]"):
        tex = tex[2:-2].strip()
    elif tex.startswith(r"\(") and tex.endswith(r"\)"):
        tex = tex[2:-2].strip()
    # Newlines are source formatting, not separate math expressions.
    return " ".join(tex.split())


def _math_img(tex: str, block: bool) -> str:
    tex = _clean_tex(tex)
    buf = BytesIO()
    try:
        # matplotlib.mathtext ONLY invokes real math parsing (superscripts,
        # fractions, Greek letters, etc.) when the string is wrapped in a
        # single pair of $...$. Passing it bare just prints the literal
        # characters — no error is raised, so this fails silently rather
        # than falling back, which is why it's critical to get right.
        math_to_image(f"${tex}$", buf, format="svg", dpi=140, color="black")
        svg = buf.getvalue()
        start = svg.find(b"<svg")
        svg = svg[start:] if start >= 0 else svg
        encoded = base64.b64encode(svg).decode("ascii")
        cls = "math-display" if block else "math-inline"
        safe = tex.replace('"', '&quot;')
        return f'<img class="{cls}" src="data:image/svg+xml;base64,{encoded}" alt="{safe}">'
    except Exception:
        safe = tex.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        cls = "math-source math-display" if block else "math-source math-inline"
        return f'<code class="{cls}">${safe}$</code>'


def _render_rich_math(html: str) -> str:
    """Render stored rich-text math spans and raw $...$/$$...$$ typed in text.

    Rich notes may contain either explicit data-math spans (created by the
    equation tool) or literal LaTeX delimiters typed directly by the user.
    We protect HTML tags first so dollar signs in attributes cannot be
    interpreted as math.
    """
    placeholders: dict[str, str] = {}

    def rich_repl(match):
        delim, tex = match.group(1), unescape(match.group(2))
        key = f"__RICH_MATH_{len(placeholders)}__"
        placeholders[key] = _math_img(tex, delim == "$$")
        return key

    protected = _RICH_MATH_RE.sub(rich_repl, html)

    # Only process text segments, never HTML tags/attributes.
    parts = re.split(r"(<[^>]+>)", protected)
    inline_re = re.compile(r"(?<!\\)(\$\$\s*(.+?)\s*\$\$|(?<!\$)\$\s*([^$\n]+?)\s*\$)", re.DOTALL)

    for i, part in enumerate(parts):
        if not part or part.startswith("<"):
            continue
        if part.strip() in placeholders:
            continue
        def text_repl(m):
            raw = m.group(0)
            is_block = raw.lstrip().startswith("$$")
            tex = m.group(2) if is_block else m.group(3)
            key = f"__RICH_MATH_{len(placeholders)}__"
            placeholders[key] = _math_img(tex, is_block)
            return key
        parts[i] = inline_re.sub(text_repl, part)

    result = "".join(parts)
    for key, value in placeholders.items():
        result = result.replace(key, value)
    return result


def render_markdown(text: str) -> str:
    placeholders: dict[str, str] = {}
    def replace_math(match):
        raw = match.group(0)
        is_block = raw.lstrip().startswith("$$")
        tex = match.group(2) if is_block else match.group(3)
        key = f"MATHPLACEHOLDER{len(placeholders)}TOKEN"
        placeholders[key] = _math_img(tex, is_block)
        return key
    protected = _MATH_RE.sub(replace_math, text)
    html = markdown.markdown(protected, extensions=["extra", "sane_lists"], output_format="html5")
    for key, value in placeholders.items():
        html = html.replace(key, value)
    return html


def render_editor_math(html: str) -> str:
    """Replace the visible text inside locked math-source spans with a
    rendered image, while leaving data-math/data-math-delim attributes
    intact. This is what actually makes equations show up as real
    mathematics when a note is reopened for viewing/editing — the spans
    themselves only ever display literal LaTeX text (see the editor's
    convertTypedMath) until this runs. Idempotent: safe to call on a note
    that's already rendered, since it always rebuilds from data-math.
    """
    def repl(match):
        full, delim, tex = match.group(0), match.group(1), unescape(match.group(2))
        img = _math_img(tex, delim == "$$")
        # keep the opening <span ...> tag as-is, swap only the inner content
        open_tag_end = full.find(">") + 1
        open_tag = full[:open_tag_end]
        return f"{open_tag}{img}</span>"

    return _RICH_MATH_RE.sub(repl, html)


def editor_html(text: str, content_format: str = "markdown") -> str:
    if content_format == "html":
        return render_editor_math(text)
    return markdown.markdown(text, extensions=["extra", "sane_lists"], output_format="html5")


def render_content(text: str, content_format: str = "markdown") -> str:
    if content_format == "html":
        return _render_rich_math(text)
    return render_markdown(text)
