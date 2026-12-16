"""One HTML allow-list for everything the app displays.

Notes saved from the editor, Markdown notes (which may come from imported
files), search snippets, PDF passages and AI answers all pass through here,
so text inside an imported document can never run script in the app.
"""
import html as _html

import bleach
from bleach.css_sanitizer import CSSSanitizer

CSS_SANITIZER = CSSSanitizer(allowed_css_properties={
    "color", "background-color", "font-weight", "font-style", "text-decoration",
    "vertical-align", "font-size", "text-align",
})

ALLOWED_TAGS = [
    "p", "br", "div", "span", "strong", "b", "em", "i", "u", "s",
    "sub", "sup", "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol",
    "li", "blockquote", "pre", "code", "a", "hr", "img", "input",
    "table", "thead", "tbody", "tfoot", "tr", "th", "td", "mark",
]
ALLOWED_ATTRS = {
    "span": ["style", "class", "data-math", "data-math-delim", "contenteditable"],
    "ul": ["class"],
    "ol": ["class"],
    "li": ["class"],
    "input": ["type", "checked", "disabled", "class"],
    "a": ["href", "title", "target", "rel", "class"],
    "img": ["src", "alt", "class"],
    "table": ["class"],
    "th": ["colspan", "rowspan", "class"],
    "td": ["colspan", "rowspan", "class"],
    "blockquote": ["class"],
    "*": ["style"],
}
ALLOWED_PROTOCOLS = ["http", "https", "mailto", "data"]

# Private-use characters: never typed by people, safe as highlight markers.
MARK_START, MARK_END = "", ""


def clean_html(html: str) -> str:
    return bleach.clean(
        html or "",
        tags=ALLOWED_TAGS,
        attributes=ALLOWED_ATTRS,
        protocols=ALLOWED_PROTOCOLS,
        strip=True,
        strip_comments=True,
        css_sanitizer=CSS_SANITIZER,
    )


def marked_text_to_html(text: str) -> str:
    """Escape plain text, then turn MARK_START/MARK_END markers into <mark>."""
    escaped = _html.escape(text or "", quote=False)
    return escaped.replace(MARK_START, "<mark>").replace(MARK_END, "</mark>")


def excerpt_html(text: str, terms: list[str], length: int = 260) -> str:
    """A short, escaped excerpt of `text` around the first query term, with
    the terms highlighted."""
    text = " ".join((text or "").split())
    lower = text.lower()
    pos = -1
    for t in terms:
        if len(t) >= 3:
            pos = lower.find(t.lower())
            if pos >= 0:
                break
    start = max(0, pos - length // 3) if pos >= 0 else 0
    piece = text[start:start + length]
    if start > 0:
        piece = "…" + piece
    if start + length < len(text):
        piece += "…"
    out = _html.escape(piece, quote=False)
    for t in sorted({t for t in terms if len(t) >= 3}, key=len, reverse=True):
        esc = _html.escape(t, quote=False)
        out = _ci_wrap(out, esc)
    return out


def _ci_wrap(haystack: str, needle: str) -> str:
    """Wrap case-insensitive occurrences of needle in <mark> (outside existing tags)."""
    import re
    parts = re.split(r"(<[^>]+>)", haystack)
    pat = re.compile(re.escape(needle), re.I)
    for i, part in enumerate(parts):
        if part and not part.startswith("<"):
            parts[i] = pat.sub(lambda m: f"<mark>{m.group(0)}</mark>", part)
    return "".join(parts)
