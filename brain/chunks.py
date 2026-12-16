"""Split notes and PDF pages into paragraph-sized passages ("chunks").

A note gets one embedding for the whole note *and* one per chunk. Whole-note
vectors drive "related notes" and the graph; chunk vectors make everything
else precise: search can land on the right paragraph, "why related" can show
the two passages that match, Ask can cite a specific page, and long notes are
no longer represented only by their first ~250 words (the model's limit).
"""
import hashlib
import re
from html import unescape

# all-MiniLM-L6-v2 reads at most 256 word-pieces (~1,000 characters of English
# technical text). Chunks aim well under that so nothing is silently cut off.
TARGET_CHARS = 600
MAX_CHARS = 1000
MIN_CHARS = 120
# Marks a block that came from a heading: headings start a new topic, so a
# chunk never runs across one (a lecture note's "Admin" section must not be
# blended into its "Electrolytes" section).
HEADING_MARK = "\ue002"  # private-use char: not whitespace, so strip() keeps it

_WIKI_RE = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|([^\]]+))?\]\]")
_BLOCK_END_RE = re.compile(r"</(p|div|li|h[1-6]|tr|blockquote|pre|table|ul|ol|section)\s*>", re.I)
_HEADING_RE = re.compile(r"<h[1-6][^>]*>", re.I)
_BR_RE = re.compile(r"<br\s*/?>", re.I)
_MATH_SPAN_RE = re.compile(r'<span[^>]*data-math="([^"]*)"[^>]*>.*?</span>', re.I | re.S)
_TAG_RE = re.compile(r"<[^>]+>")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")


def html_to_blocks(html: str) -> list[str]:
    """Rich-text HTML → paragraph-level plain-text blocks, in reading order."""
    if not html:
        return []
    text = _MATH_SPAN_RE.sub(lambda m: " " + unescape(m.group(1)) + " ", html)
    text = _HEADING_RE.sub("\n\n" + HEADING_MARK, text)
    text = _BR_RE.sub("\n", text)
    text = _BLOCK_END_RE.sub("\n\n", text)
    text = _TAG_RE.sub(" ", text)
    text = unescape(text)
    return text_to_blocks(text)


def text_to_blocks(text: str) -> list[str]:
    """Plain text (Markdown or PDF) → blocks split on blank lines."""
    text = _WIKI_RE.sub(lambda m: m.group(2) or m.group(1), text or "")
    blocks = []
    for raw in re.split(r"\n\s*\n", text):
        block = re.sub(r"[ \t\r\f\v]+", " ", raw)
        block = re.sub(r"\s*\n\s*", " ", block).strip()
        block = block.replace(" " + HEADING_MARK, HEADING_MARK)
        if block.strip(HEADING_MARK + " "):
            blocks.append(block)
    return blocks


def _split_long(block: str) -> list[str]:
    """Break an over-long block at sentence boundaries (hard split as a last resort)."""
    if len(block) <= MAX_CHARS:
        return [block]
    pieces, current = [], ""
    for sentence in _SENTENCE_RE.split(block):
        while len(sentence) > MAX_CHARS:  # one enormous "sentence" (tables, lists)
            cut = sentence.rfind(" ", 0, MAX_CHARS)
            cut = cut if cut > MAX_CHARS // 2 else MAX_CHARS
            if current:
                pieces.append(current)
                current = ""
            pieces.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if current and len(current) + 1 + len(sentence) > TARGET_CHARS:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return [p for p in pieces if p]


def pack_blocks(blocks: list[str]) -> list[str]:
    """Merge short blocks (one-line bullets, short paragraphs) with their
    neighbours until a chunk is roughly TARGET_CHARS, never exceeding
    MAX_CHARS. A heading always starts a new chunk."""
    chunks, current = [], ""
    for block in blocks:
        if block.startswith(HEADING_MARK):
            block = block[len(HEADING_MARK):].strip()
            if current and not current.endswith(HEADING_MARK):
                chunks.append(current)
                current = ""
            if not block:
                continue
        for piece in _split_long(block):
            if not current:
                current = piece
            elif len(current) < MIN_CHARS or len(current) + 1 + len(piece) <= TARGET_CHARS:
                if len(current) + 1 + len(piece) <= MAX_CHARS:
                    current = f"{current}\n{piece}"
                else:
                    chunks.append(current)
                    current = piece
            else:
                chunks.append(current)
                current = piece
    if current:
        chunks.append(current)
    return chunks


def chunk_note(title: str, content: str, content_format: str) -> list[dict]:
    """Chunks for a note body. Every note gets at least one chunk (its title),
    so every note is reachable by passage-level search."""
    if content_format == "html":
        blocks = html_to_blocks(content)
    else:
        blocks = text_to_blocks(re.sub(r"(?m)^(#{1,6})\s+", "\n\n" + HEADING_MARK, content or ""))
    texts = pack_blocks(blocks) or [title or "Untitled"]
    return [{"ord": i, "page": None, "text": t} for i, t in enumerate(texts)]


def chunk_pages(pages: list[str], start_ord: int = 0) -> list[dict]:
    """Chunks for PDF pages. Chunks never span two pages, so every passage
    can be cited with an exact page number."""
    out, ord_ = [], start_ord
    for page_no, page_text in enumerate(pages, start=1):
        for t in pack_blocks(text_to_blocks(page_text)):
            out.append({"ord": ord_, "page": page_no, "text": t})
            ord_ += 1
    return out


def embed_text(title: str, chunk: dict) -> str:
    """What actually gets embedded: the chunk plus its note's title, so a
    short passage ("See figure 3") still carries its topic."""
    return f"{title}: {chunk['text']}" if title else chunk["text"]


def text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()
