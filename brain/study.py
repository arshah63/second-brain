"""Study mode: flashcards from your notes, scheduled with spaced repetition.

Cards are suggested from a note and you choose which to keep:
- definitions   "Entropy measures …"            → "What does entropy measure?"
- bold terms    "… the **Debye length** shrinks"  → fill-in-the-blank
- equations     a displayed equation + its context → "Write the equation: …"
- optional AI   the configured model writes question/answer pairs

Reviews follow the SM-2 family of algorithms: cards you know well come back
after longer and longer gaps; cards you miss come back the same day.

Cards and review history are *your* data (not derived like brain.db), so they
live in their own database: ~/second-brain-data/study.db.
"""
import json
import re
import sqlite3
from datetime import date, datetime, timedelta
from html import escape, unescape

from brain.storage import _data_dir

GRADES = {"again": 0, "hard": 1, "good": 2, "easy": 3}
MAX_SUGGESTIONS = 30

_BLOCK_RE = re.compile(r"<(p|li|h[1-6]|td|th|blockquote)\b[^>]*>(.*?)</\1>", re.I | re.S)
_NESTED_LIST_RE = re.compile(r"<(ul|ol)\b.*?</\1>", re.I | re.S)
_MATH_SPAN_RE = re.compile(r'<span[^>]*data-math-delim="(\$\$|\$)"[^>]*data-math="([^"]*)"[^>]*>.*?</span>', re.I | re.S)
_BOLD_RE = re.compile(
    r"<(strong|b)\b[^>]*>(.*?)</\1>|<span[^>]*font-weight:\s*(?:bold|[6-9]00)[^>]*>(.*?)</span>", re.I | re.S)
_TAG_RE = re.compile(r"<[^>]+>")
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")
# After "is"/"are", a definition continues with a noun phrase ("is the ratio…",
# "is a measure…"); "is much stiffer" or "is on Thursday" is not a definition.
_DEFINITION_START = re.compile(r"^(a|an|the|one|any|how|what|when|where|why|whether|defined|used to|known as)\b", re.I)
_PRONOUNS = {"it", "this", "that", "these", "those", "they", "there", "he", "she", "we", "you", "i", "which", "what", "here"}
_DEF_RE = re.compile(
    r"^(?:the |an |a )?(?P<term>[A-Za-z0-9][\w\-'’ ()/+]{1,60}?)\s+"
    r"(?P<verb>is defined as|refers to|is|are|means|measures|describes|gives)\s+(?P<rest>.{12,})$",
    re.I | re.S,
)


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(_data_dir() / "study.db")
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS cards (
            id INTEGER PRIMARY KEY,
            note_uid TEXT NOT NULL,
            note_path TEXT NOT NULL,
            front TEXT NOT NULL,
            back TEXT NOT NULL,
            source TEXT NOT NULL DEFAULT 'auto',
            created TEXT NOT NULL,
            due TEXT NOT NULL,
            interval INTEGER NOT NULL DEFAULT 0,
            ease REAL NOT NULL DEFAULT 2.5,
            reps INTEGER NOT NULL DEFAULT 0,
            lapses INTEGER NOT NULL DEFAULT 0,
            last_review TEXT
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_cards_due ON cards(due)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_cards_note ON cards(note_uid)")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS reviews (card_id INTEGER NOT NULL, reviewed_at TEXT NOT NULL, grade INTEGER NOT NULL)"
    )
    return conn


def add_cards(note_uid: str, note_path: str, cards: list[dict], source: str = "auto") -> int:
    today = date.today().isoformat()
    now = datetime.now().isoformat(timespec="seconds")
    with _conn() as conn:
        existing = {r["front"] for r in conn.execute("SELECT front FROM cards WHERE note_uid = ?", (note_uid,))}
        n = 0
        for c in cards:
            front, back = (c.get("front") or "").strip(), (c.get("back") or "").strip()
            if not front or not back or front in existing:
                continue
            conn.execute(
                "INSERT INTO cards(note_uid, note_path, front, back, source, created, due) VALUES (?,?,?,?,?,?,?)",
                (note_uid, note_path, front, back, c.get("source", source), now, today),
            )
            existing.add(front)
            n += 1
    return n


def cards_for_note(note_uid: str) -> list[dict]:
    with _conn() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM cards WHERE note_uid = ? ORDER BY id", (note_uid,))]


def get_card(card_id: int) -> dict | None:
    with _conn() as conn:
        r = conn.execute("SELECT * FROM cards WHERE id = ?", (card_id,)).fetchone()
    return dict(r) if r else None


def update_card(card_id: int, front: str, back: str) -> None:
    with _conn() as conn:
        conn.execute("UPDATE cards SET front = ?, back = ? WHERE id = ?", (front, back, card_id))


def delete_card(card_id: int) -> None:
    with _conn() as conn:
        conn.execute("DELETE FROM cards WHERE id = ?", (card_id,))
        conn.execute("DELETE FROM reviews WHERE card_id = ?", (card_id,))


def due_cards(note_uids: set[str] | None = None, today: date | None = None, limit: int = 500) -> list[dict]:
    """Cards due today or earlier, oldest first. note_uids restricts to a deck."""
    today = (today or date.today()).isoformat()
    with _conn() as conn:
        rows = [dict(r) for r in conn.execute(
            "SELECT * FROM cards WHERE due <= ? ORDER BY due, id LIMIT ?", (today, limit))]
    if note_uids is not None:
        rows = [r for r in rows if r["note_uid"] in note_uids]
    return rows


def all_cards() -> list[dict]:
    with _conn() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM cards ORDER BY id")]


def count_due(today: date | None = None) -> int:
    today = (today or date.today()).isoformat()
    try:
        with _conn() as conn:
            return conn.execute("SELECT COUNT(*) FROM cards WHERE due <= ?", (today,)).fetchone()[0]
    except sqlite3.Error:
        return 0


# ---------------------------------------------------------------------------
# Scheduling (SM-2 family)
# ---------------------------------------------------------------------------

def schedule(card: dict, grade: str, today: date | None = None) -> dict:
    """New scheduling fields for a card after a review. Pure function."""
    today = today or date.today()
    g = GRADES[grade]
    interval, ease, reps, lapses = card["interval"], card["ease"], card["reps"], card["lapses"]
    if g == 0:      # again: relearn today, small ease penalty
        reps, lapses, interval = 0, lapses + 1, 0
        ease = max(1.3, ease - 0.2)
    elif g == 1:    # hard
        interval = 1 if reps == 0 else max(interval + 1, round(interval * 1.2))
        ease = max(1.3, ease - 0.15)
        reps += 1
    elif g == 2:    # good
        interval = 1 if reps == 0 else (3 if reps == 1 else max(interval + 1, round(interval * ease)))
        reps += 1
    else:           # easy
        interval = 4 if reps == 0 else max(interval + 2, round(max(interval, 1) * ease * 1.3))
        ease = ease + 0.15
        reps += 1
    return {"interval": interval, "ease": round(ease, 3), "reps": reps, "lapses": lapses,
            "due": (today + timedelta(days=interval)).isoformat()}


def grade_card(card_id: int, grade: str) -> dict | None:
    if grade not in GRADES:
        raise ValueError(f"grade must be one of {', '.join(GRADES)}")
    card = get_card(card_id)
    if not card:
        return None
    new = schedule(card, grade)
    now = datetime.now().isoformat(timespec="seconds")
    with _conn() as conn:
        conn.execute(
            "UPDATE cards SET interval=?, ease=?, reps=?, lapses=?, due=?, last_review=? WHERE id=?",
            (new["interval"], new["ease"], new["reps"], new["lapses"], new["due"], now, card_id),
        )
        conn.execute("INSERT INTO reviews(card_id, reviewed_at, grade) VALUES (?,?,?)", (card_id, now, GRADES[grade]))
    return {**card, **new}


# ---------------------------------------------------------------------------
# Suggesting cards from a note
# ---------------------------------------------------------------------------

def _text(html: str) -> str:
    return " ".join(unescape(_TAG_RE.sub(" ", html)).split())


def _bold_terms(html: str) -> list[str]:
    out = []
    for m in _BOLD_RE.finditer(html):
        term = _text(m.group(2) or m.group(3) or "").strip(" .,:;")
        if 2 <= len(term) <= 60 and term not in out:
            out.append(term)
    return out


def _question_for(term: str, verb: str) -> str:
    v = verb.lower()
    if v in ("is", "is defined as", "refers to", "means"):
        return f"What is {term}?"
    if v == "are":
        return f"What are {term}?"
    base = {"measures": "measure", "describes": "describe", "gives": "give"}[v]
    return f"What does {term} {base}?"


def suggest_cards(title: str, html: str, content_format: str = "html") -> list[dict]:
    """Candidate cards from a note: {front, back (html), kind}."""
    if content_format != "html":
        from brain.renderer import render_markdown
        html = render_markdown(html)
    cards, fronts, defined = [], set(), set()

    def add(front: str, back: str, kind: str):
        front = front.strip()
        if front and back and front not in fronts and len(cards) < MAX_SUGGESTIONS:
            fronts.add(front)
            cards.append({"front": front, "back": back, "kind": kind})

    heading = ""
    for m in _BLOCK_RE.finditer(html):
        tag, inner = m.group(1).lower(), m.group(2)
        if tag.startswith("h"):
            heading = _text(inner)
            continue
        if tag == "li":
            inner = _NESTED_LIST_RE.sub(" ", inner)

        # Equations, with the surrounding words (or the heading) as the prompt.
        for mm in _MATH_SPAN_RE.finditer(inner):
            context = _text(_MATH_SPAN_RE.sub(" ", inner)).strip(" :,.")
            context = re.sub(r"\s+", " ", context)
            if len(context) < 12:
                context = heading or title
            if mm.group(1) == "$$" or len(context) >= 12:
                span = (f'<span class="math-source math-display" data-math-delim="$$" '
                        f'data-math="{escape(unescape(mm.group(2)), quote=True)}"></span>')
                add(f"Write the equation: {escape(context[:200])}", span, "equation")

        plain_html = _MATH_SPAN_RE.sub(" [equation] ", inner)
        text = _text(plain_html)
        bold = _bold_terms(plain_html)

        # "Term: definition" list items.
        if tag == "li" and ":" in text[:62]:
            term, _, rest = text.partition(":")
            term, rest = term.strip(), rest.strip()
            if 2 <= len(term) <= 60 and len(rest) >= 12 and term.lower() not in _PRONOUNS:
                add(f"What is {escape(term)}?", escape(rest), "definition")
                defined.add(term.lower())
                continue

        for sentence in _SENT_RE.split(text):
            sentence = sentence.strip()
            if len(sentence) < 25 or "[equation]" in sentence:
                continue
            d = _DEF_RE.match(sentence)
            if d and d.group("verb").lower() in ("is", "are") and not _DEFINITION_START.match(d.group("rest")):
                d = None
            if d:
                term = d.group("term").strip()
                if len(term.split()) <= 6 and term.split()[0].lower() not in _PRONOUNS:
                    add(_question_for(escape(term), d.group("verb")), escape(sentence), "definition")
                    defined.add(term.lower())
                    continue
            for term in bold:
                if term.lower() in defined or term.lower() not in sentence.lower():
                    continue
                blanked = re.sub(re.escape(term), "_____", sentence, count=1, flags=re.I)
                add(f"Fill in the blank: {escape(blanked)}", escape(term), "cloze")
                break
    return cards


AI_PROMPT = (
    "Write flashcards for a student from the note below. Return ONLY a JSON array of objects with "
    '"front" (a question) and "back" (a short answer). 4 to 12 cards. Test understanding, not trivia; '
    "use only facts stated in the note."
)


def suggest_cards_ai(title: str, text: str) -> list[dict]:
    """Ask the configured model for cards. Raises ask.AskError if no model is set up."""
    from brain import ask
    raw = ask.complete(AI_PROMPT, f"Note title: {title}\n\n{text[:12000]}", max_tokens=2000)
    m = re.search(r"\[.*\]", raw, re.S)
    if not m:
        raise ask.AskError("The model didn't return any cards")
    try:
        items = json.loads(m.group(0))
    except ValueError as e:
        raise ask.AskError("The model's cards weren't valid JSON") from e
    out = []
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict) and item.get("front") and item.get("back"):
            out.append({"front": escape(str(item["front"]))[:500], "back": escape(str(item["back"]))[:2000],
                        "kind": "ai", "source": "ai"})
    return out
