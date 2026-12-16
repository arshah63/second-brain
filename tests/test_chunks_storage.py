import time

import frontmatter
import pytest

from brain import chunks


def test_headings_start_new_chunks():
    html = ("<h2>Electrolytes</h2><p>Screening by mobile ions decays fast at high salt.</p>"
            "<h2>Admin</h2><p>Midterm is on Thursday in the main hall.</p>")
    texts = [c["text"] for c in chunks.chunk_note("Lecture", html, "html")]
    assert len(texts) == 2
    assert texts[0].startswith("Electrolytes") and "Midterm" in texts[1]


def test_markdown_headings_split_too():
    texts = [c["text"] for c in chunks.chunk_note("x", "# Intro\nsome text\n\n## Next\nmore", "markdown")]
    assert texts == ["Intro some text", "Next more"]


def test_long_text_is_split_below_model_limit():
    body = " ".join(f"Sentence {i} discusses ions and electrolytes in water." for i in range(80))
    cs = chunks.chunk_note("Long", f"<p>{body}</p>", "html")
    assert len(cs) > 3
    assert max(len(c["text"]) for c in cs) <= chunks.MAX_CHARS


def test_empty_note_gets_title_chunk_and_pages_keep_numbers():
    assert chunks.chunk_note("Only title", "", "html")[0]["text"] == "Only title"
    pages = chunks.chunk_pages(["First page.", "", "Third page."])
    assert [c["page"] for c in pages] == [1, 3]


def test_math_and_wiki_links_become_plain_text():
    html = '<p>See [[Debye length|screening]] and <span data-math-delim="$" data-math="E=mc^2">x</span>.</p>'
    text = chunks.chunk_note("t", html, "html")[0]["text"]
    assert "screening" in text and "E=mc^2" in text and "[[" not in text


def test_folder_names_keep_case_and_reject_traversal(brain_env):
    from brain import storage
    p = storage.create_note("A", "", folder="NANO 247/Photonics")
    assert storage.relative_folder(p) == "NANO 247/Photonics"
    with pytest.raises(ValueError):
        storage.note_path("x", folder="../../etc")
    assert storage._clean_folder("weird<>name") .name == "weird--name"


def test_same_title_same_day_never_overwrites(brain_env):
    from brain import storage
    paths = {storage.create_note("Same", f"body {i}") for i in range(3)}
    assert len(paths) == 3


def test_history_snapshots_throttle_and_restore(brain_env):
    from brain import storage
    p = storage.create_note("Doc", "<p>v1</p>")
    uid = storage.ensure_uid(p)
    storage.update_note(p, content="<p>v2</p>")                       # manual save: snapshot of v1
    storage.update_note(p, content="<p>v3</p>", snapshot="autosave")  # within 10 min: no new snapshot
    versions = storage.list_versions(uid)
    assert len(versions) == 1
    assert storage.read_version(uid, versions[0]["version"]).content == "<p>v1</p>"
    assert storage.restore_version(p, versions[0]["version"])
    assert frontmatter.load(p).content == "<p>v1</p>"
    assert len(storage.list_versions(uid)) == 2                       # v3 kept before restoring
    assert storage.read_version(uid, "../../etc/passwd") is None


def test_ids_survive_moves_and_are_added_to_old_notes(brain_env):
    from brain import storage
    p = storage.create_note("Old", "x")
    post = frontmatter.load(p)
    del post["id"]
    p.write_text(frontmatter.dumps(post))
    uid = storage.ensure_uid(p)
    assert uid and frontmatter.load(p)["id"] == uid
