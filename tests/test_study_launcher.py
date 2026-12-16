import plistlib
import subprocess
from datetime import date
from html import unescape

from brain import study


def test_suggestions_cover_definitions_cloze_equations_and_lists():
    html = (
        "<p>Entropy measures the number of microscopic arrangements of a system.</p>"
        "<p>Adding salt makes the <strong>Debye length</strong> shorter in an electrolyte solution.</p>"
        '<h2>Nernst</h2><p>Electrode potential: <span class="math-source math-display" data-math-delim="$$" data-math="E = E^0 - \\frac{RT}{nF}\\ln Q">x</span></p>'
        "<ul><li>Anode: the electrode where oxidation takes place.</li></ul>"
        "<p>Wood is much stiffer along the grain than across it.</p>"
    )
    cards = study.suggest_cards("Electrochem", html)
    fronts = [unescape(c["front"]) for c in cards]
    assert "What does Entropy measure?" in fronts
    assert any(f.startswith("Fill in the blank") and "_____" in f for f in fronts)
    assert any(c["kind"] == "equation" and "data-math" in c["back"] for c in cards)
    assert "What is Anode?" in fronts
    assert not any("Wood" in f for f in fronts)          # "is much stiffer" is not a definition


def test_sm2_schedule():
    card = {"interval": 0, "ease": 2.5, "reps": 0, "lapses": 0}
    d = date(2026, 1, 1)
    seen = []
    for g in ["good", "good", "good", "again", "good"]:
        card.update(study.schedule(card, g, d))
        seen.append(card["interval"])
    assert seen == [1, 3, 8, 0, 1]
    assert card["lapses"] == 1 and card["ease"] < 2.5
    assert study.schedule({"interval": 10, "ease": 2.5, "reps": 3, "lapses": 0}, "easy", d)["interval"] > 30


def test_cards_due_grade_and_dedupe(brain_env):
    assert study.add_cards("uid1", "/n.md", [{"front": "Q1", "back": "A1"}, {"front": "Q1", "back": "dup"}]) == 1
    assert study.count_due() == 1
    cid = study.due_cards()[0]["id"]
    study.grade_card(cid, "good")
    assert study.count_due() == 0 and study.get_card(cid)["reps"] == 1
    assert (brain_env["data"] / "study.db").exists() and not (brain_env["data"] / "brain.db").samefile(brain_env["data"] / "study.db")


def test_ai_cards_are_parsed_and_escaped(monkeypatch):
    from brain import ask
    monkeypatch.setattr(ask, "complete", lambda *a, **k: 'Sure!\n[{"front": "What is <b>x</b>?", "back": "y"}]')
    cards = study.suggest_cards_ai("t", "text")
    assert cards == [{"front": "What is &lt;b&gt;x&lt;/b&gt;?", "back": "y", "kind": "ai", "source": "ai"}]


def test_install_app_writes_valid_files(tmp_path, monkeypatch):
    from brain import launcher
    monkeypatch.setenv("HOME", str(tmp_path))
    paths = launcher.install(port=5099, load=False)
    plist = plistlib.loads(open(paths["agent"], "rb").read())
    assert plist["ProgramArguments"][1:4] == ["-m", "brain.cli", "serve"] and "5099" in plist["ProgramArguments"]
    assert plist["KeepAlive"] and plist["RunAtLoad"]
    exe = tmp_path / "Applications" / "Second Brain.app" / "Contents" / "MacOS" / "second-brain"
    assert exe.stat().st_mode & 0o111
    assert subprocess.run(["bash", "-n", str(exe)]).returncode == 0
    info = plistlib.loads((exe.parent.parent / "Info.plist").read_bytes())
    assert info["CFBundleExecutable"] == "second-brain"
    assert len(launcher.uninstall(unload=False)) == 2 and not exe.exists()
