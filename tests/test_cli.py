from click.testing import CliRunner

from conftest import make_pdf


def test_every_cli_command(brain_env, tmp_path, monkeypatch):
    from brain import cli, launcher
    monkeypatch.setattr(launcher, "install", lambda port=5050: {"app": "A", "agent": "B"})
    monkeypatch.setattr(launcher, "uninstall", lambda: [])
    pdf = make_pdf(tmp_path / "paper.pdf", ["Debye screening by mobile ions.", "Hydration shells around cations."],
                   title="Screening Paper")
    md = tmp_path / "lecture.md"
    md.write_text("# Lecture 3\n\nEntropy measures the number of microscopic arrangements.")
    r = CliRunner()
    cases = [
        ["add", "-t", "Stiffness", "-c", "Stiffness resists deformation. See [[Anisotropy]].", "-f", "Mechanics"],
        ["add", "-t", "Anisotropy", "-c", "Direction dependent stiffness.", "-f", "Mechanics"],
        ["list"], ["list", "--folder", "Mechanics"], ["show", "stiffness"],
        ["edit", "stiffness", "-c", "More text", "--tags", "solids"],
        ["search", "deformation"], ["search", "--keyword", "deformation"], ["links", "anisotropy"],
        ["related", "stiffness"], ["import", str(pdf), str(md), "-f", "Papers"], ["search", "hydration cations"],
        ["ask", "what", "is", "entropy"], ["study"], ["reindex"], ["reindex", "--full"], ["resurface"],
        ["delete", "anisotropy", "--yes"], ["trash"], ["restore", "anisotropy"], ["empty-trash", "--yes"],
        ["install-app"], ["uninstall-app"],
    ]
    outputs = {}
    for args in cases:
        out = r.invoke(cli.cli, args)
        assert out.exit_code == 0, f"brain {' '.join(args)} failed: {out.output}\n{out.exception!r}"
        outputs[" ".join(args)] = out.output
    assert "Screening Paper" in outputs["search hydration cations"] and "p. 2" in outputs["search hydration cations"]
    assert "Lecture 3" in outputs["ask what is entropy"]
    assert "Stiffness" in outputs["links anisotropy"]
