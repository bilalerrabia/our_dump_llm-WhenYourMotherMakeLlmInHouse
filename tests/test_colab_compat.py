"""Compatibility checks for Python 3.10+/Colab packaging."""

import ast
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _parse_toml(path):
    if sys.version_info >= (3, 11):
        import tomllib

        return tomllib.loads(path.read_text(encoding="utf-8"))
    text = path.read_text(encoding="utf-8")
    info = {}
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("requires-python"):
            info["requires-python"] = line.split("=", 1)[1].strip().strip('"')
    return {"project": info}


def test_pyproject_relaxed_for_colab():
    data = _parse_toml(ROOT / "pyproject.toml")
    project = data["project"]
    assert project["requires-python"] == ">=3.10"
    torch_spec = [d for d in project["dependencies"] if d.startswith("torch")]
    assert torch_spec == ["torch>=2.4"]
    tokenizer_spec = [d for d in project["dependencies"] if d.startswith("tokenizers")]
    assert tokenizer_spec == ["tokenizers>=0.19,<1.0"]


def test_requirements_colab_exists_and_avoids_uv():
    text = (ROOT / "requirements-colab.txt").read_text(encoding="utf-8")
    active = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert active
    assert not any(line.startswith("torch") for line in active)
    assert not any("uv " in line or line == "uv" for line in active)
    for package in ("numpy", "pytest", "datasets", "tokenizers"):
        assert any(line.startswith(package) for line in active)


def test_python_sources_parse_with_python_310_grammar():
    paths = (
        list((ROOT / "src").rglob("*.py"))
        + list((ROOT / "scripts").rglob("*.py"))
        + list(ROOT.glob("*.py"))
        + list((ROOT / "tests").rglob("*.py"))
    )
    assert paths
    for path in paths:
        source = path.read_text(encoding="utf-8")
        try:
            ast.parse(source, filename=str(path), feature_version=(3, 10))
        except TypeError:
            ast.parse(source, filename=str(path), feature_version=10)
