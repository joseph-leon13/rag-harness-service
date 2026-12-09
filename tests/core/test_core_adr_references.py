"""Every docs/adr/*.md path named in src/ (error messages, comments) and every ADR link in README.md
must exist: the removed-settings error tells an operator to read an ADR, so a rename or a typo
would send them to nothing."""

import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ADR_PATH = re.compile(r"docs/adr/[A-Za-z0-9._-]+\.md")


def missing_adr_references(root: Path) -> list[str]:
    """`file: path` for each ADR path under src/ or in README.md that is not a file under root."""
    sources = [*sorted((root / "src").rglob("*.py")), root / "README.md"]
    missing = []
    for source in sources:
        for path in sorted(set(ADR_PATH.findall(source.read_text(encoding="utf-8")))):
            if not (root / path).is_file():
                missing.append(f"{source.relative_to(root)}: {path}")
    return missing


def test_every_adr_path_named_in_src_and_the_readme_exists():
    assert missing_adr_references(PROJECT_ROOT) == []


def test_the_fips_adr_named_by_the_removed_settings_message_exists():
    from rag_harness_service.core.config import REMOVED_SETTINGS

    named = {m for text in REMOVED_SETTINGS.values() for m in ADR_PATH.findall(text)}

    assert named == {"docs/adr/0003-fips-and-govcloud-not-configured-here.md"}
    assert (PROJECT_ROOT / next(iter(named))).is_file()


def test_a_reference_to_a_missing_adr_is_reported(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "docs" / "adr").mkdir(parents=True)
    (tmp_path / "docs" / "adr" / "0001-real.md").write_text("x")
    (tmp_path / "src" / "a.py").write_text(
        'MSG = "see docs/adr/0009-gone.md and docs/adr/0001-real.md"\n'
    )
    (tmp_path / "README.md").write_text("[adr](docs/adr/0008-also-gone.md)\n")

    assert missing_adr_references(tmp_path) == [
        "src/a.py: docs/adr/0009-gone.md",
        "README.md: docs/adr/0008-also-gone.md",
    ]
