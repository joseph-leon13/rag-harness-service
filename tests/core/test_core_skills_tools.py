import hashlib

import pytest

from rag_harness_service.core.exceptions import (
    InvalidRequestError,
    UnknownSkillError,
)
from rag_harness_service.harness.skills.loader import FileSkillLoader


def test_bundled_skills_load_with_content_hash_version():
    loader = FileSkillLoader()
    assert {"concise", "compliance-review"} <= set(loader.names())
    skill = loader.load("concise")
    assert skill.version == f"concise@{hashlib.sha256(skill.text.encode()).hexdigest()[:12]}"
    assert skill.text.strip()


@pytest.mark.parametrize(
    "name", ["../etc/passwd", "A", "", "/etc/passwd", "a/b", "a.md", "-x", "x" * 65, "a\n", ".."]
)
def test_bad_names_rejected(name):
    with pytest.raises(InvalidRequestError) as err:
        FileSkillLoader().load(name)
    assert not isinstance(err.value, UnknownSkillError)


def test_unknown_skill():
    with pytest.raises(UnknownSkillError):
        FileSkillLoader().load("does-not-exist")


def test_custom_dir_and_version_changes_with_content(tmp_path):
    (tmp_path / "s1.md").write_text("one")
    loader = FileSkillLoader(tmp_path)
    assert loader.names() == ["s1"]
    v1 = loader.load("s1").version
    (tmp_path / "s1.md").write_text("two")
    assert loader.load("s1").version != v1


def test_names_skip_invalid_files(tmp_path):
    (tmp_path / "Good.md").write_text("x")
    (tmp_path / "ok.md").write_text("x")
    (tmp_path / "note.txt").write_text("x")
    assert FileSkillLoader(tmp_path).names() == ["ok"]


def test_symlink_escape_rejected(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.md").write_text("secret")
    skills = tmp_path / "skills"
    skills.mkdir()
    (skills / "link.md").symlink_to(outside / "secret.md")
    with pytest.raises(InvalidRequestError):
        FileSkillLoader(skills).load("link")
