"""File-backed skill loader. Names are validated against a strict pattern and the resolved path
must sit directly inside the skills directory."""

import hashlib
import re
from pathlib import Path
from typing import Final

from rag_harness_service.core.exceptions import InvalidRequestError, UnknownSkillError
from rag_harness_service.harness.context import Skill

SKILL_NAME_RE: Final = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


class FileSkillLoader:
    def __init__(self, directory: Path | None = None) -> None:
        self._dir = (directory or Path(__file__).parent).resolve()

    def load(self, name: str) -> Skill:
        if not isinstance(name, str) or not SKILL_NAME_RE.fullmatch(name):
            raise InvalidRequestError("invalid skill name")
        path = (self._dir / f"{name}.md").resolve()
        if path.parent != self._dir:
            raise InvalidRequestError("invalid skill name")
        if not path.is_file():
            raise UnknownSkillError(f"unknown skill: {name}", details={"skill": name})
        text = path.read_text(encoding="utf-8")
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        return Skill(name=name, text=text, version=f"{name}@{digest}")

    def names(self) -> list[str]:
        return sorted(
            p.stem
            for p in self._dir.glob("*.md")
            if p.is_file() and SKILL_NAME_RE.fullmatch(p.stem)
        )
