"""
Skill index — progressive disclosure.

Boot loads YAML frontmatter (name, description, tools, max_rounds, triggers).
The procedure body is read from disk only when a Skill is selected.
"""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

# app/services/harness/skills.py → repo root
_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SKILLS_DIR = _REPO_ROOT / "agents" / "harness" / "skills"

# Skills that never escalate a query by themselves. single-shot is the implicit
# default path; retry is triggered by empty / insufficient Evidence.
_NON_ESCALATION = frozenset({"single-shot-knowledge", "retry-on-insufficient"})

_FRONTMATTER = re.compile(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", re.DOTALL)


@dataclass
class SkillMeta:
    name: str
    description: str
    tools: list[str] = field(default_factory=list)
    max_rounds: int = 3
    triggers: list[str] = field(default_factory=list)
    path: Path = field(default_factory=Path)
    _body: str | None = field(default=None, repr=False)

    def body(self) -> str:
        """Full SKILL.md procedure — loaded only when this skill is selected."""
        if self._body is None:
            _meta, body = _parse_skill_md(self.path.read_text(encoding="utf-8"))
            self._body = body
        return self._body


_index: dict[str, SkillMeta] = {}
_index_lock = threading.Lock()
_loaded = False


def _parse_simple_yaml_scalar(value: str) -> str | int | list[str]:
    value = value.strip()
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [item.strip().strip("\"'") for item in inner.split(",") if item.strip()]
    if value.startswith(("'", '"')) and value.endswith(("'", '"')) and len(value) >= 2:
        return value[1:-1]
    if value.isdigit():
        return int(value)
    return value


def _parse_frontmatter_block(raw: str) -> dict:
    meta: dict = {}
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        key, _, rest = stripped.partition(":")
        meta[key.strip()] = _parse_simple_yaml_scalar(rest)
    return meta


def _parse_skill_md(text: str) -> tuple[dict, str]:
    match = _FRONTMATTER.match(text)
    if not match:
        return {}, text
    return _parse_frontmatter_block(match.group(1)), match.group(2).strip()


def load_skill_index(skills_dir: Path | None = None) -> dict[str, SkillMeta]:
    """Load Skill *metadata* from disk. Safe to call at boot and in tests."""
    global _index, _loaded
    directory = skills_dir or DEFAULT_SKILLS_DIR
    found: dict[str, SkillMeta] = {}
    if directory.is_dir():
        for skill_md in sorted(directory.glob("*/SKILL.md")):
            meta, _body = _parse_skill_md(skill_md.read_text(encoding="utf-8"))
            name = str(meta.get("name") or skill_md.parent.name)
            tools = meta.get("tools") or []
            triggers = meta.get("triggers") or []
            if isinstance(tools, str):
                tools = [tools]
            if isinstance(triggers, str):
                triggers = [triggers]
            found[name] = SkillMeta(
                name=name,
                description=str(meta.get("description") or ""),
                tools=[str(t) for t in tools],
                max_rounds=int(meta.get("max_rounds") or 3),
                triggers=[str(t) for t in triggers],
                path=skill_md,
            )
    else:
        logger.warning("Harness skills directory missing: %s", directory)

    with _index_lock:
        _index = found
        _loaded = True
    logger.info("Harness skill index loaded: %s", sorted(found))
    return found


def get_skill_index() -> dict[str, SkillMeta]:
    """Return the boot index, loading it lazily if lifespan has not run."""
    if not _loaded:
        load_skill_index()
    return _index


def get_skill(name: str) -> SkillMeta | None:
    return get_skill_index().get(name)


def reset_skill_index() -> None:
    """Test helper — drop the singleton so the next load is fresh."""
    global _index, _loaded
    with _index_lock:
        _index = {}
        _loaded = False


def match_escalation_skill(query: str) -> str | None:
    """Cheap keyword match over Skill triggers / descriptions.

    `single-shot-knowledge` and `retry-on-insufficient` never win here: the
    first is the implicit default path, the second is evidence-triggered.
    No embedding call — fail toward "no match" so simple lookups stay simple.
    """
    haystack = query.lower()
    if not haystack.strip():
        return None

    best_name: str | None = None
    best_score = 0
    best_span = 0
    for skill in get_skill_index().values():
        if skill.name in _NON_ESCALATION:
            continue
        phrases = [t.lower() for t in skill.triggers if t]
        score = sum(1 for phrase in phrases if phrase and phrase in haystack)
        longest = max((len(p) for p in phrases if p in haystack), default=0)
        if score > best_score or (score == best_score and longest > best_span):
            if score > 0:
                best_score = score
                best_span = longest
                best_name = skill.name
    return best_name
