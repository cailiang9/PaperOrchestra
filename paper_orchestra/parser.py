"""Parse single-markdown input into structured sections."""
import re
from dataclasses import dataclass

import yaml

_FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n", re.DOTALL)


@dataclass
class ParsedInput:
    venue: str
    title: str
    idea_summary: str
    experimental_log: str
    figures_info: str


_REQUIRED_SECTIONS = ["Idea Summary", "Experimental Log", "Figures Info"]


def parse_input(md: str) -> ParsedInput:
    md = md.lstrip("\ufeff")  # tolerate UTF-8 BOM from some editors
    fm_match = _FRONTMATTER_RE.match(md)
    if not fm_match:
        raise ValueError("missing YAML frontmatter (--- venue: ... ---)")
    try:
        fm = yaml.safe_load(fm_match.group(1)) or {}
    except yaml.YAMLError as e:
        raise ValueError(f"invalid YAML frontmatter: {e}") from e
    body = md[fm_match.end():]

    sections: dict[str, str] = {}
    current = None
    buf: list[str] = []
    for line in body.splitlines():
        m = re.match(r"^# (.+)$", line)
        if m:
            if current is not None:
                sections[current] = "\n".join(buf).strip()
            current = m.group(1).strip()
            buf = []
        else:
            buf.append(line)
    if current is not None:
        sections[current] = "\n".join(buf).strip()

    for required in _REQUIRED_SECTIONS:
        if required not in sections:
            raise ValueError(f"missing required section: # {required}")

    return ParsedInput(
        venue=fm.get("venue", "neurips"),
        title=fm.get("title", "Untitled"),
        idea_summary=sections["Idea Summary"],
        experimental_log=sections["Experimental Log"],
        figures_info=sections["Figures Info"],
    )
