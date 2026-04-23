from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


@dataclass(frozen=True)
class NotebookCell:
    cell_type: str
    source: list[str]


def load_notebook_cells(path: str | Path) -> list[NotebookCell]:
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    cells: list[NotebookCell] = []
    for cell in data.get("cells", []):
        source = cell.get("source", [])
        if isinstance(source, str):
            source_lines = source.splitlines(True)
        else:
            source_lines = list(source)
        cells.append(NotebookCell(cell_type=cell.get("cell_type", ""), source=source_lines))
    return cells


def find_code_cell(
    path: str | Path,
    required_substrings: Sequence[str],
    prefer_last: bool = True,
) -> NotebookCell:
    cells = load_notebook_cells(path)
    matches: list[NotebookCell] = []
    for cell in cells:
        if cell.cell_type != "code":
            continue
        text = "".join(cell.source)
        if all(s in text for s in required_substrings):
            matches.append(cell)

    if not matches:
        raise ValueError(
            f"No code cell matched required substrings in {path}: {required_substrings}"
        )

    return matches[-1] if prefer_last else matches[0]


def _is_top_level(line: str) -> bool:
    return (line[:1] not in (" ", "\t")) and line.strip() != ""


def trim_cell_to_definitions(
    source_lines: Sequence[str],
    *,
    stop_before_substring: str | None = None,
    stop_after_seen_def: str | None = None,
    keep_top_level_assignments: bool = True,
) -> str:
    """Trim a cell so we keep imports, defs, and (optionally) simple top-level assignments.

    Strategy:
    - If stop_before_substring is provided, stop when encountering it.
    - If stop_after_seen_def is provided, stop once that def has been fully included and we
      then hit the next unrelated top-level statement.

    This is intentionally conservative to avoid executing notebook experiment code.
    """

    kept: list[str] = []
    seen_stop_def = False

    def _allowed_top_level(line: str) -> bool:
        s = line.strip()
        if s == "" or s.startswith("#"):
            return True
        if s.startswith("import ") or s.startswith("from "):
            return True
        if s.startswith("def "):
            return True
        if keep_top_level_assignments and ("=" in s) and (not s.startswith("%")):
            # Heuristic: allow simple assignments like d=2, T=50, pi=np.pi.
            # Disallow things that look like function calls at top-level.
            left, right = s.split("=", 1)
            if "(" in left or ")" in left:
                return False
            if right.lstrip().startswith(("lambda ", "[", "{", "(", "np.", "stats.", "qmc.", "-", "+")):
                return True
            if right.strip().replace(".", "", 1).replace("-", "", 1).isdigit():
                return True
            if right.strip().startswith(("'", '"')):
                return True
            return False
        return False

    for line in source_lines:
        if stop_before_substring is not None and stop_before_substring in line:
            break

        if line.lstrip().startswith("def ") and stop_after_seen_def is not None:
            if stop_after_seen_def in line:
                seen_stop_def = True

        if seen_stop_def and _is_top_level(line) and not line.lstrip().startswith("def "):
            # we've finished the defs section; if this is a new top-level statement that's
            # not import/def/assignment we stop to avoid running experiments.
            if not _allowed_top_level(line):
                break

        if _allowed_top_level(line) or (kept and (line.startswith(" ") or line.startswith("\t"))):
            kept.append(line)

    return "".join(kept)
