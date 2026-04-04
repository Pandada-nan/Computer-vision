"""Read class names from YOLO/Roboflow data.yaml for CLI defaults."""
from __future__ import annotations

import re
from pathlib import Path
from typing import List


def load_class_names_from_data_yaml(path: Path) -> List[str]:
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(str(path))
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore
    except ImportError:
        yaml = None
    if yaml is not None:
        data = yaml.safe_load(text)
        if isinstance(data, dict) and "names" in data:
            names = data["names"]
            if isinstance(names, dict):
                return [str(names[k]) for k in sorted(names, key=lambda x: int(x))]
            if isinstance(names, list):
                return [str(x) for x in names]
    # Fallback: names:\n 0: foo\n 1: bar
    m = re.search(r"names:\s*\n((?:[ \t]*\d+\s*:\s*[^#\n]+\n?)+)", text)
    if m:
        pairs: list[tuple[int, str]] = []
        for ln in m.group(1).strip().splitlines():
            mm = re.match(r"^[ \t]*(\d+)\s*:\s*([^\n#]+)", ln)
            if mm:
                pairs.append((int(mm.group(1)), mm.group(2).strip()))
        if pairs:
            pairs.sort(key=lambda x: x[0])
            return [p[1] for p in pairs]
    # Fallback: names: ['a', 'b', ...]
    m = re.search(r"names:\s*\[(.*?)\]", text, re.DOTALL)
    if not m:
        raise ValueError(f"Could not parse names from {path}")
    inner = m.group(1)
    parts = re.findall(r"'([^']*)'|\"([^\"]*)\"", inner)
    out = [a or b for a, b in parts]
    if not out:
        raise ValueError(f"Empty names in {path}")
    return out
