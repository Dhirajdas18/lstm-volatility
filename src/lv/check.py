"""The once-only 2021-2026 check: a guard file that is marked running before any 2021+ read.

claim, _save and sha follow deep-hedging/src/dh/check.py (claim/_save/weights_sha); here the
pins are files or dicts named in the guard's "pins" map.
"""

import hashlib
import json
import os
from pathlib import Path


def sha(x) -> str:
    """sha256 of a file's bytes (Path) or of a dict's sorted JSON."""
    b = x.read_bytes() if isinstance(x, Path) else json.dumps(x, sort_keys=True).encode()
    return hashlib.sha256(b).hexdigest()


def claim(path: Path, pins: dict) -> dict:
    """Mark a pending check as running (so a crash still blocks a second run); refuse otherwise or
    when any pinned item differs from the sha256 in the file's "pins". Returns the guard."""
    rule = json.loads(path.read_text(encoding="utf-8"))
    if rule.get("status") != "pending":
        raise RuntimeError(f"the check has status {rule.get('status')!r}: it runs once only")
    want = rule["pins"]
    if set(pins) != set(want) or any(sha(v) != want[k] for k, v in pins.items()):
        raise RuntimeError("the pinned items differ from the ones in the check file")
    rule["status"] = "running"
    _save(path, rule)
    return rule


def _save(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
