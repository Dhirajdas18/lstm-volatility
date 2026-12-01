"""`lv report <topic>`: each topic's numbers and charts, built from committed code only.

Adapted from deep-hedging's dh/reports.py. Topics register here as they ship.
"""

from collections.abc import Callable
from pathlib import Path

REPORTS: dict[str, Callable[[Path], dict]] = {}
