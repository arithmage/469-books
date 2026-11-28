"""The 70 books of the Hellgate Library, as published on TibiaWiki."""

import json
from functools import cache

from ..paths import DATA


@cache
def hellgate():
    """The 70 source books in reading order, as a tuple of {'title', 'text'}."""
    return tuple(json.loads((DATA / "hellgate.json").read_text()))


def texts():
    """The 70 source texts in reading order."""
    return tuple(b["text"] for b in hellgate())
