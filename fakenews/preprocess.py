"""Text cleaning.

The ISOT dataset has a well-known leak: almost every *real* article starts with a
news-agency dateline such as "WASHINGTON (Reuters) -", which fake articles lack.
A model can reach ~99% accuracy just by spotting "(Reuters)". We strip those
datelines so the model has to learn from the writing itself.
"""
from __future__ import annotations

import re

_URL = re.compile(r"https?://\S+|www\.\S+")
_PIC_TWITTER = re.compile(r"pic\.twitter\.com/\S+")
# e.g. "WASHINGTON (Reuters) - ", "NEW YORK/LOS ANGELES (AP) - "
_DATELINE = re.compile(
    r"(?:\b[A-Z][A-Z .,'/-]{1,40}\s)?\((?:Reuters|AP|AFP)\)\s*[-\u2013\u2014:]*\s*"
)
_WHITESPACE = re.compile(r"\s+")


def clean_text(text: str, strip_leaks: bool = True) -> str:
    """Remove URLs, social-media artefacts and (optionally) agency datelines."""
    if not isinstance(text, str):
        return ""
    text = _URL.sub(" ", text)
    text = _PIC_TWITTER.sub(" ", text)
    if strip_leaks:
        text = _DATELINE.sub("", text)
    return _WHITESPACE.sub(" ", text).strip()
