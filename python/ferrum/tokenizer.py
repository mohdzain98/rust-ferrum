"""Python twin of the Rust simple-v1 tokenizer (crates/common/src/tokenizer.rs).

Lowercase, then keep maximal runs of alphanumeric characters. The regex
[^\\W_]+ matches exactly the characters where str.isalnum() is True (checked
over every Unicode code point), so it is a fast form of the spec in docs/formats.md.
"""

import re

TOKENIZER_NAME = "simple-v1"
_TOKEN = re.compile(r"[^\W_]+")


def tokenize(text: str) -> list[str]:
    """Split text into lowercase alphanumeric tokens, per the simple-v1 spec."""
    return _TOKEN.findall(text.lower())


def indexed_text(row: dict) -> str:
    """Return the text that gets indexed for a corpus or query row.

    Corpus rows use title + " " + text; query rows have no title.
    """
    return f"{row.get('title', '')} {row['text']}"
