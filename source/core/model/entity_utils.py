"""
Shared utilities for entity name normalization and fuzzy matching.

Extracts common logic from entity_person.py, entity_organisation.py,
and entity_location.py to avoid duplication.
"""

import os
import re

# Feature flag: enable trigram (Layer 2) fuzzy matching.
# Set FUZZY_MATCHING_ENABLED=false to disable trigram lookups while keeping
# Layer 1 (normalization) and Layer 3 (alias) active.
FUZZY_MATCHING_ENABLED = os.environ.get("FUZZY_MATCHING_ENABLED", "true").lower() in ("true", "1", "yes")

# Per-entity-type similarity thresholds for pg_trgm matching.
# Higher = stricter (fewer false positives, more false negatives).
TRIGRAM_THRESHOLDS = {
    "person": 0.7,        # High — person names must be very similar
    "organisation": 0.65,  # Medium — org names have more variation
    "location": 0.8,       # Very high — "Georgia" country vs "Georgia" US state
}

# Common person title/honorific prefixes for canonicalization.
# Applied conservatively as a fallback matching key only.
PERSON_TITLE_PREFIX_RE = re.compile(
    r"^(mr|mrs|ms|sir|dr|prof|president|prime minister|pm|ayatollah)\s+",
    re.IGNORECASE,
)


def sanitize_name(name: str) -> str:
    """
    Sanitize entity names by removing control characters.

    Replaces newlines, carriage returns, tabs, and other control chars with spaces.
    Collapses multiple spaces into one and strips leading/trailing whitespace.

    Args:
        name: The input name string

    Returns:
        Sanitized name string
    """
    if not name:
        return name
    # Replace control characters (newlines, tabs, etc.) with spaces
    sanitized = re.sub(r'[\r\n\t\x00-\x1f\x7f]', ' ', name)
    # Collapse multiple spaces into one
    sanitized = re.sub(r' +', ' ', sanitized)
    # Strip leading/trailing whitespace
    return sanitized.strip()


def normalize_entity_name(name: str) -> str:
    """
    Normalize entity name for deduplication matching.

    Mirrors the SQL normalize_entity_name() function so Python lookups
    produce the same normalized form as the database column.

    Steps:
        1. Lowercase
        2. Normalize smart/curly quotes to ASCII equivalents
        3. Strip periods within abbreviations: "N.A.T.O." -> "nato"
        4. Strip trailing periods after words: "Donald. Trump" -> "donald trump"
        5. Collapse whitespace and trim

    Args:
        name: The input name string (should already be sanitized)

    Returns:
        Normalized name string suitable for exact matching

    Examples:
        >>> normalize_entity_name("Donald. Trump")
        'donald trump'
        >>> normalize_entity_name("N.A.T.O.")
        'nato'
        >>> normalize_entity_name("U.S.A.")
        'usa'
        >>> normalize_entity_name("People\u2019s Liberation Army")
        "people's liberation army"
    """
    if not name:
        return name

    result = name.lower()

    # Normalize smart/curly quotes to ASCII equivalents
    result = result.replace('\u2018', "'").replace('\u2019', "'")  # single quotes
    result = result.replace('\u201c', '').replace('\u201d', '')    # double quotes (remove)
    result = result.replace('\u2014', ' ')                         # em dash → space
    result = result.replace('\u2013', '-')                         # en dash → hyphen

    # Strip periods between single chars (abbreviations): "n.a.t.o." -> "nato"
    # Match: single word-char followed by period followed by word-char
    result = re.sub(r'(\w)\.(?=\w)', r'\1', result)

    # Strip trailing period after word chars (before space or end):
    # "donald. trump" -> "donald trump", remaining "nato." -> "nato"
    result = re.sub(r'(\w)\.(\s|$)', r'\1\2', result)

    # Collapse whitespace and trim
    result = re.sub(r'\s+', ' ', result).strip()

    return result


def relaxed_match_key(name: str, entity_type: str) -> str:
    """
    Build a conservative fallback key for anchored matching.

    This is intentionally broader than normalize_entity_name() and is used only
    as a pre-create fallback to avoid obvious duplicate variants.
    """
    normalized = normalize_entity_name(name)
    if not normalized:
        return normalized

    # For person entities, strip common title prefixes to anchor variants like
    # "President Donald Trump" to "Donald Trump".
    if entity_type == "person":
        normalized = PERSON_TITLE_PREFIX_RE.sub("", normalized)

    # Remove punctuation/hyphen differences and collapse to alnum+space.
    normalized = re.sub(r"[^\w\s]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def compact_alnum_key(value: str | None) -> str:
    """
    Collapse a normalized/relaxed value to lowercase alnum-only key.

    Used for cross-database fallback matching when SQL regex functions are
    unavailable (e.g. SQLite test environment).
    """
    if not value:
        return ""
    return re.sub(r"[^0-9a-z]", "", value.lower())
