"""Lightweight temporal normalization for Event Memory time buckets.

Resolves natural temporal references into YYYY-MM-DD day buckets using
deterministic parsing. Uses source_published_at as anchor for relative
references only — never treats publish time itself as event time.

Design goals:
- No heavy NLP dependency (regex + stdlib datetime only)
- Deterministic: same input always produces same output
- Graceful fallback: returns "unknown" when parsing fails
- Auditable: each resolution path is explicit
"""

import re
from datetime import datetime, timedelta

# Month name → number mapping (English + Ukrainian + Russian)
_MONTH_MAP: dict[str, int] = {
    # English
    "january": 1, "jan": 1, "jan.": 1,
    "february": 2, "feb": 2, "feb.": 2,
    "march": 3, "mar": 3, "mar.": 3,
    "april": 4, "apr": 4, "apr.": 4,
    "may": 5,
    "june": 6, "jun": 6, "jun.": 6,
    "july": 7, "jul": 7, "jul.": 7,
    "august": 8, "aug": 8, "aug.": 8,
    "september": 9, "sep": 9, "sep.": 9, "sept": 9, "sept.": 9,
    "october": 10, "oct": 10, "oct.": 10,
    "november": 11, "nov": 11, "nov.": 11,
    "december": 12, "dec": 12, "dec.": 12,
    # Ukrainian
    "січня": 1, "лютого": 2, "березня": 3, "квітня": 4,
    "травня": 5, "червня": 6, "липня": 7, "серпня": 8,
    "вересня": 9, "жовтня": 10, "листопада": 11, "грудня": 12,
    # Russian
    "января": 1, "февраля": 2, "марта": 3, "апреля": 4,
    "мая": 5, "июня": 6, "июля": 7, "августа": 8,
    "сентября": 9, "октября": 10, "ноября": 11, "декабря": 12,
}

# Weekday name → weekday number (Monday=0)
_WEEKDAY_MAP: dict[str, int] = {
    "monday": 0, "mon": 0,
    "tuesday": 1, "tue": 1, "tues": 1,
    "wednesday": 2, "wed": 2,
    "thursday": 3, "thu": 3, "thurs": 3,
    "friday": 4, "fri": 4,
    "saturday": 5, "sat": 5,
    "sunday": 6, "sun": 6,
    # Ukrainian
    "понеділок": 0, "вівторок": 1, "середа": 2, "середу": 2,
    "четвер": 3, "п'ятниця": 4, "п'ятницю": 4,
    "субота": 5, "суботу": 5, "неділя": 6, "неділю": 6,
    # Russian
    "понедельник": 0, "вторник": 1, "среда": 2, "среду": 2,
    "четверг": 3, "пятница": 4, "пятницу": 4,
    "суббота": 5, "субботу": 5, "воскресенье": 6,
}

# -- Regex patterns --------------------------------------------------------

# ISO date: 2026-03-08 or 2026-03-08T01:22:00
_ISO_DATE_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")

# "March 8", "March 8, 2026", "Mar. 8", "8 March", "8 March 2026"
_MONTH_DAY_RE = re.compile(
    r"""
    (?:                         # Two forms:
        (\w+\.?)                # Month name (group 1)
        \s+(\d{1,2})(?!\d)      # Day number (group 2), not part of longer number
        (?:\s*,?\s*(\d{4}))?    # Optional year (group 3)
    |
        (\d{1,2})(?!\d)         # Day number (group 4), not part of longer number
        \s+(\w+\.?)             # Month name (group 5)
        (?:\s+(\d{4}))?         # Optional year (group 6)
    )
    """,
    re.VERBOSE | re.IGNORECASE,
)

# "Month YYYY" without day: "February 2026", "Feb. 2026"
_MONTH_YEAR_RE = re.compile(
    r"^(\w+\.?)\s+(\d{4})$",
    re.IGNORECASE,
)

# Weekday: "on Monday", "Monday", "last Friday"
_WEEKDAY_RE = re.compile(
    r"(?:on\s+|last\s+)?(\w+(?:'\w+)?)",
    re.IGNORECASE,
)


def resolve_time_bucket(
    when_text: str | None,
    source_published_at: str | None = None,
) -> str:
    """Resolve a natural temporal reference into a YYYY-MM-DD day bucket.

    Resolution order:
    1. ISO date extraction (existing behavior)
    2. "Month Day [Year]" patterns ("March 8", "8 March 2026", "28 февраля")
    3. "Month Year" patterns ("February 2026") → first day of month
    4. Weekday references ("Monday", "on Monday") → most recent matching day
    5. Relative references ("today", "yesterday", "this morning")
    6. Fallback when when_text is None/empty: date portion of source_published_at
    7. Final fallback: "unknown"

    Args:
        when_text: Natural temporal reference from LLM extraction.
        source_published_at: Article published timestamp (ISO format).
            Used as anchor for relative references (weekdays, "today",
            "yesterday") AND as a publication-date fallback when when_text
            cannot be resolved.

    Returns:
        "YYYY-MM-DD" string or "unknown" if resolution fails.
    """
    text = when_text.strip() if when_text else ""

    if not text or text.lower() == "null":
        # No parseable temporal reference from the LLM.  Fall back to the
        # article publication date as a coarse daily bucket so that events
        # without explicit timestamps are grouped by the day they were
        # reported rather than all collapsed into the "unknown" magnet key.
        anchor = _parse_anchor(source_published_at)
        if anchor:
            return anchor.strftime("%Y-%m-%d")
        return "unknown"

    anchor = _parse_anchor(source_published_at)

    # 1. ISO date
    iso_match = _ISO_DATE_RE.search(text)
    if iso_match:
        y, m, d = int(iso_match.group(1)), int(iso_match.group(2)), int(iso_match.group(3))
        if _valid_date(y, m, d):
            return f"{y:04d}-{m:02d}-{d:02d}"

    # 2. "Month Day [Year]" — try all matches, pick best
    resolved = _try_month_day(text, anchor)
    if resolved:
        return resolved

    # 3. "Month Year" (no day) → first of month
    resolved = _try_month_year(text)
    if resolved:
        return resolved

    # 4. Relative keywords
    resolved = _try_relative(text, anchor)
    if resolved:
        return resolved

    # 5. Weekday reference
    resolved = _try_weekday(text, anchor)
    if resolved:
        return resolved

    return "unknown"


def _parse_anchor(source_published_at: str | None) -> datetime | None:
    """Parse the anchor timestamp (source_published_at) into a datetime."""
    if not source_published_at:
        return None
    try:
        # Handle various ISO formats
        s = source_published_at.strip().rstrip("Z")
        if "T" in s:
            return datetime.fromisoformat(s).replace(tzinfo=None)
        # Try space-separated
        return datetime.fromisoformat(s.replace(" ", "T")).replace(tzinfo=None)
    except (ValueError, TypeError):
        return None


def _valid_date(year: int, month: int, day: int) -> bool:
    """Check if a year/month/day combo is valid."""
    try:
        datetime(year, month, day)
        return True
    except ValueError:
        return False


def _try_month_day(text: str, anchor: datetime | None) -> str | None:
    """Try to parse "Month Day [Year]" or "Day Month [Year]" patterns."""
    # Strip common prefixes that confuse the regex (e.g. "on 3 March")
    cleaned = re.sub(r"\bon\s+", "", text, flags=re.IGNORECASE)
    for match in _MONTH_DAY_RE.finditer(cleaned):
        # Form 1: Month Day [Year]
        if match.group(1):
            month_str = match.group(1).lower().rstrip(".")
            day = int(match.group(2))
            year_str = match.group(3)
        # Form 2: Day Month [Year]
        elif match.group(4):
            day = int(match.group(4))
            month_str = match.group(5).lower().rstrip(".")
            year_str = match.group(6)
        else:
            continue

        month = _MONTH_MAP.get(month_str)
        if month is None:
            continue

        if year_str:
            year = int(year_str)
        elif anchor:
            year = anchor.year
            # If the resolved date is >6 months in the future, assume previous year
            try:
                candidate = datetime(year, month, day)
                if (candidate - anchor).days > 180:
                    year -= 1
            except ValueError:
                continue
        else:
            # No year info and no anchor — can't resolve fully, use month-day
            # with a reasonable default year
            return None

        if _valid_date(year, month, day):
            return f"{year:04d}-{month:02d}-{day:02d}"

    return None


def _try_month_year(text: str) -> str | None:
    """Try to parse "Month Year" pattern (no day) → first of month."""
    match = _MONTH_YEAR_RE.match(text.strip())
    if not match:
        return None
    month_str = match.group(1).lower().rstrip(".")
    year = int(match.group(2))
    month = _MONTH_MAP.get(month_str)
    if month and 1900 < year < 2100:
        return f"{year:04d}-{month:02d}-01"
    return None


def _try_relative(text: str, anchor: datetime | None) -> str | None:
    """Try to resolve relative references like 'today', 'yesterday', 'this morning'."""
    if not anchor:
        return None

    lower = text.lower().strip()

    if lower in ("today", "this morning", "this afternoon", "this evening", "tonight"):
        return anchor.strftime("%Y-%m-%d")

    if lower in ("yesterday", "last night"):
        dt = anchor - timedelta(days=1)
        return dt.strftime("%Y-%m-%d")

    # "early today", "today early morning" etc.
    if "today" in lower:
        return anchor.strftime("%Y-%m-%d")

    if "yesterday" in lower:
        dt = anchor - timedelta(days=1)
        return dt.strftime("%Y-%m-%d")

    return None


def _try_weekday(text: str, anchor: datetime | None) -> str | None:
    """Try to resolve weekday references like 'Monday', 'on Monday', 'last Friday'."""
    if not anchor:
        return None

    lower = text.lower().strip()

    # Extract potential weekday words
    for word in re.split(r"[\s,]+", lower):
        word_clean = word.strip(".")
        target_weekday = _WEEKDAY_MAP.get(word_clean)
        if target_weekday is not None:
            # Find the most recent occurrence of this weekday
            # relative to the anchor (go back up to 7 days)
            anchor_weekday = anchor.weekday()
            days_back = (anchor_weekday - target_weekday) % 7
            if days_back == 0:
                # Same weekday as anchor — could be today or 7 days ago
                # For "last X" go back 7, otherwise assume same day
                if "last" in lower:
                    days_back = 7
            dt = anchor - timedelta(days=days_back)
            return dt.strftime("%Y-%m-%d")

    return None
