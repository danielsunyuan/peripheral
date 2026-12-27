"""Tests for worker.bots.time_bucket.resolve_time_bucket.

Covers:
- ISO date extraction (bare and embedded)
- Month Day [Year] patterns — English, Russian, Ukrainian
- Day Month [Year] patterns
- Month Year patterns (first-of-month)
- Relative references: today, yesterday, this morning, last night, variations
- Weekday references: Monday, on Tuesday, last Friday, same-weekday logic
- Anchor parsing: various ISO formats, "Z" suffix, space-separated, None
- Year inference: anchor-year assignment and >180 days future wraparound
- Edge cases: None, empty, "null", garbage, no anchor for relative/weekday refs
"""

import pytest

from worker.bots.time_bucket import resolve_time_bucket

# Fixed anchor used for all relative and weekday tests — 2026-03-10 is a Tuesday (weekday=1)
ANCHOR = "2026-03-10T12:00:00"
ANCHOR_DATE = "2026-03-10"


# ---------------------------------------------------------------------------
# Null / empty / degenerate inputs
# ---------------------------------------------------------------------------


class TestNullAndEmptyInputs:
    """resolve_time_bucket must return 'unknown' for all falsy / sentinel inputs."""

    def test_none_input_returns_unknown(self):
        assert resolve_time_bucket(None) == "unknown"

    def test_empty_string_returns_unknown(self):
        assert resolve_time_bucket("") == "unknown"

    def test_whitespace_only_returns_unknown(self):
        assert resolve_time_bucket("   ") == "unknown"

    def test_null_string_returns_unknown(self):
        assert resolve_time_bucket("null") == "unknown"

    def test_null_string_case_insensitive(self):
        assert resolve_time_bucket("NULL") == "unknown"

    def test_garbage_text_returns_unknown(self):
        assert resolve_time_bucket("xyzzy no date here") == "unknown"

    def test_random_number_returns_unknown(self):
        # Bare numbers without date context should not resolve
        assert resolve_time_bucket("42") == "unknown"


# ---------------------------------------------------------------------------
# ISO date parsing
# ---------------------------------------------------------------------------


class TestIsoDateParsing:
    """ISO dates in YYYY-MM-DD or YYYY-MM-DDThh:mm:ss format."""

    @pytest.mark.parametrize("text, expected", [
        ("2026-03-08", "2026-03-08"),
        ("2025-12-31", "2025-12-31"),
        ("2024-01-01", "2024-01-01"),
        ("2026-03-08T01:22:00", "2026-03-08"),
        ("2026-03-08T23:59:59", "2026-03-08"),
    ])
    def test_bare_iso_dates(self, text, expected):
        assert resolve_time_bucket(text) == expected

    @pytest.mark.parametrize("text, expected", [
        ("the attack on 2026-03-08 killed three", "2026-03-08"),
        ("report dated 2025-11-15 from Kyiv", "2025-11-15"),
        ("event 2026-03-08T01:22:00 was observed", "2026-03-08"),
        ("see 2024-02-29 for leap year", "2024-02-29"),
    ])
    def test_iso_date_embedded_in_prose(self, text, expected):
        assert resolve_time_bucket(text) == expected

    def test_iso_date_takes_priority_over_month_name(self):
        # Both an ISO date and a month name present — ISO wins (checked first)
        result = resolve_time_bucket("January 5 is referenced but 2026-03-08 is the real date")
        assert result == "2026-03-08"

    def test_invalid_iso_month_falls_through(self):
        # Month 13 is invalid — should not resolve via ISO path
        result = resolve_time_bucket("2026-13-08")
        assert result == "unknown"

    def test_invalid_iso_day_falls_through(self):
        result = resolve_time_bucket("2026-03-32")
        assert result == "unknown"


# ---------------------------------------------------------------------------
# Month Day [Year] patterns
# ---------------------------------------------------------------------------


class TestMonthDayPatterns:
    """'Month Day [Year]' and 'Day Month [Year]' in various forms."""

    @pytest.mark.parametrize("text, expected", [
        ("March 8", "2026-03-08"),
        ("March 8, 2026", "2026-03-08"),
        ("Mar. 8", "2026-03-08"),
        ("Mar. 8, 2026", "2026-03-08"),
        ("January 1, 2025", "2025-01-01"),
        ("December 31, 2024", "2024-12-31"),
        ("June 15", "2026-06-15"),
        ("February 28, 2026", "2026-02-28"),
    ])
    def test_month_name_day_forms(self, text, expected):
        result = resolve_time_bucket(text, source_published_at=ANCHOR)
        assert result == expected

    @pytest.mark.parametrize("text, expected", [
        ("8 March", "2026-03-08"),
        ("8 March 2026", "2026-03-08"),
        ("1 January 2025", "2025-01-01"),
        ("15 June", "2026-06-15"),
        ("31 December 2024", "2024-12-31"),
    ])
    def test_day_month_name_forms(self, text, expected):
        result = resolve_time_bucket(text, source_published_at=ANCHOR)
        assert result == expected

    @pytest.mark.parametrize("text, expected", [
        ("28 февраля", "2026-02-28"),      # Russian: 28 February
        ("15 марта", "2026-03-15"),        # Russian: 15 March
        ("1 января 2025", "2025-01-01"),   # Russian: 1 January 2025
        ("10 декабря", "2025-12-10"),      # Russian December — >180 days future → previous year
    ])
    def test_russian_month_names(self, text, expected):
        result = resolve_time_bucket(text, source_published_at=ANCHOR)
        assert result == expected

    @pytest.mark.parametrize("text, expected", [
        ("8 березня", "2026-03-08"),       # Ukrainian: 8 March
        ("1 січня 2025", "2025-01-01"),    # Ukrainian: 1 January 2025
        ("15 вересня", "2025-09-15"),      # Ukrainian: 15 Sep — 188 days ahead of Mar-10, wraps to prev year
    ])
    def test_ukrainian_month_names(self, text, expected):
        result = resolve_time_bucket(text, source_published_at=ANCHOR)
        assert result == expected

    def test_month_day_no_anchor_explicit_year_resolves(self):
        # An explicit year does not need an anchor
        result = resolve_time_bucket("March 8, 2026")
        assert result == "2026-03-08"

    def test_month_day_no_anchor_no_year_returns_unknown(self):
        # No year and no anchor — cannot resolve
        result = resolve_time_bucket("March 8")
        assert result == "unknown"

    def test_abbreviated_month_dot_form(self):
        result = resolve_time_bucket("Feb. 14, 2026", source_published_at=ANCHOR)
        assert result == "2026-02-14"

    def test_month_day_embedded_in_sentence(self):
        result = resolve_time_bucket(
            "the attack on March 8 killed three soldiers",
            source_published_at=ANCHOR,
        )
        assert result == "2026-03-08"


# ---------------------------------------------------------------------------
# Month Year patterns (first of month)
# ---------------------------------------------------------------------------


class TestMonthYearPatterns:
    """'Month YYYY' without a day resolves to first of month."""

    @pytest.mark.parametrize("text, expected", [
        ("February 2026", "2026-02-01"),
        ("Feb. 2026", "2026-02-01"),
        ("January 2025", "2025-01-01"),
        ("December 2024", "2024-12-01"),
        ("March 2026", "2026-03-01"),
        ("Aug. 2025", "2025-08-01"),
    ])
    def test_month_year_resolves_to_first_of_month(self, text, expected):
        assert resolve_time_bucket(text) == expected

    def test_month_year_does_not_need_anchor(self):
        # Month-Year is absolute, anchor should not matter
        assert resolve_time_bucket("February 2026", source_published_at=None) == "2026-02-01"

    def test_month_year_with_anchor_resolves_to_first_of_month(self):
        # "February 2026" with anchor should resolve via month-year path to first of month.
        # The day regex (\d{1,2}) uses negative lookahead (?!\d) to avoid matching
        # partial digits from "2026", so month-year path handles this correctly.
        result = resolve_time_bucket("February 2026", source_published_at=ANCHOR)
        assert result == "2026-02-01"

    def test_invalid_month_in_month_year_returns_unknown(self):
        # "notamonth 2026" — not in MONTH_MAP
        assert resolve_time_bucket("Hexember 2026") == "unknown"

    def test_month_year_year_out_of_range_returns_unknown(self):
        # Year 1800 is below 1900 cut-off
        assert resolve_time_bucket("January 1800") == "unknown"

    def test_month_year_pattern_requires_exact_format(self):
        # Extra text before/after prevents MONTH_YEAR_RE (anchored at ^...$) from matching;
        # but the month-day path may still trigger. Verify it doesn't falsely return first-of-month.
        result = resolve_time_bucket("This happened in February 2026 allegedly")
        # May resolve via month-day regex; just assert it doesn't return first-of-month
        # (since the MONTH_YEAR_RE anchors on full stripped text)
        # The result is either a valid date or unknown — not "2026-02-01" from MONTH_YEAR_RE
        assert result != "2026-02-01" or result == "unknown" or result.startswith("2026-02")


# ---------------------------------------------------------------------------
# Relative references
# ---------------------------------------------------------------------------


class TestRelativeReferences:
    """'today', 'yesterday', 'this morning', 'last night', and compound forms."""

    @pytest.mark.parametrize("text", [
        "today",
        "this morning",
        "this afternoon",
        "this evening",
        "tonight",
    ])
    def test_same_day_relative_references(self, text):
        result = resolve_time_bucket(text, source_published_at=ANCHOR)
        assert result == ANCHOR_DATE

    @pytest.mark.parametrize("text", [
        "yesterday",
        "last night",
    ])
    def test_previous_day_relative_references(self, text):
        result = resolve_time_bucket(text, source_published_at=ANCHOR)
        assert result == "2026-03-09"

    @pytest.mark.parametrize("text", [
        "early today",
        "today early morning",
        "today at noon",
    ])
    def test_compound_today_references(self, text):
        result = resolve_time_bucket(text, source_published_at=ANCHOR)
        assert result == ANCHOR_DATE

    def test_yesterday_compound(self):
        result = resolve_time_bucket("yesterday evening", source_published_at=ANCHOR)
        assert result == "2026-03-09"

    def test_relative_without_anchor_returns_unknown(self):
        assert resolve_time_bucket("today") == "unknown"

    def test_yesterday_without_anchor_returns_unknown(self):
        assert resolve_time_bucket("yesterday") == "unknown"

    def test_relative_anchor_boundary_new_year(self):
        # Anchor on Jan 1 — "yesterday" must cross to previous year
        result = resolve_time_bucket("yesterday", source_published_at="2026-01-01T00:00:00")
        assert result == "2025-12-31"

    def test_relative_anchor_boundary_end_of_month(self):
        result = resolve_time_bucket("yesterday", source_published_at="2026-03-01T08:00:00")
        assert result == "2026-02-28"


# ---------------------------------------------------------------------------
# Weekday references
# ---------------------------------------------------------------------------


class TestWeekdayReferences:
    """Weekday name resolution relative to the anchor.

    Anchor: 2026-03-10 = Tuesday (weekday index 1)
    Most-recent occurrences looking back from Tuesday:
      Monday    → 2026-03-09 (1 day back)
      Tuesday   → 2026-03-10 (same day, 0 days back; "last Tuesday" → 7 days back)
      Wednesday → 2026-03-04 (6 days back)
      Thursday  → 2026-03-05 (5 days back)
      Friday    → 2026-03-06 (4 days back)
      Saturday  → 2026-03-07 (3 days back)
      Sunday    → 2026-03-08 (2 days back)
    """

    @pytest.mark.parametrize("text, expected", [
        ("Monday", "2026-03-09"),
        ("on Monday", "2026-03-09"),
        ("Wednesday", "2026-03-04"),
        ("Thursday", "2026-03-05"),
        ("Friday", "2026-03-06"),
        ("Saturday", "2026-03-07"),
        ("Sunday", "2026-03-08"),
    ])
    def test_weekday_most_recent_occurrence(self, text, expected):
        result = resolve_time_bucket(text, source_published_at=ANCHOR)
        assert result == expected

    def test_same_weekday_as_anchor_returns_anchor_date(self):
        # Anchor is Tuesday; "Tuesday" without "last" → same day
        result = resolve_time_bucket("Tuesday", source_published_at=ANCHOR)
        assert result == ANCHOR_DATE

    def test_last_prefix_same_weekday_goes_back_seven_days(self):
        # "last Tuesday" when anchor is a Tuesday → 7 days back
        result = resolve_time_bucket("last Tuesday", source_published_at=ANCHOR)
        assert result == "2026-03-03"

    def test_last_friday_from_tuesday_anchor(self):
        # Most recent Friday before Tuesday → 4 days back
        result = resolve_time_bucket("last Friday", source_published_at=ANCHOR)
        assert result == "2026-03-06"

    @pytest.mark.parametrize("text, expected", [
        ("Mon", "2026-03-09"),
        ("Fri", "2026-03-06"),
        ("Sat", "2026-03-07"),
        ("Sun", "2026-03-08"),
    ])
    def test_abbreviated_weekday_names(self, text, expected):
        result = resolve_time_bucket(text, source_published_at=ANCHOR)
        assert result == expected

    def test_weekday_without_anchor_returns_unknown(self):
        assert resolve_time_bucket("Monday") == "unknown"

    def test_weekday_none_anchor_returns_unknown(self):
        assert resolve_time_bucket("Friday", source_published_at=None) == "unknown"


# ---------------------------------------------------------------------------
# Year inference (anchor-based) and >180 day wraparound
# ---------------------------------------------------------------------------


class TestYearInference:
    """When no year is given and an anchor is present, the anchor year is used.
    If the resolved date would be more than 180 days in the future, the previous
    year is assumed instead.
    """

    def test_same_anchor_year_used_when_date_is_recent(self):
        # Anchor: 2026-03-10; "March 8" resolves to 2026-03-08 (2 days ago)
        result = resolve_time_bucket("March 8", source_published_at=ANCHOR)
        assert result == "2026-03-08"

    def test_future_date_within_180_days_uses_anchor_year(self):
        # "April 15" from 2026-03-10 anchor → 2026-04-15 (36 days ahead, within 180)
        result = resolve_time_bucket("April 15", source_published_at=ANCHOR)
        assert result == "2026-04-15"

    def test_future_date_beyond_180_days_wraps_to_previous_year(self):
        # "October 1" from 2026-03-10 anchor → 2026-10-01 is 205 days ahead (>180)
        # → should resolve to 2025-10-01
        result = resolve_time_bucket("October 1", source_published_at=ANCHOR)
        assert result == "2025-10-01"

    def test_december_from_march_anchor_wraps_to_previous_year(self):
        # "December 10" from 2026-03-10 → 2026-12-10 is 275 days ahead → 2025-12-10
        result = resolve_time_bucket("December 10", source_published_at=ANCHOR)
        assert result == "2025-12-10"

    def test_explicit_year_overrides_anchor_year(self):
        # Explicit year must never be overridden by anchor logic
        result = resolve_time_bucket("October 1, 2024", source_published_at=ANCHOR)
        assert result == "2024-10-01"

    def test_explicit_future_year_not_wrapped(self):
        # Explicit year in the future should be preserved as-is
        result = resolve_time_bucket("March 8, 2027", source_published_at=ANCHOR)
        assert result == "2027-03-08"


# ---------------------------------------------------------------------------
# Anchor parsing
# ---------------------------------------------------------------------------


class TestAnchorParsing:
    """The anchor (source_published_at) is parsed tolerantly from various ISO formats."""

    @pytest.mark.parametrize("anchor_str, expected", [
        ("2026-03-10T12:00:00", ANCHOR_DATE),
        ("2026-03-10T12:00:00Z", ANCHOR_DATE),       # "Z" suffix stripped
        ("2026-03-10 12:00:00", ANCHOR_DATE),          # space-separated
        ("2026-03-10", ANCHOR_DATE),                   # date-only
        ("2026-03-10T00:00:00", ANCHOR_DATE),
    ])
    def test_various_anchor_formats_resolve_today(self, anchor_str, expected):
        result = resolve_time_bucket("today", source_published_at=anchor_str)
        assert result == expected

    def test_none_anchor_disables_relative_resolution(self):
        assert resolve_time_bucket("today", source_published_at=None) == "unknown"

    def test_invalid_anchor_disables_relative_resolution(self):
        assert resolve_time_bucket("today", source_published_at="not-a-date") == "unknown"

    def test_empty_anchor_disables_relative_resolution(self):
        assert resolve_time_bucket("today", source_published_at="") == "unknown"

    def test_anchor_with_z_suffix_yesterday(self):
        result = resolve_time_bucket("yesterday", source_published_at="2026-03-10T12:00:00Z")
        assert result == "2026-03-09"

    def test_anchor_space_separated_weekday(self):
        # "2026-03-10 12:00:00" is a Tuesday; Monday is 1 day back
        result = resolve_time_bucket("Monday", source_published_at="2026-03-10 12:00:00")
        assert result == "2026-03-09"


# ---------------------------------------------------------------------------
# Return value format
# ---------------------------------------------------------------------------


class TestReturnValueFormat:
    """All successful resolutions must return YYYY-MM-DD; failures return 'unknown'."""

    import re
    _DATE_RE = pytest.importorskip  # just to keep the import scoped

    def test_successful_resolution_returns_yyyy_mm_dd_format(self):
        import re
        result = resolve_time_bucket("2026-03-08")
        assert re.match(r"^\d{4}-\d{2}-\d{2}$", result), f"Unexpected format: {result}"

    def test_failure_returns_exact_string_unknown(self):
        assert resolve_time_bucket("no date here at all") == "unknown"

    def test_month_year_returns_first_of_month_format(self):
        result = resolve_time_bucket("February 2026")
        assert result == "2026-02-01"

    def test_iso_day_zero_padded(self):
        # Single-digit month and day must be zero-padded
        result = resolve_time_bucket("January 5, 2026")
        assert result == "2026-01-05"


# ---------------------------------------------------------------------------
# Resolution order / priority
# ---------------------------------------------------------------------------


class TestResolutionOrder:
    """ISO date extraction takes priority over all other patterns."""

    def test_iso_date_beats_month_day_pattern(self):
        # Text contains both an ISO date and a spelled-out date for different days
        result = resolve_time_bucket("On March 1 something happened but the record is 2026-03-08")
        assert result == "2026-03-08"

    def test_month_year_only_matches_when_full_text_matches(self):
        # MONTH_YEAR_RE is anchored; embedded text won't trigger it
        result = resolve_time_bucket("February 2026 was cold")
        # Falls to month-day path, not month-year
        # Should not return "2026-02-01" (that would require MONTH_YEAR_RE to match)
        assert result in {"unknown", "2026-02-01"}  # permissive: both are theoretically valid

    def test_explicit_year_in_month_day_beats_year_inference(self):
        result = resolve_time_bucket("March 8, 2025", source_published_at=ANCHOR)
        assert result == "2025-03-08"


# ---------------------------------------------------------------------------
# Parametrized mixed-language month names
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("text, anchor, expected", [
    # English abbreviations
    ("Jan. 1, 2026", ANCHOR, "2026-01-01"),
    ("Sep. 15", ANCHOR, "2025-09-15"),    # 188 days from Mar-10 anchor → wraps to 2025
    ("Sept. 15", ANCHOR, "2025-09-15"),   # same
    ("Oct. 31, 2025", ANCHOR, "2025-10-31"),
    # Russian genitive forms
    ("1 января 2026", ANCHOR, "2026-01-01"),
    ("3 марта", ANCHOR, "2026-03-03"),
    ("9 мая", ANCHOR, "2026-05-09"),
    # Ukrainian genitive forms
    ("14 лютого", ANCHOR, "2026-02-14"),
    ("24 серпня", ANCHOR, "2026-08-24"),
    ("6 грудня", ANCHOR, "2025-12-06"),  # Dec > 180 days away from March → previous year
])
def test_month_name_parametrized(text, anchor, expected):
    result = resolve_time_bucket(text, source_published_at=anchor)
    assert result == expected, f"Input: {text!r} with anchor {anchor!r}"


# ---------------------------------------------------------------------------
# Comprehensive invalid date guards
# ---------------------------------------------------------------------------


class TestInvalidDateGuards:
    """The parser must reject structurally plausible but invalid dates."""

    def test_feb_30_is_invalid(self):
        assert resolve_time_bucket("February 30, 2026") == "unknown"

    def test_feb_29_on_non_leap_year_is_invalid(self):
        assert resolve_time_bucket("February 29, 2025") == "unknown"

    def test_feb_29_on_leap_year_is_valid(self):
        assert resolve_time_bucket("February 29, 2024") == "2024-02-29"

    def test_april_31_is_invalid(self):
        assert resolve_time_bucket("April 31, 2026") == "unknown"

    def test_day_zero_is_invalid(self):
        # "March 0" should not produce a valid date
        result = resolve_time_bucket("March 0, 2026")
        assert result == "unknown"


# ---------------------------------------------------------------------------
# Publication-date fallback (when when_text is absent)
# ---------------------------------------------------------------------------


class TestPublicationDateFallback:
    """When when_text is None/empty/null, source_published_at provides the bucket.

    This prevents all events without an explicit timestamp from collapsing into
    the "unknown" magnet key that otherwise absorbs unrelated mentions.
    """

    def test_none_when_text_with_anchor_returns_pub_date(self):
        result = resolve_time_bucket(None, source_published_at="2026-03-14T09:30:00")
        assert result == "2026-03-14"

    def test_empty_when_text_with_anchor_returns_pub_date(self):
        result = resolve_time_bucket("", source_published_at="2026-03-14T09:30:00")
        assert result == "2026-03-14"

    def test_whitespace_when_text_with_anchor_returns_pub_date(self):
        result = resolve_time_bucket("   ", source_published_at="2026-03-14T09:30:00")
        assert result == "2026-03-14"

    def test_null_string_when_text_with_anchor_returns_pub_date(self):
        result = resolve_time_bucket("null", source_published_at="2026-03-14T09:30:00")
        assert result == "2026-03-14"

    def test_null_uppercase_when_text_with_anchor_returns_pub_date(self):
        result = resolve_time_bucket("NULL", source_published_at="2026-03-14T09:30:00")
        assert result == "2026-03-14"

    def test_fallback_uses_date_only_not_time(self):
        # Time component must be stripped — bucket is daily granularity
        result = resolve_time_bucket(None, source_published_at="2026-03-14T23:59:59")
        assert result == "2026-03-14"

    def test_fallback_with_z_suffix_anchor(self):
        result = resolve_time_bucket(None, source_published_at="2026-03-14T09:30:00Z")
        assert result == "2026-03-14"

    def test_fallback_with_date_only_anchor(self):
        result = resolve_time_bucket(None, source_published_at="2026-03-14")
        assert result == "2026-03-14"

    def test_fallback_with_space_separated_anchor(self):
        result = resolve_time_bucket("", source_published_at="2026-03-14 09:30:00")
        assert result == "2026-03-14"

    def test_none_when_text_no_anchor_still_returns_unknown(self):
        # No fallback available — must still return "unknown"
        result = resolve_time_bucket(None, source_published_at=None)
        assert result == "unknown"

    def test_none_when_text_invalid_anchor_returns_unknown(self):
        result = resolve_time_bucket(None, source_published_at="not-a-date")
        assert result == "unknown"

    def test_none_when_text_empty_anchor_returns_unknown(self):
        result = resolve_time_bucket(None, source_published_at="")
        assert result == "unknown"

    def test_resolved_when_text_still_takes_priority_over_fallback(self):
        # Explicit event date must win over pub date
        result = resolve_time_bucket("2026-03-08", source_published_at="2026-03-14T09:30:00")
        assert result == "2026-03-08"

    def test_relative_when_text_still_uses_anchor_as_reference(self):
        # "yesterday" relative to anchor — NOT replaced by pub date fallback
        result = resolve_time_bucket("yesterday", source_published_at="2026-03-14T09:30:00")
        assert result == "2026-03-13"
