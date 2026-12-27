from core.model.entity_utils import normalize_entity_name, relaxed_match_key, sanitize_name, TRIGRAM_THRESHOLDS

class TestNormalizeEntityName:
    """Test the normalize_entity_name function."""

    def test_lowercase(self):
        assert normalize_entity_name("Vladimir Putin") == "vladimir putin"
        assert normalize_entity_name("NATO") == "nato"

    def test_abbreviation_periods(self):
        """Periods between single chars (abbreviations) are stripped."""
        assert normalize_entity_name("N.A.T.O.") == "nato"
        assert normalize_entity_name("U.S.A.") == "usa"
        assert normalize_entity_name("U.N.") == "un"
        assert normalize_entity_name("I.M.F.") == "imf"

    def test_trailing_period_after_word(self):
        """Trailing period after a word (before space or end) is stripped."""
        assert normalize_entity_name("Donald. Trump") == "donald trump"
        assert normalize_entity_name("Dr. Smith") == "dr smith"

    def test_period_in_regular_abbreviation(self):
        """Abbreviations like Jr., Dr. lose their trailing period."""
        assert normalize_entity_name("Jr.") == "jr"
        assert normalize_entity_name("Martin Luther King Jr.") == "martin luther king jr"

    def test_case_insensitive_matching(self):
        """Different case variants normalize to the same form."""
        assert normalize_entity_name("donald trump") == normalize_entity_name("Donald Trump")
        assert normalize_entity_name("DONALD TRUMP") == normalize_entity_name("Donald Trump")

    def test_punctuation_variants_match(self):
        """Punctuation variants normalize to the same form."""
        assert normalize_entity_name("N.A.T.O.") == normalize_entity_name("NATO")
        assert normalize_entity_name("U.S.A.") == normalize_entity_name("USA")
        assert normalize_entity_name("Donald. Trump") == normalize_entity_name("Donald Trump")

    def test_whitespace_collapse(self):
        """Multiple whitespace characters are collapsed."""
        assert normalize_entity_name("John   Doe") == "john doe"
        assert normalize_entity_name("  Name  ") == "name"

    def test_empty_and_none(self):
        """Edge cases: empty string and None."""
        assert normalize_entity_name("") == ""
        assert normalize_entity_name(None) is None

    def test_unicode_preserved(self):
        """Unicode characters should be preserved."""
        assert normalize_entity_name("François Müller") == "françois müller"
        assert normalize_entity_name("Владимир Путин") == "владимир путин"

    def test_hyphenated_names(self):
        """Hyphens should be preserved."""
        assert normalize_entity_name("Jean-Pierre") == "jean-pierre"

    def test_apostrophe_preserved(self):
        """Apostrophes should be preserved."""
        assert normalize_entity_name("O'Brien") == "o'brien"

    def test_mixed_abbreviation_and_words(self):
        """Mixed text with abbreviations and regular words."""
        assert normalize_entity_name("The U.S. Army") == "the us army"

class TestRelaxedMatchKey:
    """Test relaxed anchored key generation used for pre-create fallback matching."""

    def test_person_title_stripped(self):
        assert relaxed_match_key("President Donald Trump", "person") == "donald trump"

    def test_person_punctuation_collapsed(self):
        assert relaxed_match_key("Gholam-Hossein Mohseni-Ejei", "person") == "gholam hossein mohseni ejei"

    def test_location_hyphen_spacing_collapsed(self):
        assert relaxed_match_key("Deir ez-Zor", "location") == "deir ez zor"

class TestSanitizeName:
    """Test the shared sanitize_name function."""

    def test_newlines_replaced(self):
        assert sanitize_name("Maximilian\nBaum") == "Maximilian Baum"

    def test_tabs_replaced(self):
        assert sanitize_name("John\tDoe") == "John Doe"

    def test_control_chars_replaced(self):
        assert sanitize_name("A\x00B") == "A B"

    def test_none_returns_none(self):
        assert sanitize_name(None) is None

    def test_empty_returns_empty(self):
        assert sanitize_name("") == ""

    def test_normal_text_unchanged(self):
        assert sanitize_name("Vladimir Putin") == "Vladimir Putin"

class TestTrigramConfig:
    """Test trigram threshold configuration."""

    def test_thresholds_exist(self):
        assert "person" in TRIGRAM_THRESHOLDS
        assert "organisation" in TRIGRAM_THRESHOLDS
        assert "location" in TRIGRAM_THRESHOLDS

    def test_location_threshold_highest(self):
        """Location threshold should be the highest (most conservative)."""
        assert TRIGRAM_THRESHOLDS["location"] > TRIGRAM_THRESHOLDS["person"]
        assert TRIGRAM_THRESHOLDS["location"] > TRIGRAM_THRESHOLDS["organisation"]

    def test_thresholds_in_valid_range(self):
        """All thresholds should be between 0 and 1."""
        for entity_type, threshold in TRIGRAM_THRESHOLDS.items():
            assert 0.0 < threshold < 1.0, f"{entity_type} threshold {threshold} out of range"
