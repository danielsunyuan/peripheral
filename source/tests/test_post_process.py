import pytest
import natural_language_processing.post_process as pp


@pytest.mark.parametrize(
    "s,expected",
    [
        (" Marty   Friedman ", "marty friedman"),
        ("A\tB\nC", "a b c"),
        ("  ÄÖ Ü  ", "äö ü"),
        ("", ""),
    ],
)
def test_normalize(s, expected):
    assert pp.normalize(s) == expected


@pytest.mark.parametrize(
    "name,expected",
    [
        ("ralf schumacher", ["ralf", "schumacher"]),
        ("Jean-Luc Picard", ["Jean", "Luc", "Picard"]),
        ("Sean O’Connor", ["Sean", "O", "Connor"]),
        ("Hans Müller-Lüdenscheidt", ["Hans", "Müller", "Lüdenscheidt"]),
        ("APT29", ["APT29"]),
        ("", []),
    ],
)
def test_tokenize_name(name, expected):
    assert pp.tokenize_name(name) == expected


@pytest.mark.parametrize(
    "word,expected",
    [
        ("chinesische", "chinesisch"),
        ("Chinesischen", "Chinesisch"),
        ("russische", "russisch"),
        ("Russischem", "Russisch"),
        ("französisches", "französisch"),
        ("deutsche", "deutsch"),
        ("deutschen", "deutsch"),
        ("deutscher", "deutsch"),
        ("deutschem", "deutsch"),
        ("österreicher", "österreich"),
        ("spanisch", "spanisch"),
        ("polnisch", "polnisch"),
    ],
)
def test_normalize_de_demonym_form(word, expected):
    assert pp.normalize_de_demonym_form(word) == expected






@pytest.mark.parametrize(
    "entities,expected",
    [
        (
            [{"text": "Commodore 64.", "label": "Product"}],
            [{"text": "Commodore 64", "label": "Product"}],
        ),
        (
            [{"text": "Hello!", "label": "MISC"}],
            [{"text": "Hello", "label": "MISC"}],
        ),
        (
            [{"text": "?Berlin?", "label": "Location"}],
            [{"text": "Berlin", "label": "Location"}],
        ),
        (
            [{"text": "!!!Wow!!!", "label": "MISC"}],
            [{"text": "Wow", "label": "MISC"}],
        ),
        (
            [{"text": "Jean-Luc", "label": "Person"}],
            [{"text": "Jean-Luc", "label": "Person"}],
        ),
        (
            [
                {"text": "Paris,", "label": "Location"},
                {"text": "London;", "label": "Location"},
            ],
            [
                {"text": "Paris", "label": "Location"},
                {"text": "London", "label": "Location"},
            ],
        ),
    ],
)
def test_remove_leading_trailing_punctuation(entities, expected):
    assert pp.remove_leading_trailing_punctuation(entities) == expected


def test_deduplication():
    raw_entities = [
        ("Drone", "Product"),
        ("drone", "Product"),
        ("Karl Landsteiner", "Person"),
        ("karl Landsteiner", "Person"),
        ("Apple", "Organization"),
        ("apple", "Product"),
        ("united Nations", "Organization"),
        ("United Nations", "Organization"),
    ]
    raw_entities = [{"text": e[0], "label": e[1]} for e in raw_entities]
    processed_entities = pp.deduplication(raw_entities)
    assert processed_entities == [
        {"text": "Drone", "label": "Product"},
        {"text": "Karl Landsteiner", "label": "Person"},
        {"text": "Apple", "label": "Organization"},
        {"text": "apple", "label": "Product"},
        {"text": "United Nations", "label": "Organization"},
    ]




@pytest.mark.parametrize(
    "entities,expected",
    [
        (
            [
                {"text": "Willem Defoe", "label": "Person"},
                {"text": "Defoe", "label": "Person"},
                {"text": "Random Corp", "label": "Organization"},
            ],
            [
                {"text": "Willem Defoe", "label": "Person"},
                {"text": "Random Corp", "label": "Organization"},
            ],
        ),
        (
            [
                {"text": "Defoe", "label": "Person"},
                {"text": "Random Corp", "label": "Organization"},
            ],
            [
                {"text": "Defoe", "label": "Person"},
                {"text": "Random Corp", "label": "Organization"},
            ],
        ),
        (
            [
                {"text": "WILLEM DEFOE", "label": "Person"},
                {"text": "defoe", "label": "Person"},
            ],
            [
                {"text": "WILLEM DEFOE", "label": "Person"},
            ],
        ),
        (
            [
                {"text": "John Ronald Reuel Tolkien", "label": "Person"},
                {"text": "Tolkien", "label": "Person"},
                {"text": "John Ronald", "label": "Person"},
            ],
            [
                {"text": "John Ronald Reuel Tolkien", "label": "Person"},
                {"text": "John Ronald", "label": "Person"},
            ],
        ),
        (
            [
                {"text": "John Smith", "label": "Person"},
                {"text": "Anna Smith", "label": "Person"},
                {"text": "Smith", "label": "Person"},
            ],
            [
                {"text": "John Smith", "label": "Person"},
                {"text": "Anna Smith", "label": "Person"},
            ],
        ),
        (
            [
                {"text": "Berlin", "label": "Location"},
                {"text": "Doe", "label": "Organization"},
                {"text": "John Doe", "label": "Person"},
                {"text": "Doe", "label": "Person"},
            ],
            [
                {"text": "Berlin", "label": "Location"},
                {"text": "Doe", "label": "Organization"},
                {"text": "John Doe", "label": "Person"},
            ],
        ),
    ],
)
def test_deduplicate_persons(entities, expected):
    assert pp.deduplicate_persons(entities) == expected










def test_drop_russian_noise():
    entities = [
        {"text": "мужчина", "label": "Person", "idx": 1},
        {"text": "женщина", "label": "Person", "idx": 2},
        {"text": "ТАСС", "label": "Organization", "idx": 3},
        {"text": "правительство", "label": "Organization", "idx": 4},
        {"text": "Владимир Путин", "label": "Person", "idx": 5},
        {"text": "ВСУ", "label": "Organization", "idx": 6},
    ]

    result = pp.drop_russian_noise(entities)
    names = {e["text"] for e in result}

    assert "мужчина" not in names
    assert "женщина" not in names
    assert "ТАСС" not in names
    assert "правительство" not in names
    assert "Владимир Путин" in names
    assert "ВСУ" in names


