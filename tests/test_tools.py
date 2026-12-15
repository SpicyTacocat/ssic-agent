import pytest

from ssic_agent.tools import make_search_tool


def codes(rows):
    return [row["SSIC_5D"] for row in rows]


@pytest.mark.parametrize(
    ("keyword", "code"),
    [
        ("consultancy", "70201"),  # only in the title
        ("exhibitions", "82304"),  # only in the definition
        ("boutique", "47719"),  # only in the example
    ],
)
def test_search_looks_in_title_definition_and_example(index, keyword, code):
    search = make_search_tool(index, limit=10)

    assert codes(search(keyword)) == [code]


def test_search_ignores_case(index):
    search = make_search_tool(index, limit=10)

    assert codes(search("SOFTWARE")) == ["62011"]


def test_search_treats_the_keyword_as_plain_text(index):
    search = make_search_tool(index, limit=10)

    assert codes(search("(games)")) == ["62011"]


def test_search_returns_whole_rows(index):
    search = make_search_tool(index, limit=10)

    assert search("boutique") == [
        {
            "SSIC_5D": "47719",
            "Section": "G",
            "Title": "Retail sale of clothing",
            "Definition": "Sale of goods to the public.",
            "Example": "Boutique",
        }
    ]


def test_search_stops_at_the_limit(index):
    search = make_search_tool(index, limit=1)

    assert codes(search("sale")) == ["46900"]


def test_search_with_no_match_suggests_a_broader_word(index):
    search = make_search_tool(index, limit=10)

    rows = search("submarine")

    assert codes(rows) == ["No matching SSIC"]
    assert "try a broader word" in rows[0]["Title"]


def test_log_records_each_search(index):
    log = []
    search = make_search_tool(index, limit=10, log=log)

    search("sale")
    search("submarine")

    assert log == [
        {"keyword": "sale", "codes": ["46900", "47719"]},
        {"keyword": "submarine", "codes": []},
    ]


def test_model_sees_the_tool_name_and_instructions(index):
    search = make_search_tool(index, limit=10)

    assert search.__name__ == "search_ssic_code"
    assert "based on a keyword search" in search.__doc__
