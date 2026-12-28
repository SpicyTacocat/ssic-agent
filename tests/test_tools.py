import pandas as pd
import pytest

from ssic_agent.data import SsicIndex
from ssic_agent.tools import make_search_tool

# Made up: "sale" is found in each row, in reverse order of how well it matches.
ORDER_INDEX = SsicIndex(
    pd.DataFrame(
        [
            ("00001", "X", "Repair of shoes", "Mending of footwear.", "Sale of laces"),
            ("00002", "X", "Florists", "Sale of cut flowers.", "<Blank>"),
            ("00003", "X", "Retail sale of books", "Selling to the public.", "<Blank>"),
        ],
        columns=["SSIC_5D", "Section", "Title", "Definition", "Example"],
    )
)


# Made up: for the all_words setting.
WORDS_INDEX = SsicIndex(
    pd.DataFrame(
        [
            ("00011", "G", "Wholesale of construction materials", "Sale of bricks.", "<Blank>"),
            ("00012", "F", "Alarm systems", "Fitting of devices.", "Installation in homes"),
        ],
        columns=["SSIC_5D", "Section", "Title", "Definition", "Example"],
    )
)

# Made up: "security devices" is split across fields in 00021, all in the
# definition in 00022 and all in the title in 00023.
GROUP_INDEX = SsicIndex(
    pd.DataFrame(
        [
            ("00021", "X", "Repair of devices", "Security checks.", "<Blank>"),
            ("00022", "X", "Locksmiths", "Security devices for doors.", "<Blank>"),
            ("00023", "X", "Security devices", "Sale of locks.", "<Blank>"),
        ],
        columns=["SSIC_5D", "Section", "Title", "Definition", "Example"],
    )
)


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


@pytest.mark.parametrize(("title_first", "code"), [(False, "00001"), (True, "00003")])
def test_search_stops_at_the_limit(title_first, code):
    search = make_search_tool(ORDER_INDEX, limit=1, title_first=title_first)

    assert codes(search("sale")) == [code]


@pytest.mark.parametrize(
    ("title_first", "order"),
    [(False, ["00001", "00002", "00003"]), (True, ["00003", "00002", "00001"])],
)
def test_title_first_puts_title_then_definition_then_example_matches(title_first, order):
    search = make_search_tool(ORDER_INDEX, limit=10, title_first=title_first)

    assert codes(search("sale")) == order


@pytest.mark.parametrize("title_first", [False, True])
def test_title_matches_keep_table_order(index, title_first):
    # "Wholesale trade" contains "sale", so both are title matches.
    search = make_search_tool(index, limit=10, title_first=title_first)

    assert codes(search("sale")) == ["46900", "47719"]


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


@pytest.mark.parametrize(("all_words", "code"), [(False, "No matching SSIC"), (True, "00011")])
def test_all_words_finds_a_phrase_with_a_stopword_between(all_words, code):
    search = make_search_tool(WORDS_INDEX, limit=10, all_words=all_words)

    assert codes(search("wholesale construction materials")) == [code]


@pytest.mark.parametrize("title_first", [False, True])
@pytest.mark.parametrize(
    ("table", "keyword"),
    [
        (ORDER_INDEX, "sale"),
        (ORDER_INDEX, " Sale "),  # spaces kept, as now
        (GROUP_INDEX, "submarine"),
    ],
)
def test_all_words_leaves_single_words_alone(table, keyword, title_first):
    off = make_search_tool(table, limit=10, title_first=title_first)
    on = make_search_tool(table, limit=10, title_first=title_first, all_words=True)

    assert on(keyword) == off(keyword)


@pytest.mark.parametrize("keyword", ["of", "OF the", "& in"])
def test_all_words_never_searches_stopwords(keyword):
    log = []
    off = make_search_tool(WORDS_INDEX, limit=10)
    on = make_search_tool(WORDS_INDEX, limit=10, log=log, all_words=True)

    assert codes(off("of")) == ["00011", "00012"]  # found when the setting is off
    assert codes(on(keyword)) == ["No matching SSIC"]
    assert log == [{"keyword": keyword, "codes": []}]


def test_all_words_matches_words_split_across_fields():
    # "alarm" is only in the title, "installation" only in the example.
    search = make_search_tool(WORDS_INDEX, limit=10, all_words=True)

    assert codes(search("alarm installation")) == ["00012"]


def test_all_words_drops_stopwords():
    # "the" is in no row, so it must be dropped for 00011 to match.
    search = make_search_tool(WORDS_INDEX, limit=10, all_words=True)

    assert codes(search("wholesale of the BRICKS")) == ["00011"]


@pytest.mark.parametrize(
    ("title_first", "order"),
    [(False, ["00021", "00022", "00023"]), (True, ["00023", "00022", "00021"])],
)
def test_all_words_with_title_first_puts_split_matches_last(title_first, order):
    search = make_search_tool(GROUP_INDEX, limit=10, title_first=title_first, all_words=True)

    assert codes(search("security devices")) == order


def test_model_sees_the_tool_name_and_instructions(index):
    search = make_search_tool(index, limit=10)

    assert search.__name__ == "search_ssic_code"
    assert "based on a keyword search" in search.__doc__
