import pandas as pd
import pytest

from ssic_agent.data import SsicIndex, load_ssic


def test_load_keeps_leading_zeros(ssic_table, tmp_path):
    path = tmp_path / "ssic.xlsx"
    ssic_table.to_excel(path, index=False)

    assert load_ssic(path)["SSIC_5D"].iloc[0] == "01111"


@pytest.mark.parametrize("bad_code", ["1111", "011111", "0111A", None])
def test_load_rejects_codes_that_are_not_5_digits(ssic_table, tmp_path, bad_code):
    ssic_table.loc[0, "SSIC_5D"] = bad_code
    path = tmp_path / "ssic.xlsx"
    ssic_table.to_excel(path, index=False)

    with pytest.raises(ValueError, match="5 digits"):
        load_ssic(path)


def test_load_says_what_to_do_when_the_file_is_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="run from the repo root"):
        load_ssic(tmp_path / "missing.xlsx")


def test_valid_codes_are_the_codes_in_the_table(index):
    assert index.valid_codes == {"01111", "46900", "47719", "62011", "70201", "82304"}


def test_section_for_a_known_code(index):
    assert index.section("82304") == "O"


def test_section_for_an_unknown_code(index):
    assert index.section("99999") == "No Matching Section"


def test_title_for_a_known_code(index):
    assert index.title("62011") == "Software development"


def test_title_for_an_unknown_code(index):
    assert index.title("99999") == "No Matching Title"


def test_duplicate_codes_are_refused(ssic_table):
    doubled = pd.concat([ssic_table, ssic_table.head(1)])
    with pytest.raises(AssertionError, match="Duplicate SSIC codes"):
        SsicIndex(doubled)