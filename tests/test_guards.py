import pytest

from covercheck.guards import check_question


@pytest.mark.parametrize(
    "text,label",
    [
        ("SSN 123-45-6789 needs CPAP", "Social Security number"),
        ("MBI 1EG4-TE5-MK73 wants a scan", "Medicare ID (MBI)"),
        ("call her at (617) 555-0134", "phone number"),
        ("email jane.doe@example.com", "email address"),
        ("DOB 03/14/1956, AHI 20", "full date (e.g. date of birth)"),
        ("MRN: 00482913 for CPAP", "medical record number"),
        ("Mrs. Johnson has sleep apnea", "patient name"),
        ("lives at 12 Elm Street", "street address"),
    ],
)
def test_identifiers_are_caught(text, label):
    r = check_question(text)
    assert not r.ok and label in r.problems
    assert "remove patient identifiers" in r.message


@pytest.mark.parametrize(
    "text",
    [
        "Is CPAP covered for a 67-year-old with an AHI of 22 and daytime sleepiness?",
        "Does NCD 240.4.1 cover home sleep tests?",
        "Lung cancer screening LDCT, 30 pack-years, quit 5 years ago",
        "TAVR for severe aortic stenosis",
    ],
)
def test_normal_questions_pass(text):
    assert check_question(text).ok


def test_empty_and_too_long():
    assert not check_question("   ").ok
    assert not check_question("a" * 5000).ok
