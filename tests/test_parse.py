from covercheck.parse_ncd import _clean_title, normalize


def by_id(sections):
    return {s.ncd_id: s for s in sections}


def test_finds_body_sections_not_table_of_contents(sections):
    ids = [s.ncd_id for s in sections]
    # every section appears exactly once even though the TOC lists them too
    assert len(ids) == len(set(ids))
    assert {"200", "210", "210.14", "240", "240.4", "240.4.1", "240.6", "160.27"} == set(ids)


def test_wrapped_heading_is_joined(sections):
    s = by_id(sections)["240.4"]
    assert "Obstructive Sleep Apnea (OSA)" in s.title
    assert s.short_title.startswith("Continuous Positive Airway Pressure")
    assert "Effective" not in s.short_title
    assert s.effective == ["Effective March 13, 2008"]


def test_wrapped_rev_line_is_not_body_text(sections):
    s = by_id(sections)["210.14"]
    assert s.rev.startswith("(Rev. 11500") and "Implementation: 10-03-22)" in s.rev
    assert not s.text.startswith("Implementation")
    assert s.text.startswith("A. General")


def test_category_and_retired_flags(sections):
    s = by_id(sections)
    assert s["200"].is_category and s["210"].is_category and s["240"].is_category
    assert not s["240.4"].is_category
    assert s["240.6"].retired and not s["240.4"].retired


def test_last_reviewed_and_pages(sections):
    s = by_id(sections)
    assert s["240.4"].last_reviewed == "March 2008"
    assert s["240.4"].page == 4
    assert s["160.27"].page == 6


def test_section_body_stops_at_next_heading(sections):
    s = by_id(sections)["240.4"]
    assert "Sleep tests measure breathing" not in s.text
    assert s.text.rstrip().endswith("(This NCD last reviewed March 2008.)")


def test_normalize_dashes_and_spaces():
    assert normalize("240.2.2 –  Home   Oxygen") == "240.2.2 - Home Oxygen"
    assert _clean_title("Thing (Effective March 1, 2020) (RETIRED)") == "Thing"
