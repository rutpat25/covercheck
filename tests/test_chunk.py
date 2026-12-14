from covercheck.chunk import chunk_all, chunk_section


def test_categories_are_skipped(sections):
    ids = {c.ncd_id for c in chunk_all(sections)}
    assert "200" not in ids and "210" not in ids and "240" not in ids
    assert {"240.4", "210.14", "160.27"} <= ids


def test_chunks_follow_subheadings(sections):
    s = next(x for x in sections if x.ncd_id == "240.4")
    chunks = chunk_section(s)
    subs = [c.subsection for c in chunks]
    assert "B. Nationally Covered Indications" in subs
    covered = next(c for c in chunks if c.subsection.startswith("B."))
    assert "AHI of 15" in covered.text
    # a chunk about covered indications never contains the non-covered text
    assert "not covered" not in covered.text


def test_embed_text_has_context_header(sections):
    s = next(x for x in sections if x.ncd_id == "240.4")
    c = chunk_section(s)[0]
    assert c.embed_text.startswith("NCD 240.4 Continuous Positive Airway Pressure")
    assert c.chunk_id == "240.4#0"


def test_long_text_is_windowed_with_overlap(sections):
    s = next(x for x in sections if x.ncd_id == "240.4")
    chunks = chunk_section(s, max_chars=120, overlap=60)
    assert len(chunks) > 4
    assert all(len(c.text) < 400 for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_tiny_crumbs_dropped(sections):
    for c in chunk_all(sections):
        assert c.text.strip() != "N/A"
        assert not c.subsection.startswith("D. Other")  # 'D. Other / N/A / last reviewed' is noise
