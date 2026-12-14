import pytest

from covercheck.retrieve import tokenize


def test_tokenize_keeps_ncd_numbers_and_acronyms():
    toks = tokenize("Is CPAP covered under NCD 240.4 if AHI is 15?")
    assert "240.4" in toks and "cpap" in toks and "ahi" in toks and "15" in toks
    assert "is" not in toks and "covered" not in toks


@pytest.mark.parametrize("mode", ["hybrid", "dense", "keyword"])
def test_finds_cpap_policy(retriever, mode):
    res = retriever.search("CPAP for obstructive sleep apnea with AHI of 20", mode=mode)
    assert res.hits[0].chunk.ncd_id in {"240.4", "240.4.1"}
    assert "240.4" in res.ncd_ids[:2]


def test_keyword_search_catches_acronym(retriever):
    res = retriever.search("LDCT screening eligibility pack-years", mode="keyword")
    assert res.hits[0].chunk.ncd_id == "210.14"


def test_explicit_ncd_number_wins(retriever):
    res = retriever.search("what does 160.27 say")
    assert res.hits[0].chunk.ncd_id == "160.27"


def test_retired_excluded_by_default(retriever):
    res = retriever.search("catheter pulmonary embolectomy clot lung arteries")
    assert "240.6" not in res.ncd_ids
    res2 = retriever.search("catheter pulmonary embolectomy clot lung arteries", include_retired=True)
    assert "240.6" in res2.ncd_ids


def test_hit_metadata(retriever):
    res = retriever.search("TENS chronic low back pain")
    h = res.hits[0]
    assert h.chunk.ncd_id == "160.27"
    assert 0 < res.best_similarity <= 1.0001
    assert h.dense_rank is not None or h.keyword_rank is not None


def test_bad_mode(retriever):
    with pytest.raises(ValueError):
        retriever.search("x", mode="magic")


def test_embedder_mismatch_is_caught(index):
    from covercheck.embed import HashEmbedder
    from covercheck.retrieve import Retriever

    with pytest.raises(ValueError):
        Retriever(index, embedder=HashEmbedder(dim=128))
