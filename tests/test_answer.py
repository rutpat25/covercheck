import json

from covercheck.answer import ask
from covercheck.llm import FakeLLM


def test_happy_path_cites_retrieved_source(retriever):
    llm = FakeLLM()
    a = ask("Does Medicare cover CPAP for sleep apnea with an AHI of 20?", retriever, llm, min_similarity=0.0)
    assert a.verdict == "covered_with_conditions"
    assert a.citations and a.citations[0] in {"240.4", "240.4.1"}
    assert a.coverage_criteria and a.documentation_checklist
    assert a.dropped_claims == 0
    assert len(llm.calls) == 1
    system, user = llm.calls[0]
    assert "Use ONLY the SOURCES" in system
    assert "[NCD 240.4" in user


def test_phi_is_blocked_before_any_llm_call(retriever):
    llm = FakeLLM()
    a = ask("John's SSN is 123-45-6789, is CPAP covered?", retriever, llm)
    assert a.verdict == "blocked" and a.abstained_reason == "blocked_phi"
    assert llm.calls == []


def test_low_similarity_abstains_without_llm(retriever):
    llm = FakeLLM()
    a = ask("What is the capital of France?", retriever, llm, min_similarity=0.99)
    assert a.verdict == "no_national_policy" and a.abstained_reason == "low_similarity"
    assert llm.calls == []


def test_hallucinated_citation_is_removed(retriever):
    bad = json.dumps({
        "verdict": "covered",
        "one_line_answer": "Yes.",
        "coverage_criteria": [{"text": "Made-up rule", "source": "NCD 999.9"}],
        "documentation_checklist": [],
        "limits_and_exclusions": [],
        "citations": ["NCD 999.9"],
        "follow_up_question": None,
    })
    a = ask("Is CPAP covered for sleep apnea?", retriever, FakeLLM(raw=bad), min_similarity=0.0)
    assert a.coverage_criteria == []
    assert a.dropped_claims == 2
    # a verdict with no valid citation is downgraded
    assert a.verdict == "unclear"
    assert any("999.9" in w for w in a.warnings)


def test_json_in_code_fence_is_accepted(retriever):
    good = {"verdict": "not_covered", "one_line_answer": "No.",
            "coverage_criteria": [], "documentation_checklist": [],
            "limits_and_exclusions": [{"text": "Not covered outside a study.", "source": "NCD 160.27"}],
            "citations": ["NCD 160.27"], "follow_up_question": "null"}
    raw = "```json\n" + json.dumps(good) + "\n```"
    a = ask("TENS for chronic low back pain", retriever, FakeLLM(raw=raw), min_similarity=0.0)
    assert a.verdict == "not_covered"
    assert a.citations == ["160.27"]
    assert a.follow_up_question is None


def test_garbage_output_fails_gracefully(retriever):
    llm = FakeLLM(raw="sorry I cannot do that")
    a = ask("TENS for chronic low back pain", retriever, llm, min_similarity=0.0)
    assert a.verdict == "unclear"
    assert len(llm.calls) == 2  # one retry
    assert any("valid JSON" in w for w in a.warnings)


def test_unknown_verdict_becomes_unclear(retriever):
    raw = json.dumps({"verdict": "probably", "one_line_answer": "maybe",
                      "citations": ["NCD 240.4"], "coverage_criteria": []})
    a = ask("CPAP coverage", retriever, FakeLLM(raw=raw), min_similarity=0.0)
    assert a.verdict == "unclear"


def test_to_dict_is_json_serializable(retriever):
    a = ask("CPAP for sleep apnea", retriever, FakeLLM(), min_similarity=0.0)
    json.dumps(a.to_dict())
