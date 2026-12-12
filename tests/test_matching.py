import numpy as np

from skillbridge.llm import LLM, Usage, set_llm
from skillbridge.matching import ResumeAnalysis, assess_job, score_from_matches
from skillbridge.pii import RedactionResult
from skillbridge.resume_io import evidence_lines
from skillbridge.schemas import (
    JobProfile,
    MatchAssessment,
    Requirement,
    RequirementAssessment,
    RequirementMatch,
    ResumeProfile,
)


def _m(kind, status):
    return RequirementMatch(requirement=Requirement(text="x", kind=kind, category="technical"), status=status)


def test_score_weights_required_double():
    # required met (2*1) + preferred missing (1*0) over total weight 3
    assert score_from_matches([_m("required", "met"), _m("preferred", "missing")]) == round(2 / 3, 4)
    assert score_from_matches([_m("required", "partial")]) == 0.5
    assert score_from_matches([]) == 0.0


def test_evidence_lines_split_bullets_sentences_and_dedupe():
    text = "- Built Tableau dashboards for sales teams.\n- Built Tableau dashboards for sales teams.\n" \
           "Wrote SQL queries daily. Presented results to leadership every month.\nshort"
    lines = evidence_lines(text)
    assert lines == ["Built Tableau dashboards for sales teams.", "Wrote SQL queries daily.",
                     "Presented results to leadership every month."]


class LyingJudge(LLM):
    """Claims every requirement is met, citing a line that was NOT among the candidates."""

    def __init__(self):
        self.usage = Usage()

    def embed(self, texts):
        rng = np.random.default_rng(len(texts))
        m = rng.normal(size=(len(texts), 8)).astype(np.float32)
        return m / np.linalg.norm(m, axis=1, keepdims=True)

    def parse(self, system, user, schema, *, model=None, task=""):
        assert schema is MatchAssessment
        return MatchAssessment(assessments=[RequirementAssessment(requirement_id=0, status="met", evidence_id=999,
                                                                  explanation="trust me")])


def test_met_without_valid_citation_is_downgraded():
    from skillbridge.fake import FakeLLM

    set_llm(LyingJudge())
    try:
        lines = ["Wrote SQL queries for finance reports", "Organized team lunches every Friday"]
        analysis = ResumeAnalysis(RedactionResult(text=""), lines, LyingJudge().embed(lines), ResumeProfile(headline=""))
        job = JobProfile(title="Analyst", requirements=[Requirement(text="Kubernetes", kind="required", category="technical")])
        report = assess_job("j1", job, analysis)
        assert report.matches[0].status == "partial"  # never "met" without real evidence
        assert report.score == 0.5
    finally:
        set_llm(FakeLLM())
