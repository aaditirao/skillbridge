"""Requirement-level matching: retrieve resume evidence, then judge each requirement.

Design: retrieval narrows each requirement to the few resume lines that could support
it (RAG), the model judges met / partial / missing using only those lines (structured
output), and code then *verifies* the cited evidence. A requirement can never be
"met" without a real resume line behind it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import settings
from .llm import get_llm
from .pii import RedactionResult
from .schemas import JobProfile, MatchAssessment, MatchReport, RequirementMatch, ResumeProfile

WEIGHTS = {"required": 2.0, "preferred": 1.0}
CREDIT = {"met": 1.0, "partial": 0.5, "missing": 0.0}

JUDGE_SYSTEM = (
    "You assess how well a candidate meets each job requirement. For every requirement you get up to three "
    "candidate resume lines with IDs. Use ONLY those lines as evidence.\n"
    "- met: a line clearly demonstrates the requirement.\n"
    "- partial: a line shows related or weaker experience (adjacent tool, fewer years, coursework only).\n"
    "- missing: no line supports it.\n"
    "Return one assessment per requirement. evidence_id must be one of the IDs listed for that requirement, "
    "or null when status is missing. Never assume skills that are not written in the lines."
)


@dataclass
class ResumeAnalysis:
    redaction: RedactionResult
    lines: list[str]
    line_vectors: np.ndarray
    profile: ResumeProfile

    @property
    def query_text(self) -> str:
        p = self.profile
        return f"{p.headline}. Roles: {', '.join(p.job_titles)}. Skills: {', '.join(p.skills)}"


def score_from_matches(matches: list[RequirementMatch]) -> float:
    total = sum(WEIGHTS[m.requirement.kind] for m in matches)
    if not total:
        return 0.0
    return round(sum(WEIGHTS[m.requirement.kind] * CREDIT[m.status] for m in matches) / total, 4)


def _experience_note(job: JobProfile, resume: ResumeProfile) -> str:
    need, have = job.min_years_experience, resume.total_years_experience
    if need is None:
        return ""
    if have is None:
        return f"Posting asks for {need:g}+ years; the resume's total experience could not be determined."
    return f"Posting asks for {need:g}+ years; resume shows about {have:g}." + (" Below the stated minimum." if have < need else "")


def assess_job(job_id: str, job: JobProfile, resume: ResumeAnalysis) -> MatchReport:
    reqs = job.requirements[: settings.max_requirements]
    if not reqs or not resume.lines:
        return MatchReport(job_id=job_id, title=job.title, company=job.company, score=0.0, matches=[],
                           experience_note=_experience_note(job, resume.profile))

    req_vectors = get_llm().embed([r.text for r in reqs])
    sims = req_vectors @ resume.line_vectors.T                       # (requirements, lines)
    k = min(settings.evidence_per_requirement, sims.shape[1])
    top = np.argsort(-sims, axis=1)[:, :k]

    blocks = []
    for i, r in enumerate(reqs):
        cands = "\n".join(f"    [L{j}] {resume.lines[j]}" for j in top[i])
        blocks.append(f"R{i} ({r.kind}): {r.text}\n  Candidate lines:\n{cands}")
    user = f"Job: {job.title}\n\n" + "\n\n".join(blocks)
    verdict = get_llm().parse(JUDGE_SYSTEM, user, MatchAssessment, task="judge_requirements")

    by_id = {a.requirement_id: a for a in verdict.assessments}
    matches: list[RequirementMatch] = []
    for i, r in enumerate(reqs):
        a = by_id.get(i)
        allowed = set(int(j) for j in top[i])
        if a is None:  # model skipped it: fall back to a conservative similarity rule
            best = int(top[i][0])
            status = "partial" if sims[i, best] >= 0.55 else "missing"
            matches.append(RequirementMatch(requirement=r, status=status,
                                            evidence=resume.lines[best] if status != "missing" else "",
                                            similarity=float(sims[i, best]), explanation="Assessed by similarity only."))
            continue
        status, evidence_id = a.status, a.evidence_id
        if status != "missing" and evidence_id not in allowed:
            # Grounding rule: no valid citation means it cannot count as met.
            status = "partial" if status == "met" else "missing"
            evidence_id = int(top[i][0]) if status == "partial" else None
        evidence = resume.lines[evidence_id] if (status != "missing" and evidence_id is not None) else ""
        sim = float(sims[i, evidence_id]) if evidence_id is not None else float(sims[i, top[i][0]])
        matches.append(RequirementMatch(requirement=r, status=status, evidence=evidence, similarity=round(sim, 3),
                                        explanation=a.explanation))

    return MatchReport(job_id=job_id, title=job.title, company=job.company, score=score_from_matches(matches),
                       matches=matches, experience_note=_experience_note(job, resume.profile))
