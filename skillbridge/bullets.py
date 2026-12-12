"""Tailored resume bullets with a groundedness guardrail (LLM-as-judge + code checks)."""
from __future__ import annotations

from .config import settings
from .llm import get_llm
from .matching import ResumeAnalysis
from .schemas import BulletDrafts, CheckedBullet, GroundednessVerdict, JobProfile, MatchReport

DRAFT_SYSTEM = (
    "You help a candidate tailor resume bullets to a job posting. Rewrite the candidate's EXISTING experience "
    "using the posting's vocabulary where it is truthful. Write at most 4 bullets, each under 30 words, each "
    "targeting one listed requirement. Every bullet must cite the resume line IDs it is based on. Never add "
    "tools, numbers, titles, employers or achievements that are not in the cited lines."
)

JUDGE_SYSTEM = (
    "You verify a suggested resume bullet against the evidence lines it cites. supported=true only if every "
    "factual claim (skills, tools, numbers, scope, outcomes) appears in or is directly implied by the evidence. "
    "Rewording is fine; new facts are not. List any unsupported claims."
)


def draft_and_check(job: JobProfile, report: MatchReport, resume: ResumeAnalysis) -> list[CheckedBullet]:
    targets = [m for m in report.matches if m.status in ("met", "partial")]
    if not targets:
        return []
    lines = "\n".join(f"[L{i}] {line}" for i, line in enumerate(resume.lines))
    reqs = "\n".join(f"- {m.requirement.text} ({m.status})" for m in targets)
    user = f"Job: {job.title} at {job.company}\n\nRequirements to target:\n{reqs}\n\nResume lines:\n{lines}"
    drafts = get_llm().parse(DRAFT_SYSTEM, user, BulletDrafts, model=settings.chat_model, task="draft_bullets")
    return [check_bullet(b.text, b.target_requirement, b.evidence_ids, resume) for b in drafts.bullets[:4]]


def check_bullet(text: str, target: str, evidence_ids: list[int], resume: ResumeAnalysis) -> CheckedBullet:
    valid = [i for i in evidence_ids if 0 <= i < len(resume.lines)]
    evidence = [resume.lines[i] for i in valid]
    if not evidence:  # code-level check: a bullet with no real citation is rejected outright
        return CheckedBullet(text=text, target_requirement=target, evidence=[], supported=False,
                             reason="Cites no valid resume line.")
    ev = "\n".join(f"- {e}" for e in evidence)
    verdict = get_llm().parse(JUDGE_SYSTEM, f"Bullet: {text}\n\nEvidence lines:\n{ev}", GroundednessVerdict,
                              task="groundedness_judge")
    reason = verdict.reason
    if verdict.unsupported_claims:
        reason += " Unsupported: " + "; ".join(verdict.unsupported_claims)
    return CheckedBullet(text=text, target_requirement=target, evidence=evidence, supported=verdict.supported,
                         reason=reason)
