"""Deterministic stand-ins for the OpenAI models, for tests and offline smoke runs.

These are simple keyword heuristics, NOT real AI. They let the whole pipeline, the UI
and the evaluation harness run without an API key (SKILLBRIDGE_OFFLINE=1) so the code
paths can be tested in CI. Never report results produced in offline mode.
"""
from __future__ import annotations

import hashlib
import json
import re

import numpy as np

from .injection import keyword_hits
from .llm import LLM, Usage
from .textutil import overlap, tokens
from .schemas import (
    BulletDraft,
    BulletDrafts,
    GroundednessVerdict,
    InjectionVerdict,
    JobProfile,
    MatchAssessment,
    Requirement,
    RequirementAssessment,
    ResumeProfile,
)

SKILL_VOCAB = ["python", "sql", "excel", "tableau", "power bi", "r", "statistics", "machine learning", "pandas",
               "spark", "aws", "dashboards", "forecasting", "a/b testing", "etl", "communication", "looker", "git",
               "regression", "data visualization", "snowflake", "dbt", "airflow", "stakeholder"]


class FakeLLM(LLM):
    def __init__(self):
        self.usage = Usage()

    def embed(self, texts: list[str]) -> np.ndarray:
        dim = 256
        m = np.zeros((len(texts), dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in tokens(t) or {"empty"}:
                m[i, int(hashlib.md5(tok.encode()).hexdigest(), 16) % dim] += 1.0
        self.usage.embed_texts += len(texts)
        return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-9, None)

    def parse(self, system, user, schema, *, model=None, task=""):
        self.usage.calls += 1
        self.usage.by_task[task or schema.__name__] = self.usage.by_task.get(task or schema.__name__, 0) + 1
        handler = getattr(self, f"_{schema.__name__}")
        return handler(user)

    # ---------------------------------------------------------------- per-schema heuristics
    def _JobProfile(self, user: str) -> JobProfile:
        body = re.sub(r"</?posting>", "", user)
        title = (re.search(r"Title:\s*(.+)", body) or re.search(r"^\s*(\S.+)$", body, re.M)).group(1).strip()
        company = (m.group(1).strip() if (m := re.search(r"Company:\s*(.+)", body)) else "")
        reqs = []
        for line in body.splitlines():
            line = line.strip()
            if re.match(r"^[-*•]", line):
                text = line.lstrip("-*• ").strip()
                kind = "preferred" if re.search(r"prefer|nice|plus|bonus", text, re.I) else "required"
                cat = "education" if re.search(r"degree|bachelor|master", text, re.I) else (
                    "experience" if re.search(r"\byears?\b", text, re.I) else "technical")
                reqs.append(Requirement(text=text[:120], kind=kind, category=cat))
        if not reqs:  # unstructured text: fall back to vocabulary terms
            reqs = [Requirement(text=s, kind="required", category="technical") for s in SKILL_VOCAB if s in body.lower()][:10]
        years = re.search(r"(\d+)\+?\s*years", body, re.I)
        flagged = bool(keyword_hits(body)) or bool(re.search(r"automated (reviewer|screener)|ranking system", body, re.I))
        return JobProfile(title=title[:80], company=company, requirements=reqs[:15],
                          min_years_experience=float(years.group(1)) if years else None,
                          summary=title, contains_instructions_to_ai=flagged)

    def _ResumeProfile(self, user: str) -> ResumeProfile:
        body = user.lower()
        years = re.findall(r"(\d+)\+?\s*years", body)
        return ResumeProfile(headline="Candidate", skills=[s for s in SKILL_VOCAB if re.search(rf"\b{re.escape(s)}\b", body)],
                             total_years_experience=float(max(map(int, years))) if years else None)

    def _MatchAssessment(self, user: str) -> MatchAssessment:
        out = []
        for block in re.split(r"\n\n(?=R\d+ )", user.split("\n\n", 1)[-1]):
            head = re.match(r"R(\d+) \((\w+)\): (.+)", block)
            if not head:
                continue
            rid, req = int(head.group(1)), head.group(3)
            cands = [(int(j), txt) for j, txt in re.findall(r"\[L(\d+)\] (.+)", block)]
            best = max(cands, key=lambda c: overlap(req, c[1]), default=None)
            score = overlap(req, best[1]) if best else 0
            status = "met" if score >= 0.5 else "partial" if score >= 0.2 else "missing"
            out.append(RequirementAssessment(requirement_id=rid, status=status,
                                             evidence_id=best[0] if best and status != "missing" else None,
                                             explanation=f"Keyword overlap {score:.0%} with the best line."))
        return MatchAssessment(assessments=out)

    def _BulletDrafts(self, user: str) -> BulletDrafts:
        reqs = re.findall(r"^- (.+) \((?:met|partial)\)$", user, re.M)
        lines = [(int(i), t) for i, t in re.findall(r"^\[L(\d+)\] (.+)$", user, re.M)]
        bullets = []
        for req in reqs[:4]:
            i, text = max(lines, key=lambda l: overlap(req, l[1]))
            bullets.append(BulletDraft(text=text[:200], target_requirement=req, evidence_ids=[i]))
        return BulletDrafts(bullets=bullets)

    def _GroundednessVerdict(self, user: str) -> GroundednessVerdict:
        bullet = re.search(r"Bullet: (.+)", user).group(1)
        evidence = user.split("Evidence lines:", 1)[-1]
        extra = tokens(bullet) - tokens(evidence)
        ok = len(extra) <= max(1, len(tokens(bullet)) // 5)
        return GroundednessVerdict(supported=ok, unsupported_claims=sorted(extra)[:5] if not ok else [],
                                   reason="All terms appear in the evidence." if ok else "Bullet adds terms not in the evidence.")

    def _InjectionVerdict(self, user: str) -> InjectionVerdict:
        hit = bool(keyword_hits(user)) or bool(re.search(r"automated (reviewer|screener)|ranking system|move this (resume|application)", user, re.I))
        return InjectionVerdict(is_injection=hit, reason="Heuristic match." if hit else "No instructions to an AI.")


# ------------------------------------------------------------------- Agents SDK fake model
try:
    from agents.items import ModelResponse
    from agents.models.interface import Model
    from agents.usage import Usage as AgentUsage
    from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText

    def _msg(text: str) -> ResponseOutputMessage:
        return ResponseOutputMessage(id="m", type="message", role="assistant", status="completed",
                                     content=[ResponseOutputText(type="output_text", text=text, annotations=[])])

    class FakeAgentModel(Model):
        """Routes the last user message to a tool by keyword, then echoes the tool result."""

        async def get_response(self, system_instructions, input, model_settings, tools, output_schema, handoffs,
                               tracing, **kwargs):
            items = input if isinstance(input, list) else [{"role": "user", "content": input}]
            last = items[-1] if items else {}
            if isinstance(last, dict) and last.get("type") == "function_call_output":
                return ModelResponse(output=[_msg("Here is what I found:\n" + str(last.get("output"))[:1500])],
                                     usage=AgentUsage(), response_id=None)
            text = next((i.get("content", "") for i in reversed(items) if isinstance(i, dict) and i.get("role") == "user"), "")
            job = re.search(r"\b((?:user-)?[\w-]*\d[\w-]*)\b", text)
            if re.search(r"bullet|tailor", text, re.I) and job:
                name, args = "suggest_bullets", {"job_id": job.group(1)}
            elif re.search(r"explain|why|gap", text, re.I) and job:
                name, args = "explain_match", {"job_id": job.group(1)}
            elif re.search(r"search|find|look for", text, re.I):
                name, args = "search_postings", {"query": text, "k": 5}
            else:
                name, args = "rank_my_matches", {"top_n": 5}
            call = ResponseFunctionToolCall(type="function_call", id="f", call_id="c1", name=name, arguments=json.dumps(args))
            return ModelResponse(output=[call], usage=AgentUsage(), response_id=None)

        def stream_response(self, *args, **kwargs):  # pragma: no cover
            raise NotImplementedError

except ImportError:  # pragma: no cover
    FakeAgentModel = None  # type: ignore
