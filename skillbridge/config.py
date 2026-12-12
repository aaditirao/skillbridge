"""Central configuration, read from environment variables (or a local .env file).

Nothing secret is ever hardcoded: the OpenAI key comes from OPENAI_API_KEY.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # python-dotenv is optional at runtime
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    # Models default to the DADS 5250 course defaults (dads5250==0.3.0).
    chat_model: str = field(default_factory=lambda: os.getenv("SKILLBRIDGE_CHAT_MODEL", "gpt-5.4"))
    mini_model: str = field(default_factory=lambda: os.getenv("SKILLBRIDGE_MINI_MODEL", "gpt-5.4-mini"))
    embed_model: str = field(default_factory=lambda: os.getenv("SKILLBRIDGE_EMBED_MODEL", "text-embedding-3-small"))

    # Offline mode swaps the OpenAI client for a deterministic fake (tests / smoke runs only).
    offline: bool = field(default_factory=lambda: os.getenv("SKILLBRIDGE_OFFLINE", "0") == "1")

    data_dir: Path = ROOT / "data"
    cache_path: Path = field(default_factory=lambda: Path(os.getenv("SKILLBRIDGE_CACHE", ROOT / ".cache" / "llm_cache.sqlite")))
    chroma_dir: Path = field(default_factory=lambda: Path(os.getenv("SKILLBRIDGE_CHROMA", ROOT / ".cache" / "chroma")))
    results_dir: Path = ROOT / "results"

    # Matching parameters
    shortlist_size: int = 15      # postings pulled from the vector store before detailed scoring
    evidence_per_requirement: int = 3
    max_requirements: int = 15

    @property
    def postings_path(self) -> Path:
        """Prepared postings if the team ran scripts/prepare_postings.py, else the bundled sample."""
        prepared = self.data_dir / "processed" / "postings.jsonl"
        return prepared if prepared.exists() else self.data_dir / "sample" / "postings_sample.jsonl"


settings = Settings()
