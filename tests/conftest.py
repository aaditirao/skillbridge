"""Test setup: force offline mode and temporary cache/index folders BEFORE skillbridge is imported."""
import os
import sys
import tempfile
from pathlib import Path

_tmp = Path(tempfile.mkdtemp(prefix="skillbridge-tests-"))
os.environ["SKILLBRIDGE_OFFLINE"] = "1"
os.environ["SKILLBRIDGE_CACHE"] = str(_tmp / "cache.sqlite")
os.environ["SKILLBRIDGE_CHROMA"] = str(_tmp / "chroma")
os.environ.pop("OPENAI_API_KEY", None)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
