import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    database_path: Path = ROOT / "var" / "companion.sqlite3"
    model_provider: str = "mock"
    model_timeout_seconds: float = 15
    exp029_base_url: str = "http://127.0.0.1:18791/v1"
    memory_extraction_enabled: bool = True
    memory_sweep_batch_turns: int = 3
    memory_sweep_batch_chars: int = 300
    memory_sweep_max_turns: int = 6
    structured_safety_enabled: bool = True
    safety_reply_generation: bool = True
    safety_model_evidence: bool = True
    summary_enabled: bool = True
    summary_strategy: str = "hierarchical_structured"
    recall_enabled: bool = True
    recall_strategy: str = "bm25"
    safety_model_timeout_seconds: float = 4.0

    segmented_preview_enabled: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            database_path=Path(os.environ.get("DATABASE_PATH", ROOT / "var/companion.sqlite3")),
            segmented_preview_enabled=os.environ.get("SEGMENTED_PREVIEW_ENABLED", "1") != "0",
            model_provider=os.environ.get("MODEL_PROVIDER", "mock"),
            model_timeout_seconds=float(os.environ.get("MODEL_TIMEOUT_SECONDS", "15")),
            exp029_base_url=os.environ.get("EXP029_BASE_URL", "http://127.0.0.1:18791/v1"),
            memory_extraction_enabled=os.environ.get("MEMORY_EXTRACTION_ENABLED", "1") != "0",
            memory_sweep_batch_turns=max(1, int(os.environ.get("MEMORY_SWEEP_BATCH_TURNS", "3"))),
            memory_sweep_batch_chars=max(1, int(os.environ.get("MEMORY_SWEEP_BATCH_CHARS", "300"))),
            memory_sweep_max_turns=max(1, int(os.environ.get("MEMORY_SWEEP_MAX_TURNS", "6"))),
            structured_safety_enabled=os.environ.get("STRUCTURED_SAFETY_ENABLED") != "0",
            safety_reply_generation=os.environ.get("SAFETY_REPLY_GENERATION") != "0",
            safety_model_evidence=os.environ.get("SAFETY_MODEL_EVIDENCE", "1") != "0",
            summary_enabled=os.environ.get("SUMMARY_ENABLED", "1") != "0",
            summary_strategy=os.environ.get("SUMMARY_STRATEGY", "hierarchical_structured"),
            recall_enabled=os.environ.get("RECALL_ENABLED", "1") != "0",
            recall_strategy=os.environ.get("RECALL_STRATEGY", "bm25"),
            safety_model_timeout_seconds=float(os.environ.get("SAFETY_MODEL_TIMEOUT_SECONDS", "4")),
        )
