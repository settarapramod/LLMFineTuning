from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class RAGConfig:
    data_dir: Path = PROJECT_ROOT / "data" / "knowledge_base"
    eval_path: Path = PROJECT_ROOT / "data" / "eval_queries.json"
    embedding_model: str = "all-MiniLM-L6-v2"
    chunk_size: int = 450
    chunk_overlap: int = 80
    top_k: int = 4
    mmr_lambda: float = 0.65
    hybrid_alpha: float = 0.7
    use_query_expansion: bool = False
    use_hybrid: bool = False
    use_mmr: bool = False


BASELINE_CONFIG = RAGConfig()

OPTIMIZED_CONFIG = RAGConfig(
    chunk_size=320,
    chunk_overlap=100,
    top_k=5,
    mmr_lambda=0.6,
    hybrid_alpha=0.65,
    use_query_expansion=True,
    use_hybrid=True,
    use_mmr=True,
)
