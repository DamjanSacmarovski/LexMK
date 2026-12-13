"""Конфигурација на LexMK (се чита од .env / променливи на околината)."""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


class Settings:
    # --- LLM (OpenAI или компатибилен API) ---
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "").strip()
    openai_base_url: str = os.getenv("OPENAI_BASE_URL", "").strip()
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()
    # Qwen/vLLM: false = исклучено „размислување“ (многу побрзо). Се праќа само кога е зададен OPENAI_BASE_URL.
    llm_thinking: bool = _bool("LLM_THINKING", False)
    # Правна преформулација на прашањето пред пребарување (hit@4 на eval: 55% -> 70%; со rerank 95%)
    rewrite_query: bool = _bool("REWRITE_QUERY", True)

    # --- Embeddings: "openai" или "local" (HuggingFace / sentence-transformers) ---
    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "openai").strip().lower()
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large").strip()
    # Опц. инструкција за Qwen3-Embedding прашања; на нашиот eval ја влошува точноста (55% -> 45%), затоа е празна
    query_instruction: str = os.getenv("QUERY_INSTRUCTION", "").strip()

    # --- Векторска база ---
    chroma_dir: Path = Path(os.getenv("CHROMA_DIR", str(BASE_DIR / "data" / "chroma")))

    # --- RAG ---
    top_k: int = int(os.getenv("TOP_K", "4"))
    # Колку кандидати по сличност добива LLM за rerank (0 = без rerank)
    rerank_pool: int = int(os.getenv("RERANK_POOL", "12"))
    max_chunk_chars: int = int(os.getenv("MAX_CHUNK_CHARS", "1400"))

    # --- Админ / стартување ---
    admin_token: str = os.getenv("ADMIN_TOKEN", "").strip()
    auto_seed: bool = _bool("AUTO_SEED", True)
    # При старт однапред одговори ги примерите од UI (клик на пример = моментален одговор)
    warm_examples: bool = _bool("WARM_EXAMPLES", True)
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "25"))

    # --- Говор во текст (микрофон) ---
    stt_model: str = os.getenv("STT_MODEL", "whisper").strip()
    stt_language: str = os.getenv("STT_LANGUAGE", "mk").strip()
    # --- Текст во говор (копче „Слушни“): Microsoft Edge неврални гласови ---
    tts_voice: str = os.getenv("TTS_VOICE", "mk-MK-MarijaNeural").strip()
    # резервен глас: бугарскиот ја чита македонската кирилица разбирливо
    tts_fallback_voice: str = os.getenv("TTS_FALLBACK_VOICE", "bg-BG-KalinaNeural").strip()
    # машки глас (избор „Машки глас“ во UI); горните два се женските
    tts_voice_male: str = os.getenv("TTS_VOICE_MALE", "mk-MK-AleksandarNeural").strip()
    tts_fallback_voice_male: str = os.getenv("TTS_FALLBACK_VOICE_MALE", "bg-BG-BorislavNeural").strip()


settings = Settings()
