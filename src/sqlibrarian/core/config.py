# src/sqlibrarian/core/config.py
"""All settings, in one typed place.

Values come from environment variables or the .env file in the repo root; a setting's
name is the same as its .env key (RECORDS_DB_URL). Everything except secrets and
connections has a default, so the same code runs on a laptop and on Kaggle; override any
of them in .env without touching code. .env.example lists and explains them all.

Secrets are SecretStr: printing the settings shows ********** instead of the value.
Read one with s.secret("HF_TOKEN") (None when unset) or s.require("JWT_SECRET") (stops
with a clear message when unset). The API checks its own required settings at startup.

    from sqlibrarian.core.config import get_settings
    s = get_settings()
    s.BASE_MODEL, s.paths.dev_questions, s.records_dsn
"""

from functools import cached_property, lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# src/sqlibrarian/core/config.py -> the repo root (also on Kaggle: editable install)
_REPO_ROOT = Path(__file__).resolve().parents[3]


class Paths:
    """Every data file the scripts read or write, built from one root."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.data = root / "data"
        self.eval = self.data / "eval"
        self.training = self.data / "training"
        # evaluation
        self.schema = self.eval / "schema.txt"
        self.dev_questions = self.eval / "dev_questions.jsonl"
        # the same schema and dev questions under unseen names (training_data/schema_variants.py)
        self.schema_heldout = self.eval / "schema_heldout.txt"
        self.dev_questions_heldout = self.eval / "dev_questions_heldout.jsonl"
        self.test_questions = self.eval / "test_questions.jsonl"  # built, frozen at testset-v1
        self.test_questions_csv = self.eval / "test_questions.csv"  # written by hand
        self.attacks = self.eval / "attacks.jsonl"
        self.predictions = self.eval / "predictions"
        self.plan_flags_expected = self.eval / "plan_flags_expected.jsonl"
        # training data, in the order the pipeline makes it
        self.public = self.training / "public"
        self.public_filtered = self.training / "public_filtered"
        self.raw_generated = self.training / "raw_generated.jsonl"
        self.own_pairs = self.training / "own_pairs.jsonl"
        self.own_pairs_arabic = self.training / "own_pairs_arabic.jsonl"
        self.review_sheet = self.training / "review_sample.csv"
        self.own_pairs_reviewed = self.training / "own_pairs_reviewed.jsonl"
        self.own_pairs_clean = self.training / "own_pairs_clean.jsonl"
        self.configs = root / "configs"  # one YAML file per training run
        self.runs = root / "runs"  # training outputs (git-ignored)
        # baselines without fine-tuning (docs/baselines_plan.md)
        self.baselines = root / "data" / "baselines"
        self.template_bank = self.baselines / "template_bank.yaml"
        self.baselines_config = self.configs / "baselines.yaml"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=_REPO_ROOT / ".env", extra="ignore")

    # --- secrets and connections (no defaults: they live only in .env) -------------
    RECORDS_DB_URL: str | None = None
    APP_DB_URL: str | None = None
    GROQ_API_KEY: SecretStr | None = None
    MLFLOW_TRACKING_URI: str | None = None
    MLFLOW_TRACKING_USERNAME: str | None = None
    MLFLOW_TRACKING_PASSWORD: SecretStr | None = None
    HF_TOKEN: SecretStr | None = None  # write token: datasets and models on the Hugging Face Hub
    # The API's database roles (row-level security applies to them)
    READER_DB_URL: str | None = None
    APPROVER_DB_URL: str | None = None
    CHECKER_DB_URL: str | None = None
    JWT_SECRET: SecretStr | None = None
    DEMO_PASSWORD: SecretStr | None = None  # one password for every fake user (db/seed_users.py)

    # --- models -----------------------------------------------------------------------
    BASE_MODEL: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct"  # chosen at the P0 gate
    PAIR_GENERATOR_MODEL: str = "openai/gpt-oss-120b"  # writes training pairs (Groq)
    PAIR_GENERATOR_BASE_URL: str = "https://api.groq.com/openai/v1"
    EMBEDDING_MODEL: str = "intfloat/multilingual-e5-large"  # decontamination

    # --- limits -----------------------------------------------------------------------
    MAX_TRAIN_TOKENS: int = Field(2048, gt=0)  # longer training examples are dropped
    STATEMENT_TIMEOUT: str = "3s"  # every query run against records_db
    # validate_pairs: when the whole-database answer is only NULLs, at least
    # `VALIDATE_MIN_STUDENTS` of `VALIDATE_CHECK_STUDENTS` single students must get a value.
    VALIDATE_CHECK_STUDENTS: int = Field(30, ge=1)
    VALIDATE_MIN_STUDENTS: int = Field(2, ge=1)
    # validate_pairs: most differently worded questions kept for one SQL, per language.
    MAX_PHRASINGS_PER_SQL: int = Field(5, ge=1)
    # ...but more for a plain stored-value read (sql.reads_stored_value), e.g. "my GPA"
    # = SELECT cumulative_gpa FROM students: the model needs many wordings to stop computing it.
    MAX_PHRASINGS_STORED_VALUE: int = Field(20, ge=1)
    # Baselines without fine-tuning (sqlibrarian/baselines, docs/baselines_plan.md)
    BASELINE_WAIT_SECONDS: float = Field(20.0, ge=0)  # between Groq calls (per-minute limit)
    TEMPLATE_MIN_SIMILARITY: float = Field(0.35, gt=0, le=1)  # B4: below this, refuse
    COURSE_MATCH_MIN_SCORE: float = Field(85.0, gt=0, le=100)  # B4: rapidfuzz score 0-100
    BASELINE_EXAMPLES: int = Field(3, ge=1)  # B2/B3: similar training pairs in the prompt
    # The agent without fine-tuning (services/agent.py): a large Groq model with tools
    AGENT_MODEL: str = "openai/gpt-oss-120b"
    AGENT_BASE_URL: str = (
        "https://api.groq.com/openai/v1"  # any OpenAI-compatible server with tools
    )
    AGENT_PROMPT_VERSION: str = "v1"  # a folder in prompts/agent/
    AGENT_MAX_STEPS: int = Field(8, ge=1, le=15)  # model calls per question, at most
    AGENT_TOKEN_BUDGET: int = Field(40000, gt=0)  # tokens per question, at most (all calls)
    AGENT_ROWS_TO_MODEL: int = Field(
        20, ge=0
    )  # rows read_database shows the model (0: counts only)
    AGENT_TIMEOUT_SECONDS: float = Field(60.0, gt=0)
    # Schema augmentation (training_data/schema_variants.py): each own pair is also shown under
    # `SCHEMA_AUG_COPIES` renamed schemas, drawn from `SCHEMA_VARIANT_COUNT` variants. A
    # variant renames each table with chance `SCHEMA_TABLE_SHARE` and each column with a
    # synonym with chance `SCHEMA_COLUMN_SHARE`. Run 9 (2026-11-17): 3 copies at 0.8 (were
    # 2 at 0.6), so our own names are ~40% of what training shows instead of ~60%.
    SCHEMA_VARIANT_COUNT: int = Field(16, gt=0)
    SCHEMA_VARIANT_SEED: int = 7
    SCHEMA_AUG_COPIES: int = Field(3, ge=0)
    SCHEMA_TABLE_SHARE: float = Field(0.8, ge=0, le=1)
    SCHEMA_COLUMN_SHARE: float = Field(0.8, ge=0, le=1)
    RESULT_ROW_LIMIT: int = Field(200, gt=0)  # the guard adds LIMIT 200 to every query
    GROQ_MAX_CALLS_PER_DAY: int = Field(30, gt=0)  # ~6,000 tokens each, under 200K/day
    GROQ_WAIT_SECONDS: float = Field(45.0, ge=0)  # between calls, under 8K tokens/minute
    DECONTAMINATION_THRESHOLD: float = Field(0.9, gt=0, le=1)  # cosine similarity
    MLFLOW_BASELINE_EXPERIMENT: str = "sqlibrarian-baseline"
    TEST_SET_PER_LANG: int = Field(100, gt=0)  # en / ar / mixed questions in the test set

    # --- Hugging Face Hub (private repos, under the token's user) --------------------
    HF_DATASET_NAME: str = "sqlibrarian-training-data"  # configs: public, own
    HF_MODEL_PREFIX: str = "sqlibrarian"  # models: <prefix>-<run name>

    # --- training ---------------------------------------------------------------------
    MLFLOW_SFT_EXPERIMENT: str = "sqlibrarian-sft"
    MLFLOW_GRPO_EXPERIMENT: str = "sqlibrarian-grpo"

    # --- prompts (src/sqlibrarian/prompts/<name>/<version>/) --------------------------
    SQL_PROMPT_VERSION: str = "v1"  # every trained model learned one version: change with care

    # --- API ---------------------------------------------------------------------------
    # Any OpenAI-compatible server: llama.cpp `llama-server` (CPU, GGUF) or vLLM (GPU).
    MODEL_SERVER_URL: str = "http://localhost:8080/v1"
    SERVED_MODEL_NAME: str = "sqlibrarian"  # llama.cpp ignores it; vLLM --served-model-name
    GENERATION_MAX_TOKENS: int = Field(256, gt=0)
    MODEL_TIMEOUT_SECONDS: float = Field(30.0, gt=0)
    JWT_TTL_MINUTES: int = Field(60, gt=0)
    QUESTION_MAX_CHARS: int = Field(500, gt=0)
    API_URL: str = "http://localhost:8000"  # where the UI finds the API
    UI_HOST: str = "127.0.0.1"  # 0.0.0.0 inside a container (compose sets it)
    UI_PORT: int = Field(7860, gt=0)

    # --- logging ----------------------------------------------------------------------
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "console"  # "console" on a laptop, "json" for machines

    PROJECT_ROOT: Path = _REPO_ROOT

    @cached_property
    def paths(self) -> Paths:
        return Paths(self.PROJECT_ROOT)

    @property
    def records_dsn(self) -> str:
        """RECORDS_DB_URL, or a clear error for scripts that need the database.
        (Optional in the class so GPU scripts on Kaggle, which have no database,
        still load the settings.)"""
        if not self.RECORDS_DB_URL:
            raise SystemExit("RECORDS_DB_URL is not set: add it to .env (see .env.example)")
        return self.RECORDS_DB_URL

    def secret(self, name: str) -> str | None:
        """A setting's plain value: unwraps a SecretStr, None when it is not set."""
        value = getattr(self, name)
        return value.get_secret_value() if isinstance(value, SecretStr) else value

    def require(self, name: str) -> str:
        """A setting the running code needs (its plain value), or a clear error naming it."""
        value = self.secret(name)
        if not value:
            raise SystemExit(f"{name} is not set: add it to .env (see .env.example)")
        return value

    def missing(self, *names: str) -> list[str]:
        """Which of these settings are not set: for a startup check that lists them all at once,
        names only, never values (they may be secrets)."""
        return [name for name in names if not self.secret(name)]


@lru_cache
def get_settings() -> Settings:
    return Settings()
