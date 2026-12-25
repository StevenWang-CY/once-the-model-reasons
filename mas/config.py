"""Paths and execution settings of the MAS executor."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                       # repository root
PKG_ROOT = ROOT                                          # directory that holds the mas and graders packages
ROLE_LIB_FINAL = ROOT / "library/family_A_final.json"
POOL_MANIFESTS = ROOT / "pools/manifests"
PDATA = ROOT / "outputs/prescreen/data"                 # benchmark files (MATH and Omni-MATH parquet; docs/data.md)
OUT = ROOT / "outputs/mas_runs"                          # git-ignored (outputs/)
DATA = OUT / "data"                                      # statements / contexts fetched by fetch_data.py
ENV_FILE = ROOT / ".env"

# ---- worker model
MODEL = "gpt-5-nano-2025-08-07"
REASONING_EFFORT = "minimal"
MAX_OUTPUT_TOKENS = 2000          # default; superseded per role type below and by the caps of a job set
MAX_OUT_BY_TYPE = {"P": 3000, "A": 3000, "F": 3000, "S": 2000, "C": 2000}   # limiter pre-charges per call
MESSAGE_WORD_LIMIT = 180          # non-producer messages over this are logged, never truncated
FROZEN_LIBRARY_SHA = "197bd6be24d1ab0e"   # sha256 prefix of library/family_A_final.json (version A-v2.3)
GRADING_MODE = "lenient"          # lenient for all methods; "strict" turns the format repairs off
SERVICE_TIER = "default"          # standard tier, never Flex
PRICE = {"in": 0.05e-6, "cached": 0.005e-6, "out": 0.40e-6}   # USD / token, standard tier (gpt-5-nano)

# ---- per-model settings. Prices: USD / token, standard tier.
PRICES = {
    "gpt-5-nano-2025-08-07": PRICE,
    "gpt-5-nano": PRICE,
    "gpt-6-luna": {"in": 0.10e-6, "cached": 0.01e-6, "out": 0.50e-6},
    "gpt-4.1-nano": {"in": 0.10e-6, "cached": 0.025e-6, "out": 0.40e-6},   # cached input at the published 0.025 dollars per million tokens
}
# accepted reasoning efforts per model; None = non-reasoning model (no `reasoning` parameter is sent)
MODEL_EFFORTS = {
    "gpt-5-nano-2025-08-07": ("minimal", "low", "medium", "high"),
    "gpt-5-nano": ("minimal", "low", "medium", "high"),
    "gpt-6-luna": ("none", "low", "medium", "high", "xhigh", "max"),
    "gpt-4.1-nano": None,
}
# per-model default rate limits (each model has its own limiter state: window, 429 penalty, ramp)
MODEL_LIMITS = {
    "gpt-5-nano-2025-08-07": {"tpm": 2_000_000, "rpm": 5_000},
    "gpt-5-nano": {"tpm": 2_000_000, "rpm": 5_000},
    "gpt-6-luna": {"tpm": 500_000, "rpm": 5_000},      # start low, read the x-ratelimit headers
    "gpt-4.1-nano": {"tpm": 2_000_000, "rpm": 5_000},
}
# API key pool: alias -> environment variable (loaded from .env by name; values are never logged or stored)
API_KEYS = {"k1": "OPENAI_API_KEY", "k2": "OPENAI_API_KEY_2",
            "k3": "OPENAI_API_KEY_3", "k4": "OPENAI_API_KEY_4"}
MODEL_SHORT = {"gpt-5-nano-2025-08-07": "nano", "gpt-5-nano": "nano", "gpt-6-luna": "luna", "gpt-4.1-nano": "41nano"}
# open-weight model served by vLLM on our own GPUs (mas/llm_local.py): no price, GPU time is accounted instead
PRICES["gpt-oss-20b"] = {"in": 0.0, "cached": 0.0, "out": 0.0}
MODEL_EFFORTS["gpt-oss-20b"] = ("low", "medium", "high")
MODEL_LIMITS["gpt-oss-20b"] = {"tpm": 10 ** 12, "rpm": 10 ** 9}
MODEL_SHORT["gpt-oss-20b"] = "oss"


def price_for(model=None):
    m = model or MODEL
    if m not in PRICES:
        raise ValueError(f"no price for model {m!r}; add it to config.PRICES")
    return PRICES[m]


def check_effort(model, effort):
    """Raise if `effort` is not accepted by `model` (None = runner default)."""
    m = model or MODEL
    if m not in MODEL_EFFORTS:
        raise ValueError(f"unknown model {m!r}; add it to config.MODEL_EFFORTS")
    ok = MODEL_EFFORTS[m]
    if effort is None:
        return
    if ok is None:
        if effort != "none":
            raise ValueError(f"{m} is not a reasoning model; effort must be 'none' or unset, got {effort!r}")
        return
    if effort not in ok:
        raise ValueError(f"{m} does not accept effort {effort!r} (accepted: {ok})")

# ---- Build-tier limits
TPM_LIMIT = 2_000_000
RPM_LIMIT = 5_000
SAFETY = 0.90                     # use at most 90% of the published limits
RAMP_START_TPM = 1_000_000        # do not grow load by >50% per 15 min above ~1M TPM
RAMP_STEP = 1.5
RAMP_PERIOD_S = 15 * 60

SPEND_REPORT_EVERY_USD = 50.0     # a spend summary every 50 dollars of cumulative cost; calls are never paused

POOL_SEED = 20261006
MAS_SEED = 20261007               # default seed for role sets, graphs and question order

CATEGORY = {"math": "math", "omni_math": "math", "codeforces": "code", "hotpotqa": "qa", "musique": "qa"}
MANIFEST_FILE = {"math": "math.csv", "omni_math": "omni_math.csv", "codeforces": "codeforces.csv",
                 "hotpotqa": "hotpotqa.csv", "musique": "musique.csv"}
BENCH_ALIASES = {"MATH": "math", "Omni-MATH": "omni_math", "Codeforces": "codeforces", "HotpotQA": "hotpotqa",
                 "MuSiQue": "musique"}


def bench_key(b):
    b2 = BENCH_ALIASES.get(b, b)
    b2 = str(b2).lower().replace("-", "_")
    if b2 not in CATEGORY:
        raise ValueError(f"unknown benchmark {b!r}")
    return b2
