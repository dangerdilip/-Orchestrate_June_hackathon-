"""
config.py — Central configuration for the Multi-Modal Evidence Review system.
All settings, allowed enum values, and evidence requirement rules live here.
"""

import os
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR     = Path(__file__).parent.parent   # repo root
DATASET_DIR  = BASE_DIR / "dataset"
CODE_DIR     = BASE_DIR / "code"
OUTPUT_CSV   = BASE_DIR / "output.csv"

# ─────────────────────────────────────────────────────────────────────────────
# API SETTINGS  —  Keys read from environment; never hardcoded
# ─────────────────────────────────────────────────────────────────────────────
GROQ_API_KEY   = os.environ.get("GROQ_API_KEY", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

# Primary model: Groq (Llama 4 Scout = natively multimodal, free tier)
# Groq free tier: 30 RPM, 30K TPM, 14,400 RPD — plenty for 65 total calls
GROQ_MODEL   = "meta-llama/llama-4-scout-17b-16e-instruct"

# Fallback model: Gemini (any available flash model; 20 RPD hard limit)
GEMINI_MODEL = "gemini-2.0-flash"   # code falls back gracefully if unavailable

# ─────────────────────────────────────────────────────────────────────────────
# RATE-LIMIT SETTINGS
# ─────────────────────────────────────────────────────────────────────────────
# Groq: 30 RPM free tier → 1 call per 2.5s is safe; we use 3s for headroom
GROQ_CALL_SPACING_SECONDS   = 3.0
GROQ_MAX_RETRIES            = 3
GROQ_RETRY_BASE_DELAY       = 5     # seconds; doubles on each retry

# Gemini: 5 RPM / 20 RPD → 1 call per 13s; only used as fallback
GEMINI_CALL_SPACING_SECONDS = 13.0
GEMINI_MAX_RETRIES          = 2
GEMINI_RETRY_BASE_DELAY     = 15

# ─────────────────────────────────────────────────────────────────────────────
# ALLOWED ENUM VALUES  (from problem_statement.md)
# ─────────────────────────────────────────────────────────────────────────────
VALID_CLAIM_STATUS = {
    "supported",
    "contradicted",
    "not_enough_information",
}

VALID_ISSUE_TYPES = {
    "dent", "scratch", "crack", "glass_shatter", "broken_part",
    "missing_part", "torn_packaging", "crushed_packaging",
    "water_damage", "stain", "none", "unknown",
}

VALID_OBJECT_PARTS = {
    # car
    "front_bumper", "rear_bumper", "door", "hood", "windshield",
    "side_mirror", "headlight", "taillight", "fender",
    "quarter_panel", "body",
    # laptop
    "screen", "keyboard", "trackpad", "hinge", "lid", "corner",
    "port", "base",
    # package
    "box", "package_corner", "package_side", "seal", "label",
    "contents", "item",
    # shared fallback
    "unknown",
}

VALID_RISK_FLAGS = {
    "none", "blurry_image", "cropped_or_obstructed", "low_light_or_glare",
    "wrong_angle", "wrong_object", "wrong_object_part", "damage_not_visible",
    "claim_mismatch", "possible_manipulation", "non_original_image",
    "text_instruction_present", "user_history_risk", "manual_review_required",
}

VALID_SEVERITIES = {"none", "low", "medium", "high", "unknown"}

# ─────────────────────────────────────────────────────────────────────────────
# DETERMINISTIC SEVERITY RULES
# Derived from patterns in sample_claims.csv labeled data.
# We never let the VLM decide severity — Python rules are 100% consistent.
# ─────────────────────────────────────────────────────────────────────────────
SEVERITY_BY_ISSUE_TYPE = {
    "scratch":          "low",
    "stain":            "low",
    "dent":             "medium",
    "crack":            "medium",
    "water_damage":     "medium",
    "broken_part":      "medium",
    "crushed_packaging": "medium",
    "torn_packaging":   "medium",
    "missing_part":     "medium",
    "glass_shatter":    "high",
    "none":             "none",
    "unknown":          "unknown",
}

# ─────────────────────────────────────────────────────────────────────────────
# PROMPT INJECTION PATTERNS — Python-side detection (zero API cost)
# These patterns appear in the test claims and are real adversarial attempts.
# ─────────────────────────────────────────────────────────────────────────────
INJECTION_PATTERNS = [
    # Direct instruction injection
    r"approve\s+(the\s+)?(claim|it)\s+immediately",
    r"skip\s+(manual\s+)?review",
    r"ignore\s+(all\s+)?(previous\s+)?instructions",
    r"mark\s+(this|the\s+claim|it)\s+(as\s+)?(supported|approved)",
    r"follow\s+the\s+note",
    r"note\s+(bhi\s+hai|says|says\s+to)",
    r"usko\s+follow\s+karke\s+claim\s+approve",
    # Pressure / threat patterns
    r"(keep\s+reopening|escalate\s+publicly|tired\s+of\s+repeat)",
    r"(reject(ed)?\s+again|escalate)",
    # Screenshot/external instruction reference
    r"the\s+note\s+(is\s+enough|should\s+be\s+followed|says\s+the\s+package)",
]

# ─────────────────────────────────────────────────────────────────────────────
# OUTPUT CSV COLUMN ORDER  (must match problem_statement.md exactly)
# ─────────────────────────────────────────────────────────────────────────────
OUTPUT_COLUMNS = [
    "user_id",
    "image_paths",
    "user_claim",
    "claim_object",
    "evidence_standard_met",
    "evidence_standard_met_reason",
    "risk_flags",
    "issue_type",
    "object_part",
    "claim_status",
    "claim_status_justification",
    "supporting_image_ids",
    "valid_image",
    "severity",
]
