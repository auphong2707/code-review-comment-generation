"""Project-wide constants, active model identifiers, and dataset registry.

Per-combination training hyperparameters live in `src/training/specs.py` (frozen)
and `src/training/specs_revision.py` / `src/training/protocols.py` (Phase 3).
"""

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# [0. GENERAL CONSTANTS]
# -----------------------------------------------------------------------------------
# All run artifacts live under assets/ (gitignored): results, logs, wandb, HF cache.
ASSETS_DIR                  = "assets/"
DATA_DIR                    = ASSETS_DIR + "data/"
RESULTS_DIR                 = ASSETS_DIR + "results/"
WANDB_DIR                   = ASSETS_DIR + "wandb/"
CACHE_DIR                   = ASSETS_DIR + "cache/"
SEED                        = 42

DATASET_NAME                = "acra_by_ls_pt"  # acra_by_ls_pt or trans_review
HUGGINGFACE_DATASET_ID      = "PhucInAI/code-review-comment-generation"  # single public HF dataset repo
TRAIN_DATA_DIR              = DATA_DIR + "Code_Review/msg-train.jsonl"
VAL_DATA_DIR                = DATA_DIR + "Code_Review/msg-valid.jsonl"
TEST_DATA_DIR               = DATA_DIR + "Code_Review/msg-test.jsonl"

INPUT_MAX_LENGTH            = 512
OUTPUT_MAX_LENGTH           = 256
OUTPUT_MIN_LENGTH           = 2
NUM_BEAMS                   = 3
NUM_WORKERS                 = 4

WANDB_PROJECT               = "code-review-comment-generation"
# Placeholder default prevents accidental model-repo uploads unless overridden (see is_placeholder_repo);
# revision results sync via HUGGINGFACE_DATASET_ID ("PhucInAI/code-review-comment-generation").
HUGGINGFACE_REPO_ID         = "your-huggingface-username/code-review-comment-generation"

LR = [1e-5, 5e-5, 1e-4, 5e-4, 1e-3]

CAUSAL_REVIEW_SYSTEM_PROMPT = (
    "You are a code reviewer. Output exactly ONE concise, actionable comment "
    "on the code. No restating, no extra context, no pleasantries. "
    "Recommend to use up to 60 words. (longer if needed)"
)
# -----------------------------------------------------------------------------------

# [1. MODEL & TOKENIZER IDENTIFIERS]
# -----------------------------------------------------------------------------------
MODEL_CT5                   = "Salesforce/codet5-base"
TOKENIZER_CT5               = MODEL_CT5

MODEL_PLBART                = "uclanlp/plbart-base"
TOKENIZER_PLBART            = MODEL_PLBART

MODEL_QWEN15                = "Qwen/CodeQwen1.5-7B-Chat"
TOKENIZER_QWEN15            = MODEL_QWEN15

MODEL_QWEN25                = "Qwen/Qwen2.5-Coder-7B-Instruct"
TOKENIZER_QWEN25            = MODEL_QWEN25

MODEL_QWEN25_0_5B           = "Qwen/Qwen2.5-0.5B-Instruct"
TOKENIZER_QWEN25_0_5B       = MODEL_QWEN25_0_5B

MODEL_QWEN25_14B            = "Qwen/Qwen2.5-Coder-14B-Instruct"
TOKENIZER_QWEN25_14B        = MODEL_QWEN25_14B
# -----------------------------------------------------------------------------------

# [2. DATASET REGISTRY]
# -----------------------------------------------------------------------------------
DATASET_CONFIGS = {
    "trans_review": {
        "input_column": "code_tokens",
        "target_column": "docstring_tokens",
        "join_tokens": True,           # columns are token lists, joined with spaces
        "prompt_suffix": "",           # prompt header reads "Code:"
        "data_files": {
            "train": "assets/data/Trans_Review/train.jsonl",
            "validation": "assets/data/Trans_Review/val.jsonl",
            "test": "assets/data/Trans_Review/test.jsonl",
        },
    },
    "acra_by_ls_pt": {
        "input_column": "patch",
        "target_column": "msg",
        "join_tokens": False,
        "prompt_suffix": " changes",   # prompt header reads "Code changes:"
        "data_files": {
            "train": TRAIN_DATA_DIR,
            "validation": VAL_DATA_DIR,
            "test": TEST_DATA_DIR,
        },
    },
}


def get_dataset_config(name):
    try:
        return DATASET_CONFIGS[name]
    except KeyError:
        raise ValueError(
            f"Unknown dataset: {name}; expected one of {sorted(DATASET_CONFIGS)}"
        ) from None


def is_placeholder_repo(repo_id):
    """True for the shipped 'your-huggingface-username/...' placeholder ids."""
    return isinstance(repo_id, str) and repo_id.startswith("your-huggingface-username/")
