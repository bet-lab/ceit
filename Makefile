.PHONY: setup \
       train train-no-type train-no-srt train-perceiver train-all \
       tune-ceit tune-perceiver tune-all \
       eval-same eval-cross eval-removal eval-placement eval-field eval-all \
       eval-ablation-no-type eval-ablation-no-type-cross eval-ablation-no-srt eval-perceiver eval-paper-all \
       stats-paired \
       curate relabel curate-removal all verify verify-stats

# --- Setup ---
setup:
	uv sync

# --- Training ---
train:
	uv run python scripts/train.py --config configs/train.yaml

train-no-type:
	uv run python scripts/train.py --config configs/train_no_type.yaml

train-no-srt:
	uv run python scripts/train.py --config configs/train_no_srt.yaml

train-perceiver:
	uv run python scripts/train.py --config configs/train_perceiver.yaml --model-type perceiver

train-all: train train-no-type train-no-srt train-perceiver

tune-ceit:
	uv run python scripts/tune.py --config configs/tune_ceit.yaml --model-type ceit

tune-perceiver:
	uv run python scripts/tune.py --config configs/tune_perceiver.yaml --model-type perceiver

tune-all: tune-ceit tune-perceiver

# --- Evaluation: Full CEiT ---
eval-same:
	uv run python scripts/evaluate.py same-type --config configs/eval.yaml

eval-cross:
	uv run python scripts/evaluate.py cross-type --config configs/eval.yaml

eval-removal:
	uv run python scripts/evaluate.py removal --config configs/eval.yaml

eval-placement:
	uv run python scripts/evaluate.py placement --config configs/eval.yaml

eval-field:
	uv run python scripts/evaluate.py field --config configs/eval.yaml

eval-all: eval-same eval-cross eval-removal eval-placement eval-field

# --- Evaluation: Ablation variants & Perceiver ---
eval-ablation-no-type:
	uv run python scripts/evaluate.py same-type --config configs/eval_no_type.yaml

eval-ablation-no-type-cross:
	uv run python scripts/evaluate.py cross-type --config configs/eval_no_type.yaml

eval-ablation-no-srt:
	uv run python scripts/evaluate.py same-type --config configs/eval_no_srt.yaml

eval-perceiver:
	uv run python scripts/evaluate.py same-type --config configs/eval_perceiver.yaml

eval-paper-all: eval-all eval-ablation-no-type eval-ablation-no-type-cross eval-ablation-no-srt eval-perceiver

# --- Statistics ---
stats-paired:
	uv run python scripts/paired_stats.py

# --- Post-processing ---
curate:
	uv run python scripts/curate_results.py

relabel:
	uv run python scripts/relabel_results.py

curate-removal:
	uv run python scripts/curate_removal.py

# --- Full Pipeline ---
all: setup train-all eval-paper-all stats-paired curate relabel curate-removal

# --- Verification ---
verify:
	uv run pytest tests/test_checkpoint_compat.py tests/test_result_consistency.py tests/test_paired_stats.py -v

verify-stats:
	uv run pytest tests/test_paired_stats.py -v
