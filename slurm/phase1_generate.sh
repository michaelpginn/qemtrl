#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --mem=8GB
#SBATCH --cpus-per-task=2
#SBATCH --time=2-00:00:00
#SBATCH --partition=ghx4
#SBATCH --account=bgje-dtai-gh
#SBATCH --gpu-bind=verbose,closest
#SBATCH --out=logs/%j.log
#SBATCH --error=logs/%j.log
#SBATCH --mail-user=michael.ginn@colorado.edu
#SBATCH --mail-type=ALL

cd "$SLURM_SUBMIT_DIR"
# uv sync
# uv pip install flash-attn setuptools --no-build-isolation

echo "=== CUDA + PyTorch diagnostics ==="
uv run python - <<'PY'
import torch, os
print("CUDA visible devices:", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("Torch CUDA version:", torch.version.cuda)
print("Torch built with:", torch.__config__.show())
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Detected GPUs:", torch.cuda.device_count())
    print("GPU 0:", torch.cuda.get_device_name(0))
PY

if [ -n "$1" ]; then
    RESULTS_DIR="$1"
    if [ ! -d "$RESULTS_DIR" ]; then
        echo "Error: provided directory '$RESULTS_DIR' does not exist"
        exit 1
    fi
    echo "Reusing existing results directory: $RESULTS_DIR"
else
    TIMESTAMP=$(date +%s)
    RESULTS_DIR="results/${TIMESTAMP}-phase1"
    mkdir -p "$RESULTS_DIR"
    echo "Created results directory: $RESULTS_DIR"
fi

LANGS_CSV="data/flores_plus_langs.csv"
CONFIG="configs/phase1_generate.yaml"

while IFS=, read -r lang_code _rest <&3; do
    lang_code="${lang_code%$'\r'}"
    [ -z "$lang_code" ] && continue

    if [ "$lang_code" = "eng_Latn" ]; then
        echo "Skipping $lang_code (source language)"
        continue
    fi

    LANG_DIR="${RESULTS_DIR}/${lang_code}"
    if [ -f "${LANG_DIR}/metrics.json" ]; then
        echo "Skipping $lang_code (metrics.json already exists in $LANG_DIR)"
        continue
    fi

    echo "=== Running generation for $lang_code -> $LANG_DIR ==="
    if uv run python run.py "$CONFIG" -o "language=${lang_code}" -d "$LANG_DIR"; then
        echo "Finished $lang_code"
    else
        echo "ERROR: generation failed for $lang_code (exit code $?), continuing..."
    fi
done 3< <(tail -n +2 "$LANGS_CSV")
