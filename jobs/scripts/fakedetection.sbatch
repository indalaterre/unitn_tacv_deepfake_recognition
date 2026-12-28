#!/bin/bash
#SBATCH --job-name=fakedetection
#SBATCH --partition=long
#SBATCH --nodelist=gpu00
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=32G
#SBATCH --time=20:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

source .venv/bin/activate

# Load the CUDA module used when preparing your environment if required.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export HF_HOME="$SLURM_SUBMIT_DIR/.cache/huggingface"

nvidia-smi
python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"'

python src/main.py profile=baldo --multirun \
  'backbone_name=dinov2' \
  'dataset.preprocessing.wavelet_swap=false' \
  'training.score.use_gelu=false,true' \
  tracking.backend=text \
  tracking.reuse_completed=true
  
python src/main.py profile=baldo --multirun \
  'backbone_name=3d-vit' \
  'dataset.preprocessing.wavelet_swap=false,true' \
  'training.score.use_gelu=false,true' \
  tracking.backend=text \
  tracking.reuse_completed=true