#!/bin/bash
#SBATCH --job-name=fig7-depth4
#SBATCH -c 4
#SBATCH --mem=12G
#SBATCH --time=7:30:00
#SBATCH --output=logs/fig7_%j.out
#SBATCH --error=logs/fig7_%j.err
#SBATCH -p cpu
#SBATCH --mail-type=BEGIN,END,FAIL,TIME_LIMIT_80

set -euo pipefail

hostname; date

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

source ~/STATS690B_final_project/.venv/bin/activate
which python && python --version

python -u main.py --device cpu "$@"
