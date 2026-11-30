#!/bin/bash
# Submit one CPU job per model computing CARE-PSNR and MicroSSIM per FOV (1_compute_metrics.py).
#
# Usage: ./compute_metrics.sh [options]
#
# Options:
#   --models "K1 K2 ..."     Model keys (default: all 12 models, see models.py), e.g. "cpg0036/HepG2"
#   --predictions_root DIR   Root of one predicted dataset (default: /project/cell_paint_mono/predictions),
#                            e.g. /project/cell_paint_mono/predictions_posterior/sample_0
#   --n_fit N                FOVs per channel for the MicroSSIM fit (default: 0 = all, as in the paper)
#   --partition NAME         (default: cpuq)
#   --cpus N                 CPUs per job, also the number of workers (default: 16)
#   --mem XG                 (default: 300G; the full MicroSSIM fit holds a whole channel in memory,
#                            about 165 bytes per pixel; cpg0036 HepG2 needs about 700G, see below)
#   --time HH:MM:SS          (default: 04:00:00; expected 1 to 2 h)
#   --dependency JOBS        Colon-separated job ids (e.g. the model's prediction jobs); the
#                            metrics jobs start only after all of them end with exit 0 (afterok)
#   --local                  Run in this shell instead of submitting
#   --help
#
# Output: paper_metrics_per_fov.csv and paper_metrics_microssim_fit.csv in each model's
# prediction folder; logs in {predictions_root}/paper_metrics_logs/.
# Then: python 2_make_table.py --out_dir <draft>/tables
#
# cpg0036 HepG2 (3,563 FOVs) does not fit on a cpuq node (570 GB); run it on a 1 TB node:
#   ./compute_metrics.sh --models cpg0036/HepG2 --partition gpuq --mem 950G --time 08:00:00

SUBMIT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS=""; PRED_ROOT="/project/cell_paint_mono/predictions"; N_FIT=0; SLURM_PARTITION="cpuq"; SLURM_CPUS=16; SLURM_MEM="300G"; SLURM_TIME="04:00:00"; LOCAL=false; DEPENDENCY_JOBS=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --models)    MODELS="$2";          shift 2 ;;
        --predictions_root) PRED_ROOT="$2"; shift 2 ;;
        --n_fit)     N_FIT="$2";           shift 2 ;;
        --partition) SLURM_PARTITION="$2"; shift 2 ;;
        --cpus)      SLURM_CPUS="$2";      shift 2 ;;
        --mem)       SLURM_MEM="$2";       shift 2 ;;
        --time)      SLURM_TIME="$2";      shift 2 ;;
        --dependency) DEPENDENCY_JOBS="$2"; shift 2 ;;
        --local)     LOCAL=true;           shift ;;
        --help) sed -n '2,27p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "ERROR: Unknown option: $1" >&2; exit 1 ;;
    esac
done

_activate_conda() {
    for CONDA_PATH in \
        "/localscratch/mambaforge/etc/profile.d/conda.sh" \
        "${HOME}/mambaforge/etc/profile.d/conda.sh" \
        "${HOME}/miniforge3/etc/profile.d/conda.sh" \
        "${HOME}/miniconda3/etc/profile.d/conda.sh" \
        "${HOME}/anaconda3/etc/profile.d/conda.sh"; do
        if [ -f "${CONDA_PATH}" ]; then
            source "${CONDA_PATH}"
            conda activate microsplit_jobs || exit 1
            export PYTHONPATH="/home/diya.srivastava/Desktop/repos/JUMP-MicroSplit/src:${PYTHONPATH:-}"
            return
        fi
    done
    echo "ERROR: Conda not found" >&2; exit 1
}

if [[ -z "$MODELS" ]]; then
    _activate_conda
    MODELS=$(cd "${SUBMIT_DIR}" && python -c "from models import MODELS; print(' '.join(f\"{m.experiment}/{m.label.replace(' ', '_')}\" for m in MODELS))")
fi

LOG_DIR="${PRED_ROOT}/paper_metrics_logs"; mkdir -p "${LOG_DIR}"
DEPENDENCY_DIRECTIVE=""
[[ -n "$DEPENDENCY_JOBS" ]] && DEPENDENCY_DIRECTIVE="#SBATCH --dependency=afterok:${DEPENDENCY_JOBS}"
SUBMITTED=()
for KEY in ${MODELS}; do
    CMD="cd ${SUBMIT_DIR} && python 1_compute_metrics.py --model ${KEY} --predictions_root ${PRED_ROOT} --n_fit ${N_FIT} --workers ${SLURM_CPUS}"
    if [[ "$LOCAL" == true ]]; then
        _activate_conda; eval "${CMD}"; continue
    fi
    NAME="${KEY//\//_}"
    JOB_ID=$(sbatch --parsable <<EOF
#!/bin/bash
#SBATCH --job-name=metrics_$(basename "${PRED_ROOT}")_${NAME}
#SBATCH --output=${LOG_DIR}/${NAME}_%j.log
#SBATCH --error=${LOG_DIR}/${NAME}_%j.log
#SBATCH --partition=${SLURM_PARTITION}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=${SLURM_CPUS}
#SBATCH --mem=${SLURM_MEM}
#SBATCH --time=${SLURM_TIME}
${DEPENDENCY_DIRECTIVE}

echo "Job \${SLURM_JOB_ID}: metrics ${KEY} | Node: \${SLURMD_NODENAME} | Start: \$(date)"
$(declare -f _activate_conda)
_activate_conda
set -e
${CMD}
echo "End: \$(date)"
EOF
)
    echo "Submitted ${JOB_ID}: ${KEY}" >&2
    SUBMITTED+=("${JOB_ID}")
done
[[ "$LOCAL" == false ]] && { echo "Submitted: ${#SUBMITTED[@]} jobs" >&2; (IFS=:; echo "${SUBMITTED[*]}"); }
