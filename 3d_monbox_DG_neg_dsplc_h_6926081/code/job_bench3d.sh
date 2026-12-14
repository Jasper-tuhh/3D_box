#!/bin/bash -l
#SBATCH --job-name=bench3d
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4000
#SBATCH --time=24:00:00
#SBATCH --output=/work/skf/cvu7589/3D_box/out/%x_%j.out
#SBATCH --error=/work/skf/cvu7589/3D_box/err/%x_%j.err

#   MOD_SCALES (e.g. 0.1,1,10: multipliers of mu and K; one result folder)
#   REG_FOLLOWS_MODULUS (1: regularisation k scales with the modulus, default 0)

#   e.g.  sbatch --export=ALL,CASE=cbox,SWEEP=h,MOD_SCALES=0.1,1,10  job_bench3d.sh

#   Re-plot later with:  python plotting.py results3d_<...>

BASE_BOX_DIR="/work/skf/cvu7589/3D_box"
mkdir -p "${BASE_BOX_DIR}/out" "${BASE_BOX_DIR}/err"

. /etc/profile.d/module.sh
module purge
module load anaconda/2023.07-1
eval "$(conda shell.bash hook)"
conda activate "$WORK/envs/fenicsx"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg

case "${CASE:-}" in
  cbox|monbox) ;;
  *) echo "CASE must be cbox or monbox (got '${CASE:-}')"; exit 1 ;;
esac

M_CHECK="20x10"
M_H="20x10,40x20,60x30"
M_P="20x10"
M_HP="20x10,40x20"
DEF_NZ="8"
DEF_DEPTH="<2D width>"

case "${SWEEP:-}" in
  check) export MESHES="${MESHES:-$M_CHECK}"; export P_VALUES="${P_VALUES:-2}";       export ZBC="${ZBC:-plane_strain}"; export NZ="${NZ:-1}" ;;
  h)     export MESHES="${MESHES:-$M_H}";     export P_VALUES="${P_VALUES:-2}" ;;
  p)     export MESHES="${MESHES:-$M_P}";     export P_VALUES="${P_VALUES:-2,3,4,5,6}" ;;
  hp)    export MESHES="${MESHES:-$M_HP}";    export P_VALUES="${P_VALUES:-2,3,4}" ;;
  *) echo "SWEEP must be check, h, p or hp (got '${SWEEP:-}')"; exit 1 ;;
esac

echo "node: $(hostname)  kernel: $(uname -r)  glibc: $(ldd --version | head -1)"
echo "CASE=$CASE SWEEP=$SWEEP MESHES=$MESHES P_VALUES=$P_VALUES ZBC=${ZBC:-free} NZ=${NZ:-$DEF_NZ} DEPTH=${DEPTH:-$DEF_DEPTH}"
echo "MOD_SCALES=${MOD_SCALES:-1} REG_FOLLOWS_MODULUS=${REG_FOLLOWS_MODULUS:-0}"
echo "MATERIAL_MODEL=${MATERIAL_MODEL:-<case default>} REG_VALUE=${REG_VALUE:-1e-10} REG_METHODS=${REG_METHODS:-huhu_lulu,huhu}"

if [ -z "${SLURM_JOB_ID:-}" ] && [ -z "${SLURM_JOBID:-}" ]; then
  echo "Warning: SLURM_JOBID is not set; using 'local_test'"
fi
JOB_ID_VAL="${SLURM_JOBID:-${SLURM_JOB_ID:-local_test}}"

MYWORKDIR="${SCRATCH}/${JOB_ID_VAL}"
mkdir -p "$MYWORKDIR"
cp "$SLURM_SUBMIT_DIR"/*.py "$MYWORKDIR"/ 2>/dev/null || true
[ -d "$SLURM_SUBMIT_DIR/src" ] && cp -r "$SLURM_SUBMIT_DIR/src" "$MYWORKDIR"/
cd "$MYWORKDIR"

export PYTHONPATH="$MYWORKDIR:${PYTHONPATH:-}"
export XDG_CACHE_HOME="$MYWORKDIR/cache"
export HOME="$MYWORKDIR"
mkdir -p "$XDG_CACHE_HOME"

RESULTDIR="${BASE_BOX_DIR}/3d_${CASE}_pos_dsplc_${SWEEP}_${JOB_ID_VAL}" # edit name !
mkdir -p "$RESULTDIR/code"

save_results() {
    local exit_code=$?

    mkdir -p "$RESULTDIR" "$RESULTDIR/code"
    # Copy simulation outputs and sweep plots
    shopt -s nullglob
    local sim_dirs=(${CASE}3d_* ${CASE}_3d_*)
    shopt -u nullglob
    if [ "${#sim_dirs[@]}" -gt 0 ]; then
        cp -r "${sim_dirs[@]}" "$RESULTDIR"/
    fi
    [ -d "$MYWORKDIR/${CASE}3d_sweep_plots" ] && cp -r "$MYWORKDIR/${CASE}3d_sweep_plots" "$RESULTDIR"/

    # Save scripts, src library, and job script snapshot for reproducibility
    cp "$SLURM_SUBMIT_DIR"/*.py "$RESULTDIR/code"/ 2>/dev/null || true
    [ -d "$SLURM_SUBMIT_DIR/src" ] && cp -r "$SLURM_SUBMIT_DIR/src" "$RESULTDIR/code"/
    [ -f "$SLURM_SUBMIT_DIR/job_bench3d.sh" ] && cp "$SLURM_SUBMIT_DIR/job_bench3d.sh" "$RESULTDIR/code"/

    cd "${SLURM_SUBMIT_DIR:-$BASE_BOX_DIR}" || true
    if [ -n "$MYWORKDIR" ] && [ "$MYWORKDIR" != "/" ] && [ "$MYWORKDIR" != "$SCRATCH" ]; then
        rm -rf "$MYWORKDIR"
    fi
    return "$exit_code"
}
trap save_results EXIT

mpirun -n "${SLURM_NTASKS:-16}" python "${CASE}_3d.py"

# ---- sweep plots from the run summaries (serial; a plotting failure must not lose the results) ----
shopt -s nullglob
plot_inputs=(${CASE}3d_* ${CASE}_3d_*)
shopt -u nullglob
if [ "${#plot_inputs[@]}" -gt 0 ]; then
    python src/plotting.py "${plot_inputs[@]}" --out "$MYWORKDIR/${CASE}3d_sweep_plots" \
        || echo "plotting.py failed -- re-run it on the saved results"
else
    echo "No result directories matching ${CASE}3d_* or ${CASE}_3d_* found for plotting.py"
fi