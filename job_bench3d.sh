#!/bin/bash -l
#SBATCH --job-name=bench3d
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4000
#SBATCH --time=24:00:00
#SBATCH --output=bench_%x_%j.out
#SBATCH --error=bench_%x_%j.err

# (usage comments unchanged -- see your original)
#   New optional overrides:  MOD_SCALES (e.g. 0.1,1,10: multipliers of mu and K; one result folder
#   per scale),  REG_FOLLOWS_MODULUS (1: regularisation k scales with the modulus, default 0)
#   e.g.  sbatch --export=ALL,CASE=cbox,SWEEP=h,MOD_SCALES=0.1,1,10  job_bench3d.sh
#   Every run writes run_summary.json; after the sweep plotting.py builds the sweep plots
#   (<CASE>3d_sweep_plots/) from them.  Re-plot later with:  python plotting.py results3d_<...>

. /etc/profile.d/module.sh
module purge
module load anaconda/2023.07-1
eval "$(conda shell.bash hook)"
conda activate $WORK/envs/fenicsx

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg

case "$CASE" in
  cbox|monolith|profile80) ;;
  *) echo "CASE must be cbox, monolith or profile80 (got '$CASE')"; exit 1 ;;
esac

case "$CASE" in
  *)         M_CHECK="20x10"; M_H="20x10,40x20,60x30"; M_P="20x10"; M_HP="20x10,40x20"
             DEF_NZ="8"; DEF_DEPTH="<2D width>" ;;
esac
case "$SWEEP" in
  check) export MESHES="${MESHES:-$M_CHECK}"; export P_VALUES="${P_VALUES:-2}";   export ZBC=plane_strain; export NZ=1 ;;
  h)     export MESHES="${MESHES:-$M_H}";     export P_VALUES="${P_VALUES:-2}" ;;
  p)     export MESHES="${MESHES:-$M_P}";     export P_VALUES="${P_VALUES:-2,3,4,5,6}" ;;
  hp)    export MESHES="${MESHES:-$M_HP}";    export P_VALUES="${P_VALUES:-2,3,4}" ;;
  *) echo "SWEEP must be check, h, p or hp (got '$SWEEP')"; exit 1 ;;
esac
echo "node: $(hostname)  kernel: $(uname -r)  glibc: $(ldd --version | head -1)"
echo "CASE=$CASE SWEEP=$SWEEP MESHES=$MESHES P_VALUES=$P_VALUES ZBC=${ZBC:-free} NZ=${NZ:-$DEF_NZ} DEPTH=${DEPTH:-$DEF_DEPTH}"
echo "MOD_SCALES=${MOD_SCALES:-1} REG_FOLLOWS_MODULUS=${REG_FOLLOWS_MODULUS:-0}"
echo "MATERIAL_MODEL=${MATERIAL_MODEL:-<case default>} REG_VALUE=${REG_VALUE:-1e-10} REG_METHODS=${REG_METHODS:-huhu_lulu,huhu}"
[ "$CASE" = profile80 ] && echo "COMPRESSION=${COMPRESSION:-0.25} LIP=${LIP:-1}"

MYWORKDIR=$SCRATCH/$SLURM_JOBID
mkdir -p "$MYWORKDIR"
cp "$SLURM_SUBMIT_DIR"/*.py "$MYWORKDIR"/
cd "$MYWORKDIR"
export XDG_CACHE_HOME="$MYWORKDIR/cache"; export HOME="$MYWORKDIR"; mkdir -p "$XDG_CACHE_HOME"

RESULTDIR=$SLURM_SUBMIT_DIR/results3d_${CASE}_${SWEEP}_$SLURM_JOBID
save_results() {
    mkdir -p "$RESULTDIR"
    cp -r ${CASE}3d_* ${CASE}_3d_* "$RESULTDIR"/ 2>/dev/null
    cd "$SLURM_SUBMIT_DIR" && rm -rf "$MYWORKDIR"
}
trap save_results EXIT

mpirun -n "$SLURM_NTASKS" python ${CASE}_3d.py

# ---- sweep plots from the run summaries (serial; a plotting failure must not lose the results) ----
python plotting.py ${CASE}3d_* ${CASE}_3d_* --out "$MYWORKDIR/${CASE}3d_sweep_plots" \
    || echo "plotting.py failed -- re-run it on the saved results"
