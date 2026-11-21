#!/bin/bash -l
#SBATCH --job-name=bench3d
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4000
#SBATCH --time=12:00:00
#SBATCH --output=bench_%x_%j.out
#SBATCH --error=bench_%x_%j.err

# Usage:
#   sbatch --export=ALL,CASE=cbox,SWEEP=h        job_bench3d.sh
#   sbatch --export=ALL,CASE=monolith,SWEEP=h    job_bench3d.sh
#   sbatch --export=ALL,CASE=profile80,SWEEP=h   job_bench3d.sh
#   sbatch --export=ALL,CASE=cbox,SWEEP=check    job_bench3d.sh    # 2D-equivalence test (cheap)
# CASE  = cbox | monolith | profile80
# SWEEP = check | h | p | hp
# Optional overrides (comma-separated after ALL,):
#   MATERIAL_MODEL (cbox default neo_hooke, monolith/profile80 default hartmann_neff),
#   REG_VALUE (1e-5), REG_METHODS (huhu_lulu,huhu), DEPTH, NZ, ZBC (free|plane_strain),
#   CELL_TYPE, MESHES, P_VALUES
#   profile80 only: COMPRESSION (0.25 = fraction of the 80 mm height), LIP (1|2)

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

# ---- sweep definitions: edit the values here ----
# MESHES uses the 2D definition NxxNy:
#   cbox:      Nx%10==0, Ny%5==0
#   monolith:  Nx%20==0, Ny%5==0
#   profile80: Nx==Ny==32*R (R=1,2,...), NZ defaults to 4*R
# Elements over the depth: NZ (cbox/monolith default 8). p must be >= 2.
# dofs at p=2:  cbox (NZ=8) 20x10 48k | 40x20 186k | 60x30 414k ;  monolith (NZ=8) 20x10 44k | 40x20 169k | 60x30 376k
#               profile80 (NZ=4R) 32x32 ~115k | 64x64 ~850k
# p=3 is ~3.2x larger.  profile80 64x64 needs a lot of MUMPS memory: raise --mem-per-cpu if it dies.
case "$CASE" in
  profile80) M_CHECK="32x32"; M_H="32x32,64x64"; M_P="32x32"; M_HP="32x32,64x64"
             DEF_NZ="4*R (R=Nx/32)"; DEF_DEPTH="0.4 (10 mm)" ;;
  *)         M_CHECK="20x10"; M_H="20x10,40x20,60x30"; M_P="20x10"; M_HP="20x10,40x20"
             DEF_NZ="8"; DEF_DEPTH="<2D width>" ;;
esac
case "$SWEEP" in
  check) export MESHES="${MESHES:-$M_CHECK}"; export P_VALUES="${P_VALUES:-2}";   export ZBC=plane_strain; export NZ=1 ;;
  h)     export MESHES="${MESHES:-$M_H}";     export P_VALUES="${P_VALUES:-2}" ;;
  p)     export MESHES="${MESHES:-$M_P}";     export P_VALUES="${P_VALUES:-2,3}" ;;
  hp)    export MESHES="${MESHES:-$M_HP}";    export P_VALUES="${P_VALUES:-2,3}" ;;
  *) echo "SWEEP must be check, h, p or hp (got '$SWEEP')"; exit 1 ;;
esac
echo "node: $(hostname)  kernel: $(uname -r)  glibc: $(ldd --version | head -1)"
echo "CASE=$CASE SWEEP=$SWEEP MESHES=$MESHES P_VALUES=$P_VALUES ZBC=${ZBC:-free} NZ=${NZ:-$DEF_NZ} DEPTH=${DEPTH:-$DEF_DEPTH}"
echo "MATERIAL_MODEL=${MATERIAL_MODEL:-<case default>} REG_VALUE=${REG_VALUE:-1e-5} REG_METHODS=${REG_METHODS:-huhu_lulu,huhu}"
[ "$CASE" = profile80 ] && echo "COMPRESSION=${COMPRESSION:-0.25} LIP=${LIP:-1}"

MYWORKDIR=$SCRATCH/$SLURM_JOBID
mkdir -p "$MYWORKDIR"
cp "$SLURM_SUBMIT_DIR"/*.py "$MYWORKDIR"/
cd "$MYWORKDIR"
export XDG_CACHE_HOME="$MYWORKDIR/cache"; export HOME="$MYWORKDIR"; mkdir -p "$XDG_CACHE_HOME"

RESULTDIR=$SLURM_SUBMIT_DIR/results3d_${CASE}_${SWEEP}_$SLURM_JOBID
save_results() {
    mkdir -p "$RESULTDIR"
    # cbox3d_*, monolith3d_* and profile80_3d_* (sweep_main names the folders after the case)
    cp -r ${CASE}3d_* ${CASE}_3d_* "$RESULTDIR"/ 2>/dev/null
    cd "$SLURM_SUBMIT_DIR" && rm -rf "$MYWORKDIR"
}
trap save_results EXIT

mpirun -n "$SLURM_NTASKS" python ${CASE}_3d.py