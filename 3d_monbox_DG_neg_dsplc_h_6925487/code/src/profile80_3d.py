"""
3D "profile80": Bosch 80x80 L aluminium profile (cross-section voxelised on a 2.5 mm grid),
all hollow parts (4 core bores, 4 T-slot cavities + openings, centre bore) filled with
third medium, extruded in z and compressed between two platens (monolithic approach, same
energy / regularisation / load-stepping chain as monolith_3d.py).

Units: 1 length unit = 25 mm  ->  80 mm = 3.2, one grid cell (2.5 mm) = 0.1, i.e. the same
wall thickness / third-medium scaling as the 2D monolith (walls = 0.1).

Load case (in-plane crush test of a short profile piece)
  * bottom face y = 0   : u_y = 0 (platen)
  * top face    y = 3.2 : u_y = prescribed (platen, frictionless in x/z)
  * edge (0,0,z)        : all components fixed (removes x- and z-rigid motion)
  * ZBC=plane_strain (+ NZ=1) additionally sets u_z = 0 on the z-faces (extruded 2D check)

Environment variables (besides those of driver3d.py)
    COMPRESSION  0.25    target = -COMPRESSION * height   (fraction of the 80 mm height)
    DEPTH        0.4     extrusion length in units (0.4 = 10 mm)
    NZ           4*R     elements along z  (R = Nx/32)
    LIP          1       slot-lip thickness in cells (1 = 2.5 mm, 2 = 5 mm ~ drawing's 6 mm)
    MESHES       32x32   must be 32*R x 32*R  (R = 1, 2, ...)
    MATERIAL_MODEL hartmann_neff
"""
import os

import numpy as np
from mpi4py import MPI

from dolfinx import default_scalar_type
from dolfinx.io import VTXWriter, XDMFFile
from dolfinx.mesh import compute_midpoints, locate_entities_boundary, meshtags
from dolfinx.fem import (Constant, Function, dirichletbc, functionspace,
                         locate_dofs_topological, assemble_scalar, form)
from ufl import Measure, TestFunction, derivative

from methods import make_material, huhu_lulu_regularization, huhu_regularization
from functional_3d import kinematics_3d, psi_3d, psi_2_3d
from driver3d import (make_box_mesh, dofs_on_edges, z_support_bcs,
                      solve_with_load_stepping, sweep_main)

MATERIAL_MODEL = os.environ.get("MATERIAL_MODEL", "hartmann_neff")
CELL_TYPE = os.environ.get("CELL_TYPE", "hexahedron")
ZBC = os.environ.get("ZBC", "free")
WRITE_EVERY = int(os.environ.get("WRITE_EVERY", "10"))
LIP = int(os.environ.get("LIP", "1"))

UNIT_MM = 25.0                       # 1 length unit = 25 mm
NG = 32                              # grid cells per side (2.5 mm each)
CELL = 0.1                           # grid cell size [units]
L = NG * CELL                        # 3.2 units = 80 mm
DEPTH = float(os.environ.get("DEPTH", "0.4"))
COMPRESSION = float(os.environ.get("COMPRESSION", "0.25"))

# model parameters (as in monolith_3d.py)
MU, K, GAMMA = 10.0, 20.0, 1.0e-7
TARGET = -COMPRESSION * L
PRM = dict(Nsteps=100, Nsteps_min=10, Nsteps_max=800, crit=0.75 * TARGET, inc=1.5, inc_late=1.1,
           dec=0.5, max_attempts=10,
           max_it=int(os.environ.get("NEWTON_MAXIT", "15")),
           atol=float(os.environ.get("NEWTON_ATOL", "1e-12")),
           rtol=float(os.environ.get("NEWTON_RTOL", "1e-9")),
           stol=float(os.environ.get("NEWTON_STOL", "1e-10")),
           linesearch="bt")


# ----------------------------------------------------------------------------
# cross-section of the Bosch 80x80 L, voxelised (True = aluminium, False = void)
# ----------------------------------------------------------------------------
def _quadrant_pieces(qa, qb, lip):
    """One half of the symmetric pieces. qa, qb = cell distance from the centre lines
    (0 ... 15, cell k covers 2.5k ... 2.5(k+1) mm from the centre)."""
    skin = (qb == 15) & (qa >= 2)                                   # outer wall, slot opening |a|<5
    lip_ = (qb >= 16 - lip) & (qa >= 2) & (qa < 6)                  # slot lips
    core = (qa >= 6) & (qb >= 6) & ((qa == 6) | (qb == 6) | (qa == 15) | (qb == 15))  # corner tube
    bore = ((qa >= 8) & (qa <= 13) & (qb >= 8) & (qb <= 13)
            & ~((qa >= 9) & (qa <= 12) & (qb >= 9) & (qb <= 12)))   # tube around the 10 mm bore
    ribs = ((qa == 7) & (qb == 7)) | ((qa == 14) & (qb == 14))      # bore tube <-> core tube
    ring = np.maximum(qa, qb) == 3                                  # centre tube (void |a|,|b|<7.5)
    band = ((qa >= 3) & (qa <= 6) & (qb >= 3) & (qb <= 6) & (np.abs(qa - qb) <= 1))  # diagonal web
    return skin | lip_ | core | bore | ribs | ring | band


def profile_grid(lip=LIP):
    i = np.arange(NG)
    q = np.abs(i - (NG - 1) / 2.0) - 0.5                            # 15 ... 0 ... 15
    q = np.rint(q).astype(int)
    qa, qb = np.meshgrid(q, q, indexing="ij")                       # [ix, iy]
    return _quadrant_pieces(qa, qb, lip) | _quadrant_pieces(qb, qa, lip)


def section_properties(grid):
    c = CELL * UNIT_MM                                              # 2.5 mm
    xc = (np.arange(NG) + 0.5) * c - 0.5 * NG * c
    dA = c * c
    A = grid.sum() * dA
    Ix = (grid * ((xc[None, :] ** 2) * dA + c ** 4 / 12.0)).sum()   # about x-axis (uses y)
    return A / 100.0, Ix / 1.0e4                                    # cm^2, cm^4


def run_case(Nx, Ny, fe_degree, reg_method, k_reg, out_dir, emit, verbose=False):
    comm = MPI.COMM_WORLD
    t_start = MPI.Wtime()
    if fe_degree < 2:
        raise ValueError("Hessian regularisation needs p >= 2")
    if Nx != Ny or Nx % NG:
        raise ValueError("profile80 needs Nx == Ny == 32*R (R = 1, 2, ...) so that the 2.5 mm "
                         "grid coincides with mesh lines")
    R = Nx // NG
    NZ = int(os.environ.get("NZ", str(4 * R)))

    grid = profile_grid()
    A_cm2, Ix_cm4 = section_properties(grid)
    emit(f"voxel section: A = {A_cm2:.2f} cm^2 (catalogue 18.2), Ix = {Ix_cm4:.1f} cm^4 "
         f"(catalogue 132.1)")

    mesh0 = make_box_mesh(comm, L, L, DEPTH, Nx, Ny, NZ, CELL_TYPE)
    tdim = mesh0.topology.dim
    fdim = tdim - 1
    mesh0.topology.create_connectivity(fdim, tdim)
    num_local_cells = mesh0.topology.index_map(tdim).size_local
    h = comm.allreduce(float(np.min(mesh0.h(tdim, np.arange(num_local_cells)))), op=MPI.MIN)

    Vu = functionspace(mesh0, ("Lagrange", fe_degree, (mesh0.geometry.dim,)))
    v = TestFunction(Vu)
    u = Function(Vu, name="displacement")

    # ---- material tagging: 1 = aluminium, 3 = third medium (voids) ----
    imap = mesh0.topology.index_map(tdim)
    mid = compute_midpoints(mesh0, tdim, np.arange(imap.size_local + imap.num_ghosts, dtype=np.int32))
    ix = np.clip(np.floor(mid[:, 0] / CELL).astype(int), 0, NG - 1)
    iy = np.clip(np.floor(mid[:, 1] / CELL).astype(int), 0, NG - 1)
    marker = np.where(grid[ix, iy], 1, 3).astype(np.int32)
    material_tags = meshtags(mesh0, tdim, np.arange(num_local_cells, dtype=np.int32),
                             marker[:num_local_cells])

    metadata = {"quadrature_degree": 2 * fe_degree + 2}
    dx = Measure("dx", domain=mesh0, subdomain_data=material_tags, metadata=metadata)

    # ---- boundary conditions ----
    corner_edge = lambda x: np.isclose(x[0], 0.0) & np.isclose(x[1], 0.0)
    bcl = dirichletbc(np.zeros(3, dtype=default_scalar_type),
                      dofs_on_edges(mesh0, Vu, corner_edge), Vu)

    bottom = locate_entities_boundary(mesh0, fdim, lambda x: np.isclose(x[1], 0.0))
    top = locate_entities_boundary(mesh0, fdim, lambda x: np.isclose(x[1], L))
    zero = Constant(mesh0, default_scalar_type(0.0))
    disp = Constant(mesh0, default_scalar_type(0.0))
    bcb = dirichletbc(zero, locate_dofs_topological(Vu.sub(1), fdim, bottom), Vu.sub(1))
    bct = dirichletbc(disp, locate_dofs_topological(Vu.sub(1), fdim, top), Vu.sub(1))
    bcs = [bcl, bcb, bct] + z_support_bcs(mesh0, Vu, DEPTH, ZBC)

    # ---- energy ----
    mat = make_material(MU, K, MATERIAL_MODEL)
    kin = kinematics_3d(u)
    Pi_body = psi_3d(mat, kin) * dx(1)
    Pi_m = GAMMA * psi_2_3d(mat, kin) * dx(3)
    k = default_scalar_type(k_reg)
    R_reg = (huhu_lulu_regularization(u, v, dx, k, k, 3) if reg_method == "huhu_lulu"
             else huhu_regularization(u, v, dx, k, 3))
    Lform = derivative(Pi_body + Pi_m, u, v) + R_reg

    dof_count = Vu.dofmap.index_map.size_global * Vu.dofmap.index_map_bs
    num_cells = mesh0.topology.index_map(tdim).size_global
    emit(f"--- profile80 p={fe_degree}, {Nx}x{Ny}x{NZ} {CELL_TYPE}, {num_cells} cells, {dof_count} dofs, "
         f"{reg_method} k={k_reg:.1e}, {MATERIAL_MODEL}, ZBC={ZBC}, depth={DEPTH:g}, "
         f"target={TARGET:g} ---")
    time_setup = MPI.Wtime() - t_start

    try:                                   # material map for ParaView (cell tags 1 / 3)
        with XDMFFile(comm, os.path.join(out_dir, "material_tags.xdmf"), "w") as xdmf:
            xdmf.write_mesh(mesh0)
            mesh0.topology.create_connectivity(fdim, tdim)
            xdmf.write_meshtags(material_tags, mesh0.geometry)
    except Exception as e:
        emit(f"[material tag output skipped: {e}]")

    writer = VTXWriter(comm, os.path.join(out_dir, "results_u.bp"), [u], engine="BP4")
    try:
        writer.write(0.0)
        stats = solve_with_load_stepping(
            Lform, u, bcs, disp, TARGET, PRM, emit=emit, verbose=verbose,
            on_step=lambda n, d: writer.write(float(n)) if n % WRITE_EVERY == 0 else None)
        writer.write(float(stats["load_steps"]) + 0.5)       # final state
    finally:
        writer.close()

    potential = comm.allreduce(assemble_scalar(form(Pi_body + Pi_m)), op=MPI.SUM)
    steps = stats["load_steps"]
    return {
        "fe_degree": fe_degree, "Nx": Nx, "Ny": Ny, "Nz": NZ, "mesh_h": h,
        "dof": int(dof_count), "num_cells": int(num_cells),
        "final_displacement": stats["current"], "n_steps": steps, "potential": potential,
        "time_total": comm.allreduce(MPI.Wtime() - t_start, op=MPI.MAX),
        "time_setup": comm.allreduce(time_setup, op=MPI.MAX),
        "time_snes": comm.allreduce(stats["time_snes"], op=MPI.MAX),
        "newton_iterations": stats["newton_iterations"],
        "avg_newton_per_step": stats["newton_iterations"] / steps if steps else 0.0,
        "failed_attempts": stats["failed_attempts"],
        "successful_attempts": stats["successful_attempts"],
        "disp_pct": stats["current"] / TARGET * 100.0,
        "u": u, "Vu": Vu, "mesh": mesh0, "material_tags": material_tags,
    }


if __name__ == "__main__":
    if int(os.environ.get("SHOW_SECTION", "0")):          # quick look at the voxel section
        g = profile_grid()
        print("\n".join("".join("#" if g[i, j] else "." for i in range(NG)) for j in range(NG - 1, -1, -1)))
        print("A = %.2f cm^2, Ix = %.1f cm^4" % section_properties(g))
    else:
        sweep_main("profile80_3d", run_case, default_meshes="32x32")
