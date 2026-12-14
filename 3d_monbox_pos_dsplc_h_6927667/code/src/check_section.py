"""Standalone geometry check for profile80_3d.py (needs only numpy + matplotlib, no dolfinx).
Usage:  python check_section.py [LIP]      -> section.png"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NG, CELL, UNIT_MM = 32, 0.1, 25.0
LIP = int(sys.argv[1]) if len(sys.argv) > 1 else 1


def _quadrant_pieces(qa, qb, lip):
    skin = (qb == 15) & (qa >= 2)
    lip_ = (qb >= 16 - lip) & (qa >= 2) & (qa < 6)
    core = (qa >= 6) & (qb >= 6) & ((qa == 6) | (qb == 6) | (qa == 15) | (qb == 15))
    bore = ((qa >= 8) & (qa <= 13) & (qb >= 8) & (qb <= 13)
            & ~((qa >= 9) & (qa <= 12) & (qb >= 9) & (qb <= 12)))
    ribs = ((qa == 7) & (qb == 7)) | ((qa == 14) & (qb == 14))
    ring = np.maximum(qa, qb) == 3
    band = ((qa >= 3) & (qa <= 6) & (qb >= 3) & (qb <= 6) & (np.abs(qa - qb) <= 1))
    return skin | lip_ | core | bore | ribs | ring | band


def profile_grid(lip=LIP):
    q = np.rint(np.abs(np.arange(NG) - (NG - 1) / 2.0) - 0.5).astype(int)
    qa, qb = np.meshgrid(q, q, indexing="ij")
    return _quadrant_pieces(qa, qb, lip) | _quadrant_pieces(qb, qa, lip)


g = profile_grid()
c = CELL * UNIT_MM
yc = (np.arange(NG) + 0.5) * c - 0.5 * NG * c
A = g.sum() * c * c / 100.0
Ix = (g * ((yc[None, :] ** 2) * c * c + c ** 4 / 12.0)).sum() / 1.0e4
print(f"A = {A:.2f} cm^2 (catalogue 18.2),  Ix = {Ix:.1f} cm^4 (catalogue 132.1)")

fig, ax = plt.subplots(figsize=(6, 6))
ax.imshow(g.T, origin="lower", extent=[0, 80, 0, 80], cmap="Greys", interpolation="nearest")
ax.set_xticks(np.arange(0, 81, 10)); ax.set_yticks(np.arange(0, 81, 10))
ax.grid(True, lw=0.3)
ax.set_title(f"A = {A:.2f} cm$^2$ (18.2),  Ix = {Ix:.1f} cm$^4$ (132.1)")
ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
fig.savefig("section.png", dpi=200, bbox_inches="tight")
print("wrote section.png")