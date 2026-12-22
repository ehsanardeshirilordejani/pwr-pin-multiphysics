"""
Verification of the 2D axisymmetric Python FVM thermal-hydraulics solver
against COMSOL Multiphysics 6.2 FEM reference profiles (cosine power).
Run directly in Spyder or from repository root.
"""

from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import DEFAULT_GEOM, DEFAULT_COND, MeshConfig
from src.thermal_hydraulics import solve_steady_th


def compute_error_metrics(z_py, t_py, comsol_data):
    """Interpolate COMSOL profile onto Python axial centers and compute errors."""
    t_ref = np.interp(z_py, comsol_data[:, 1], comsol_data[:, 2])
    diff = t_py - t_ref
    abs_diff = np.abs(diff)
    return {
        "t_ref": t_ref,
        "diff": diff,
        "py_peak": float(np.max(t_py)),
        "comsol_peak": float(np.max(comsol_data[:, 2])),
        "max_abs_k": float(np.max(abs_diff)),
        "rmse_k": float(np.sqrt(np.mean(diff**2))),
        "max_rel_pct": float(np.max(abs_diff / t_ref) * 100.0),
        "l2_rel_pct": float(np.linalg.norm(diff) / np.linalg.norm(t_ref) * 100.0),
    }


def main():
    results_dir = REPO_ROOT / "results"
    figures_dir = REPO_ROOT / "figures"
    figures_dir.mkdir(exist_ok=True)

    # 1. Load COMSOL 6.2 Cut Line 2D reference files
    c_cl = np.loadtxt(results_dir / "comsol_out_T_centerline.txt", comments="%")
    c_fs = np.loadtxt(results_dir / "comsol_out_T_fuel_surf.txt", comments="%")
    c_co = np.loadtxt(results_dir / "comsol_out_T_clad_out.txt", comments="%")

    # 2. Baseline verification + radial mesh refinement study
    meshes = [
        ("Baseline (10x4x40)", MeshConfig(n_r_fuel=10, n_r_clad=4, n_z=40)),
        ("Refined (20x6x40)", MeshConfig(n_r_fuel=20, n_r_clad=6, n_z=40)),
        ("Fine (40x8x40)", MeshConfig(n_r_fuel=40, n_r_clad=8, n_z=40)),
    ]

    summary_rows = []
    baseline_res = None
    baseline_metrics = None

    print("=== Python FVM vs. COMSOL 6.2 FEM Verification ===")
    for label, mesh in meshes:
        res = solve_steady_th(geom=DEFAULT_GEOM, cond=DEFAULT_COND, mesh=mesh)
        m_cl = compute_error_metrics(res.z, res.t_centerline, c_cl)
        m_fs = compute_error_metrics(res.z, res.t_fuel_surf, c_fs)
        m_co = compute_error_metrics(res.z, res.t_clad_out, c_co)

        if baseline_res is None:
            baseline_res = res
            baseline_metrics = (m_cl, m_fs, m_co)

        print(f"\n[{label}]")
        for pname, m in [("T_CL", m_cl), ("T_fuel_surf", m_fs), ("T_clad_out", m_co)]:
            print(
                f"  {pname:5s} | Peak Py={m['py_peak']:7.2f} K, COMSOL={m['comsol_peak']:7.2f} K | "
                f"Max|dT|={m['max_abs_k']:6.3f} K | RMSE={m['rmse_k']:5.3f} K | "
                f"MaxRel={m['max_rel_pct']:6.4f}% | L2Rel={m['l2_rel_pct']:6.4f}%"
            )
            summary_rows.append(
                f"{label},{pname},{m['py_peak']:.4f},{m['comsol_peak']:.4f},"
                f"{m['max_abs_k']:.4f},{m['rmse_k']:.4f},{m['max_rel_pct']:.5f},{m['l2_rel_pct']:.5f}"
            )

    # 3. Save summary CSV
    csv_path = results_dir / "comsol_verification_summary.csv"
    header = "mesh_case,profile,py_peak_K,comsol_peak_K,max_abs_err_K,rmse_K,max_rel_err_pct,l2_rel_err_pct"
    csv_path.write_text(header + "\n" + "\n".join(summary_rows) + "\n", encoding="utf-8")

    # 4. Generate publication-quality two-panel verification plot (baseline mesh)
    m_cl, m_fs, m_co = baseline_metrics
    z_py = baseline_res.z

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(8.4, 6.6), dpi=160, sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.1]},
    )

    ax1.plot(c_cl[:, 1], c_cl[:, 2], color="#1f77b4", lw=2.2, label="COMSOL 6.2 — Fuel Centerline ($T_{CL}$)")
    ax1.plot(z_py, baseline_res.t_centerline, "o", color="#0b3d91", ms=4.2, mfc="none", mew=1.2, label="Python FVM — Fuel Centerline ($T_{CL}$)")

    ax1.plot(c_fs[:, 1], c_fs[:, 2], color="#ff7f0e", lw=2.2, label="COMSOL 6.2 — Fuel Surface ($T_{f,s}$)")
    ax1.plot(z_py, baseline_res.t_fuel_surf, "s", color="#b34700", ms=4.0, mfc="none", mew=1.2, label="Python FVM — Fuel Surface ($T_{f,s}$)")

    ax1.plot(c_co[:, 1], c_co[:, 2], color="#2ca02c", lw=2.2, label="COMSOL 6.2 — Clad Outer ($T_{c,o}$)")
    ax1.plot(z_py, baseline_res.t_clad_out, "^", color="#145a14", ms=4.0, mfc="none", mew=1.2, label="Python FVM — Clad Outer ($T_{c,o}$)")

    ax1.set_ylabel("Temperature [K]")
    ax1.set_title("Thermal-Hydraulics Verification: Python 2D FVM vs. COMSOL 6.2")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    ax2.axhline(0.0, color="black", lw=0.9, ls=":")
    ax2.plot(z_py, m_cl["diff"], "-o", color="#1f77b4", ms=3.5, lw=1.6, label=f"$\\Delta T_{{CL}}$ (max {m_cl['max_abs_k']:.2f} K / {m_cl['max_rel_pct']:.2f}%)")
    ax2.plot(z_py, m_fs["diff"], "-s", color="#ff7f0e", ms=3.5, lw=1.6, label=f"$\\Delta T_{{f,s}}$ (max {m_fs['max_abs_k']:.2f} K / {m_fs['max_rel_pct']:.2f}%)")
    ax2.plot(z_py, m_co["diff"], "-^", color="#2ca02c", ms=3.5, lw=1.6, label=f"$\\Delta T_{{c,o}}$ (max {m_co['max_abs_k']:.3f} K / {m_co['max_rel_pct']:.3f}%)")

    ax2.set_xlabel("Axial Elevation $z$ [m]")
    ax2.set_ylabel("$T_{\\mathrm{Python}} - T_{\\mathrm{COMSOL}}$ [K]")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    fig.tight_layout()
    fig_path = figures_dir / "verification_python_vs_comsol.png"
    fig.savefig(fig_path)
    plt.close(fig)

    print(f"\nSaved summary CSV to: {csv_path}")
    print(f"Saved figure to:      {fig_path}")


if __name__ == "__main__":
    main()