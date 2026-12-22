"""
Steady-state two-way coupled neutronics-thermal-hydraulics solver for a PWR
single fuel pin, comparing Picard (unrelaxed & fixed under-relaxation),
Aitken's Delta^2 dynamic relaxation, and Anderson Acceleration (AA).
"""

from dataclasses import dataclass
from pathlib import Path
import time
import numpy as np

try:
    from src.config import (
        PinGeometry,
        OperatingConditions,
        MeshConfig,
        DEFAULT_GEOM,
        DEFAULT_COND,
        DEFAULT_MESH,
    )
    from src.thermal_hydraulics import (
        ThermalHydraulicsResult,
        cosine_linear_power,
        solve_steady_th,
    )
    from src.neutronics import (
        TwoGroupXSModel,
        NeutronicsResult,
        DEFAULT_XS,
        solve_steady_neutronics,
    )
except ImportError:
    from config import (
        PinGeometry,
        OperatingConditions,
        MeshConfig,
        DEFAULT_GEOM,
        DEFAULT_COND,
        DEFAULT_MESH,
    )
    from thermal_hydraulics import (
        ThermalHydraulicsResult,
        cosine_linear_power,
        solve_steady_th,
    )
    from neutronics import (
        TwoGroupXSModel,
        NeutronicsResult,
        DEFAULT_XS,
        solve_steady_neutronics,
    )


@dataclass
class CoupledSteadyResult:
    """Container for coupled steady-state multiphysics solution and history."""

    method: str
    converged: bool
    iterations: int
    wall_time_s: float
    th: ThermalHydraulicsResult
    neutronics: NeutronicsResult
    power_res_history: list[float]   # ||G(q') - q'||_2 / ||G(q')||_2
    k_diff_history: list[float]      # |k_eff^(n) - k_eff^(n-1)|
    t_diff_history: list[float]      # max |T_CL^(n) - T_CL^(n-1)| [K]
    omega_history: list[float]       # Relaxation factor per step (if applicable)


def solve_coupled_steady(
    method: str = "anderson",
    geom: PinGeometry = DEFAULT_GEOM,
    cond: OperatingConditions = DEFAULT_COND,
    mesh: MeshConfig = DEFAULT_MESH,
    xs_model: TwoGroupXSModel = DEFAULT_XS,
    bc: str = "zero_flux",
    b_r_sq: float = 0.0,
    omega: float = 0.5,
    aa_depth: int = 3,
    aa_beta: float = 0.8,
    tol_q: float = 1e-7,
    tol_k: float = 1e-7,
    tol_t: float = 1e-3,
    max_iter: int = 40,
) -> CoupledSteadyResult:
    """
    Solve the coupled steady-state fixed-point problem q' = G(q') where
    G = Neutronics(TH(q')), using one of:
      - "picard"   : q^(n+1) = q^(n) + omega * (G(q^(n)) - q^(n))
      - "aitken"   : dynamic Aitken's Delta^2 under-relaxation
      - "anderson" : Type-II Anderson Acceleration of depth aa_depth
    """
    t0 = time.perf_counter()

    z_faces = np.linspace(0.0, geom.height, mesh.n_z + 1)
    dz = np.diff(z_faces)
    z = 0.5 * (z_faces[:-1] + z_faces[1:])

    # Start from standard chopped-free cosine linear heat rate
    q_cur = cosine_linear_power(z, dz, geom.height, cond.pin_power)

    power_res_hist: list[float] = []
    k_diff_hist: list[float] = []
    t_diff_hist: list[float] = []
    omega_hist: list[float] = []

    k_prev: float | None = None
    t_cl_prev: np.ndarray | None = None

    # Aitken state
    r_prev: np.ndarray | None = None
    omega_k = omega

    # Anderson state
    x_hist: list[np.ndarray] = []
    r_hist: list[np.ndarray] = []

    converged = False
    th_res = None
    n_res = None
    it = 0

    for it in range(1, max_iter + 1):
        # Evaluate coupled operator G(q_cur) = Neutronics(TH(q_cur))
        th_res = solve_steady_th(
            q_linear=q_cur,
            geom=geom,
            cond=cond,
            mesh=mesh,
            tol=1e-7,
            max_iter=60,
        )
        n_res = solve_steady_neutronics(
            t_doppler=th_res.t_doppler,
            rho_mod=th_res.rho_coolant,
            geom=geom,
            cond=cond,
            xs_model=xs_model,
            bc=bc,
            b_r_sq=b_r_sq,
            tol_k=1e-10,
            tol_f=1e-9,
        )

        g_q = n_res.q_linear
        r_vec = g_q - q_cur

        rel_q_res = float(np.linalg.norm(r_vec) / np.linalg.norm(g_q))
        dk = float("inf") if k_prev is None else abs(n_res.k_eff - k_prev)
        dt = float("inf") if t_cl_prev is None else float(np.max(np.abs(th_res.t_centerline - t_cl_prev)))

        power_res_hist.append(rel_q_res)
        k_diff_hist.append(dk)
        t_diff_hist.append(dt)

        if it > 1 and rel_q_res < tol_q and dk < tol_k and dt < tol_t:
            converged = True
            break

        if method == "picard":
            q_next = q_cur + omega * r_vec
            omega_hist.append(omega)

        elif method == "aitken":
            if r_prev is None:
                omega_k = omega
            else:
                dr = r_vec - r_prev
                denom = float(np.dot(dr, dr))
                if denom > 1e-30:
                    omega_k = -omega_k * float(np.dot(r_prev, dr)) / denom
                    omega_k = float(np.clip(omega_k, 0.1, 1.2))
            q_next = q_cur + omega_k * r_vec
            omega_hist.append(omega_k)
            r_prev = r_vec.copy()

        elif method == "anderson":
            x_hist.append(q_cur.copy())
            r_hist.append(r_vec.copy())
            if len(x_hist) > aa_depth + 1:
                x_hist.pop(0)
                r_hist.pop(0)

            m_k = len(r_hist) - 1
            if m_k == 0:
                q_next = q_cur + aa_beta * r_vec
            else:
                d_r = np.column_stack([r_hist[i + 1] - r_hist[i] for i in range(m_k)])
                d_x = np.column_stack([x_hist[i + 1] - x_hist[i] for i in range(m_k)])
                gamma, *_ = np.linalg.lstsq(d_r, r_hist[-1], rcond=None)
                q_bar = x_hist[-1] - d_x @ gamma
                r_bar = r_hist[-1] - d_r @ gamma
                q_next = q_bar + aa_beta * r_bar
            omega_hist.append(aa_beta)

        else:
            raise ValueError(f"Unknown coupling method: {method}")

        # Enforce positivity and exact total pin power conservation
        q_next = np.maximum(q_next, 1e-3)
        q_next *= cond.pin_power / float(np.sum(q_next * dz))

        q_cur = q_next
        k_prev = n_res.k_eff
        t_cl_prev = th_res.t_centerline.copy()

    elapsed = time.perf_counter() - t0
    return CoupledSteadyResult(
        method=method,
        converged=converged,
        iterations=it,
        wall_time_s=elapsed,
        th=th_res,
        neutronics=n_res,
        power_res_history=power_res_hist,
        k_diff_history=k_diff_hist,
        t_diff_history=t_diff_hist,
        omega_history=omega_hist,
    )


def export_coupled_outputs(
    benchmark_results: dict[str, CoupledSteadyResult],
    ref_result: CoupledSteadyResult,
    th_cosine: ThermalHydraulicsResult,
    repo_root: Path,
) -> None:
    """Save CSV tables and publication-quality convergence and profile figures."""
    import matplotlib.pyplot as plt

    results_dir = repo_root / "results"
    figures_dir = repo_root / "figures"
    results_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(exist_ok=True)

    # 1. Coupling methods comparison CSV (strictly no commas inside labels)
    rows = []
    for label, r in benchmark_results.items():
        rows.append(
            f"{label},{r.converged},{r.iterations},{r.wall_time_s:.3f},"
            f"{r.neutronics.k_eff:.7f},{r.neutronics.axial_offset_pct:.4f},"
            f"{r.neutronics.ppf_axial:.5f},{np.max(r.th.t_centerline):.4f},"
            f"{np.max(r.th.t_clad_out):.4f},{r.power_res_history[-1]:.3e},"
            f"{r.t_diff_history[-1]:.3e}"
        )
    header_cmp = (
        "method,converged,iterations,wall_time_s,k_eff,axial_offset_pct,"
        "ppf_axial,max_T_CL_K,max_T_clad_out_K,final_power_res,final_dT_max_K"
    )
    (results_dir / "coupling_methods_comparison.csv").write_text(
        header_cmp + "\n" + "\n".join(rows) + "\n", encoding="utf-8"
    )

    # 2. Converged coupled axial profile CSV
    th = ref_result.th
    neu = ref_result.neutronics
    header_prof = (
        "z_m,q_cosine_W_m,q_coupled_W_m,phi1_n_m2s,phi2_n_m2s,"
        "T_centerline_K,T_doppler_K,T_fuel_surf_K,T_clad_out_K,"
        "T_coolant_K,rho_coolant_kg_m3"
    )
    data_prof = np.column_stack(
        [
            th.z,
            th_cosine.q_linear,
            th.q_linear,
            neu.phi1,
            neu.phi2,
            th.t_centerline,
            th.t_doppler,
            th.t_fuel_surf,
            th.t_clad_out,
            th.t_coolant,
            th.rho_coolant,
        ]
    )
    np.savetxt(
        results_dir / "coupled_steady_profile.csv",
        data_prof,
        delimiter=",",
        header=header_prof,
        comments="",
        fmt="%.6e",
    )

    # 3. Figure 1: Convergence acceleration comparison
    fig, ax = plt.subplots(figsize=(8.4, 5.0), dpi=160)
    styles = [
        ("Picard (omega=1.0)", "--", "o", "#d62728"),
        ("Picard (omega=0.6)", "-.", "s", "#ff7f0e"),
        ("Picard (omega=0.5)", "-", "^", "#9467bd"),
        ("Aitken Delta^2", "-", "D", "#1f77b4"),
        ("Anderson AA(m=3)", "-", "v", "#2ca02c"),
    ]
    for label, ls, mk, color in styles:
        r = benchmark_results[label]
        iters = np.arange(1, len(r.power_res_history) + 1)
        tag = f"{label} ({r.iterations} it)" if r.converged else f"{label} (oscillates)"
        ax.semilogy(iters, r.power_res_history, linestyle=ls, marker=mk, ms=4.5, lw=1.9, color=color, label=tag)

    ax.axhline(1e-7, color="black", ls=":", lw=1.1, label="Convergence tolerance ($10^{-7}$)")
    ax.set_xlabel("Coupling Iteration")
    ax.set_ylabel(r"Relative Power Residual $\|G(q') - q'\|_2 / \|G(q')\|_2$")
    ax.set_title("Steady-State Neutronics–TH Coupling Convergence Comparison")
    ax.set_xlim(1, 35)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="best", fontsize=8.5, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(figures_dir / "coupling_convergence_comparison.png")
    plt.close(fig)

    # 4. Figure 2: Uncoupled Cosine vs. Coupled Steady-State profiles
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.7), dpi=160)

    ax1.plot(
        th_cosine.z, th_cosine.q_linear / 1e3, "--", color="#555555", lw=1.9,
        label=f"Uncoupled Cosine (PPF = {np.max(th_cosine.q_linear)/(DEFAULT_COND.pin_power/DEFAULT_GEOM.height):.3f})",
    )
    ax1.plot(
        th.z, th.q_linear / 1e3, "-", color="#1f77b4", lw=2.3,
        label=f"Coupled Steady-State (AO = {neu.axial_offset_pct:+.2f}%, PPF = {neu.ppf_axial:.3f})",
    )
    ax1.set_xlabel("Axial Elevation $z$ [m]")
    ax1.set_ylabel("Linear Heat Rate $q'(z)$ [kW/m]")
    ax1.set_title("Axial Power Distribution: Cosine vs. Coupled")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower center", fontsize=8.2, framealpha=0.92)

    ax2.plot(th_cosine.z, th_cosine.t_centerline, "--", color="#1f77b4", lw=1.6, alpha=0.75, label=f"Cosine $T_{{CL}}$ (max {np.max(th_cosine.t_centerline):.1f} K)")
    ax2.plot(th.z, th.t_centerline, "-", color="#1f77b4", lw=2.3, label=f"Coupled $T_{{CL}}$ (max {np.max(th.t_centerline):.1f} K)")
    ax2.plot(th_cosine.z, th_cosine.t_fuel_surf, "--", color="#ff7f0e", lw=1.5, alpha=0.75, label="Cosine $T_{f,s}$")
    ax2.plot(th.z, th.t_fuel_surf, "-", color="#ff7f0e", lw=2.1, label="Coupled $T_{f,s}$")
    ax2.plot(th.z, th.t_clad_out, "-", color="#2ca02c", lw=1.9, label=f"Coupled $T_{{c,o}}$ (max {np.max(th.t_clad_out):.1f} K)")
    ax2.plot(th.z, th.t_coolant, "-", color="#d62728", lw=1.9, label=f"Coupled $T_b$ (out {th.t_coolant_out:.1f} K)")
    ax2.axhline(th.t_sat, color="gray", ls=":", lw=1.1, label=f"$T_{{sat}}$ = {th.t_sat:.1f} K")

    ax2.set_xlabel("Axial Elevation $z$ [m]")
    ax2.set_ylabel("Temperature [K]")
    ax2.set_title("Axial Temperatures: Cosine vs. Coupled")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(figures_dir / "coupled_steady_results.png")
    plt.close(fig)


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parent.parent

    # Baseline uncoupled cosine TH solution for side-by-side comparison
    th_cos = solve_steady_th()

    schemes = [
        ("Picard (omega=1.0)", dict(method="picard", omega=1.0, max_iter=35)),
        ("Picard (omega=0.6)", dict(method="picard", omega=0.6, max_iter=40)),
        ("Picard (omega=0.5)", dict(method="picard", omega=0.5, max_iter=40)),
        ("Aitken Delta^2",     dict(method="aitken", omega=0.5, max_iter=40)),
        ("Anderson AA(m=3)",   dict(method="anderson", aa_depth=3, aa_beta=0.8, max_iter=40)),
    ]

    print("=== Steady-State Coupled Neutronics–TH Benchmark (Zero-Flux BC) ===")
    results_map: dict[str, CoupledSteadyResult] = {}
    for label, kwargs in schemes:
        res = solve_coupled_steady(**kwargs)
        results_map[label] = res
        status = "CONVERGED" if res.converged else "OSCILLATED"
        print(
            f"  {label:18s} | {status:10s} | it={res.iterations:2d} | t={res.wall_time_s:5.2f} s | "
            f"k_eff={res.neutronics.k_eff:.7f} | AO={res.neutronics.axial_offset_pct:+6.2f}% | "
            f"PPF={res.neutronics.ppf_axial:.4f} | max T_CL={np.max(res.th.t_centerline):7.2f} K | "
            f"res={res.power_res_history[-1]:.2e}"
        )

    ref = results_map["Anderson AA(m=3)"]
    export_coupled_outputs(results_map, ref, th_cos, repo_root)

    print("\n=== Physics Summary: Uncoupled Cosine vs. Fully Coupled Steady-State ===")
    print(f"  k_eff (coupled):         {ref.neutronics.k_eff:.7f}")
    print(f"  Axial Offset (AO):       0.00% -> {ref.neutronics.axial_offset_pct:+.2f}%")
    print(f"  Axial Peaking (PPF):     {np.max(th_cos.q_linear)/(DEFAULT_COND.pin_power/DEFAULT_GEOM.height):.4f} -> {ref.neutronics.ppf_axial:.4f}")
    print(f"  Max Fuel Centerline T:   {np.max(th_cos.t_centerline):.2f} K -> {np.max(ref.th.t_centerline):.2f} K (at z = {ref.th.z[np.argmax(ref.th.t_centerline)]:.2f} m)")
    print(f"  Max Clad Outer T:        {np.max(th_cos.t_clad_out):.2f} K -> {np.max(ref.th.t_clad_out):.2f} K (T_sat = {ref.th.t_sat:.2f} K)")
    print(f"  Coolant Exit T:          {th_cos.t_coolant_out:.2f} K -> {ref.th.t_coolant_out:.2f} K")
    print("\nSaved CSVs to results/ and figures to figures/coupling_convergence_comparison.png & coupled_steady_results.png")