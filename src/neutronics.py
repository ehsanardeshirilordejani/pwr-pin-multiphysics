"""
1D axial two-group neutron diffusion eigenvalue solver (FVM + Wielandt shift)
with Doppler (sqrt(T_f)) and moderator density (rho_m) cross-section feedback
for a Westinghouse 17x17 PWR fuel pin (all quantities in SI units).
"""

from dataclasses import dataclass
from pathlib import Path
import math
import numpy as np
from scipy.sparse import diags, bmat, csc_matrix
from scipy.sparse.linalg import spsolve

try:
    from src.config import PinGeometry, OperatingConditions, DEFAULT_GEOM, DEFAULT_COND
except ImportError:
    from config import PinGeometry, OperatingConditions, DEFAULT_GEOM, DEFAULT_COND


@dataclass(frozen=True)
class TwoGroupXSModel:
    """
    Reference 2-group homogenized PWR fuel-pin cross sections at HFP
    (representative fresh ~3.1% UO2 with ~1000 ppm soluble boron, SI units).
    Standard cm-based equivalents are noted in comments.
    """

    # Reference thermal-hydraulic state
    t_doppler_ref: float = 1000.0   # [K]
    rho_mod_ref: float = 700.0      # [kg/m^3]

    # Reference 2-group constants [m] and [1/m]
    d1_ref: float = 0.0145          # 1.45 cm
    d2_ref: float = 0.0038          # 0.38 cm
    sa1_ref: float = 0.96           # 0.0096 cm^-1
    s12_ref: float = 1.80           # 0.0180 cm^-1
    sa2_ref: float = 9.20           # 0.0920 cm^-1 (includes soluble boron)
    nsf1_ref: float = 0.56          # 0.0056 cm^-1
    nsf2_ref: float = 11.40         # 0.1140 cm^-1

    # Doppler feedback coefficient on fast absorption [K^-0.5]
    c_sa1_doppler: float = 0.0052

    # Relative moderator-density feedback slopes (dimensionless, vs (rho-rho_ref)/rho_ref)
    c_d1_rho: float = -0.65
    c_d2_rho: float = -0.85
    c_s12_rho: float = 0.95
    c_sa1_rho: float = -0.05
    c_sa2_rho: float = 0.18
    c_nsf1_rho: float = -0.02
    c_nsf2_rho: float = 0.04

    # Energy per fission neutron (kappa / nu) for physical flux scaling [J/neutron]
    kappa_over_nu: float = 3.20435e-11 / 2.43

    def evaluate(self, t_doppler, rho_mod) -> dict[str, np.ndarray]:
        """Evaluate 2-group cross sections at local (t_doppler [K], rho_mod [kg/m^3])."""
        t_arr = np.asarray(t_doppler, dtype=float)
        r_arr = np.asarray(rho_mod, dtype=float)
        if np.any(t_arr <= 0.0) or np.any(r_arr <= 0.0):
            raise ValueError("t_doppler and rho_mod must be strictly positive.")

        d_sqrt_t = np.sqrt(t_arr) - math.sqrt(self.t_doppler_ref)
        rel_rho = (r_arr - self.rho_mod_ref) / self.rho_mod_ref

        return {
            "D1": self.d1_ref * (1.0 + self.c_d1_rho * rel_rho),
            "D2": self.d2_ref * (1.0 + self.c_d2_rho * rel_rho),
            "Sa1": self.sa1_ref * (1.0 + self.c_sa1_doppler * d_sqrt_t + self.c_sa1_rho * rel_rho),
            "S12": self.s12_ref * (1.0 + self.c_s12_rho * rel_rho),
            "Sa2": self.sa2_ref * (1.0 + self.c_sa2_rho * rel_rho),
            "nSf1": self.nsf1_ref * (1.0 + self.c_nsf1_rho * rel_rho),
            "nSf2": self.nsf2_ref * (1.0 + self.c_nsf2_rho * rel_rho),
        }


@dataclass
class NeutronicsResult:
    """Container for 1D axial 2-group diffusion eigenvalue solution."""

    z: np.ndarray            # Axial cell centers [m]
    dz: np.ndarray           # Axial cell heights [m]
    k_eff: float             # Effective multiplication factor [-]
    phi1: np.ndarray         # Fast scalar flux [n/(m^2*s)]
    phi2: np.ndarray         # Thermal scalar flux [n/(m^2*s)]
    q_linear: np.ndarray     # Linear heat generation rate [W/m]
    axial_offset_pct: float  # (P_top - P_bot) / (P_top + P_bot) * 100 [%]
    ppf_axial: float         # Axial power peaking factor: max(q') / mean(q') [-]
    iterations: int          # Eigenvalue iterations performed
    bc: str                  # Axial boundary condition used


DEFAULT_XS = TwoGroupXSModel()


def analytical_homogeneous_2g(
    t_doppler: float,
    rho_mod: float,
    height: float = DEFAULT_GEOM.height,
    b_r_sq: float = 0.0,
    xs_model: TwoGroupXSModel = DEFAULT_XS,
) -> tuple[float, float]:
    """
    Exact analytical k_eff and fast-to-thermal flux ratio (phi1/phi2)
    for a homogeneous 1D slab of height H with zero-flux BCs.
    """
    xs = xs_model.evaluate(t_doppler, rho_mod)
    b_sq = (math.pi / height) ** 2 + b_r_sq
    sr1 = float(xs["Sa1"] + xs["S12"] + xs["D1"] * b_sq)
    sa2 = float(xs["Sa2"] + xs["D2"] * b_sq)
    k_exact = float(xs["nSf1"]) / sr1 + (float(xs["S12"]) / sr1) * (float(xs["nSf2"]) / sa2)
    flux_ratio = sa2 / float(xs["S12"])
    return k_exact, flux_ratio


def compute_feedback_coefficients(
    t_doppler: float = DEFAULT_XS.t_doppler_ref,
    rho_mod: float = DEFAULT_XS.rho_mod_ref,
    height: float = DEFAULT_GEOM.height,
    b_r_sq: float = 0.0,
    xs_model: TwoGroupXSModel = DEFAULT_XS,
) -> dict[str, float]:
    """Compute analytical Doppler [pcm/K] and moderator density [pcm/(kg/m^3)] coefficients."""
    k0, _ = analytical_homogeneous_2g(t_doppler, rho_mod, height, b_r_sq, xs_model)
    k_tp, _ = analytical_homogeneous_2g(t_doppler + 1.0, rho_mod, height, b_r_sq, xs_model)
    k_tm, _ = analytical_homogeneous_2g(t_doppler - 1.0, rho_mod, height, b_r_sq, xs_model)
    alpha_doppler = (k_tp - k_tm) / (2.0 * k0**2) * 1e5

    k_rp, _ = analytical_homogeneous_2g(t_doppler, rho_mod + 1.0, height, b_r_sq, xs_model)
    k_rm, _ = analytical_homogeneous_2g(t_doppler, rho_mod - 1.0, height, b_r_sq, xs_model)
    alpha_rho = (k_rp - k_rm) / (2.0 * k0**2) * 1e5

    return {
        "k_ref": k0,
        "alpha_doppler_pcm_K": alpha_doppler,
        "alpha_rho_pcm_kg_m3": alpha_rho,
    }


def _build_1g_diffusion_matrix(
    d_arr: np.ndarray,
    sig_rem: np.ndarray,
    dz: np.ndarray,
    bc: str = "zero_flux",
) -> csc_matrix:
    """Assemble 1D FVM tridiagonal diffusion-removal matrix with harmonic face D."""
    n_z = len(dz)
    main = sig_rem * dz.copy()
    upper = np.zeros(n_z - 1)
    lower = np.zeros(n_z - 1)

    for j in range(n_z - 1):
        g = 1.0 / (0.5 * dz[j] / d_arr[j] + 0.5 * dz[j + 1] / d_arr[j + 1])
        main[j] += g
        main[j + 1] += g
        upper[j] -= g
        lower[j] -= g

    if bc == "zero_flux":
        main[0] += 2.0 * d_arr[0] / dz[0]
        main[-1] += 2.0 * d_arr[-1] / dz[-1]
    elif bc == "vacuum":
        # Marshak vacuum BC: J_out = 0.5 * phi_boundary
        main[0] += 1.0 / (2.0 + 0.5 * dz[0] / d_arr[0])
        main[-1] += 1.0 / (2.0 + 0.5 * dz[-1] / d_arr[-1])
    elif bc == "reflective":
        pass
    else:
        raise ValueError(f"Unsupported boundary condition: {bc}")

    return diags([lower, main, upper], [-1, 0, 1], format="csc")


def solve_steady_neutronics(
    t_doppler: np.ndarray,
    rho_mod: np.ndarray,
    geom: PinGeometry = DEFAULT_GEOM,
    cond: OperatingConditions = DEFAULT_COND,
    xs_model: TwoGroupXSModel = DEFAULT_XS,
    bc: str = "zero_flux",
    b_r_sq: float = 0.0,
    tol_k: float = 1e-10,
    tol_f: float = 1e-9,
    max_iter: int = 300,
    wielandt_shift: float = 0.015,
) -> NeutronicsResult:
    """
    Solve the 1D axial 2-group neutron diffusion eigenvalue problem M*phi = (1/k)*F*phi
    using 3 unshifted power iterations followed by Wielandt-shifted inverse iteration.
    """
    t_arr = np.asarray(t_doppler, dtype=float)
    r_arr = np.asarray(rho_mod, dtype=float)
    if t_arr.shape != r_arr.shape or t_arr.ndim != 1:
        raise ValueError("t_doppler and rho_mod must be 1D arrays of equal length.")

    n_z = len(t_arr)
    z_faces = np.linspace(0.0, geom.height, n_z + 1)
    dz = np.diff(z_faces)
    z = 0.5 * (z_faces[:-1] + z_faces[1:])

    xs = xs_model.evaluate(t_arr, r_arr)

    a1 = _build_1g_diffusion_matrix(
        xs["D1"], xs["Sa1"] + xs["S12"] + xs["D1"] * b_r_sq, dz, bc=bc
    )
    a2 = _build_1g_diffusion_matrix(
        xs["D2"], xs["Sa2"] + xs["D2"] * b_r_sq, dz, bc=bc
    )
    z0 = csc_matrix((n_z, n_z))

    m_mat = bmat([[a1, z0], [-diags(xs["S12"] * dz, 0), a2]], format="csc")
    f_mat = bmat(
        [[diags(xs["nSf1"] * dz, 0), diags(xs["nSf2"] * dz, 0)], [z0, z0]],
        format="csc",
    )

    # Flat initial guess (unbiased start for rigorous convergence check)
    phi = np.concatenate([np.ones(n_z), 0.2 * np.ones(n_z)])
    fiss_vec = f_mat @ phi
    fiss_vec /= np.sum(fiss_vec[:n_z])
    k_eff = 1.0
    it = 0

    for it in range(1, max_iter + 1):
        if it <= 3 or wielandt_shift <= 0.0:
            phi_new = spsolve(m_mat, fiss_vec / k_eff)
            fiss_new = f_mat @ phi_new
            k_new = float(k_eff * np.sum(fiss_new[:n_z]))
        else:
            k_s = k_eff + wielandt_shift
            rhs = (1.0 / k_eff - 1.0 / k_s) * fiss_vec
            phi_new = spsolve(m_mat - (1.0 / k_s) * f_mat, rhs)
            fiss_new = f_mat @ phi_new
            ratio = float(np.sum(fiss_vec[:n_z]) / np.sum(fiss_new[:n_z]))
            k_new = 1.0 / ((1.0 / k_s) + (1.0 / k_eff - 1.0 / k_s) * ratio)

        if np.sum(fiss_new[:n_z]) < 0.0:
            phi_new = -phi_new
            fiss_new = -fiss_new

        norm = float(np.sum(fiss_new[:n_z]))
        phi_new /= norm
        fiss_new /= norm

        dk = abs(k_new - k_eff)
        df = float(np.max(np.abs(fiss_new[:n_z] - fiss_vec[:n_z])) / np.max(np.abs(fiss_new[:n_z])))

        k_eff = k_new
        phi = phi_new
        fiss_vec = fiss_new

        if dk < tol_k and df < tol_f:
            break

    # Scale flux and linear power to total nominal pin power
    fiss_rate_slice = fiss_vec[:n_z]  # normalized so sum == 1
    q_linear = fiss_rate_slice * cond.pin_power / dz

    a_cell = geom.pitch**2
    flux_scale = cond.pin_power / (a_cell * xs_model.kappa_over_nu)
    phi1 = phi[:n_z] * flux_scale
    phi2 = phi[n_z:] * flux_scale

    # Axial Offset & Axial Peaking Factor (exact split at z = H/2)
    p_slice = q_linear * dz
    p_bot = float(np.sum(p_slice[z < 0.5 * geom.height]))
    p_top = float(np.sum(p_slice[z >= 0.5 * geom.height]))
    ao_pct = (p_top - p_bot) / (p_top + p_bot) * 100.0
    ppf_axial = float(np.max(q_linear) / (cond.pin_power / geom.height))

    return NeutronicsResult(
        z=z,
        dz=dz,
        k_eff=k_eff,
        phi1=phi1,
        phi2=phi2,
        q_linear=q_linear,
        axial_offset_pct=ao_pct,
        ppf_axial=ppf_axial,
        iterations=it,
        bc=bc,
    )


if __name__ == "__main__":
    import pandas as pd
    import matplotlib.pyplot as plt

    repo_root = Path(__file__).resolve().parent.parent
    results_dir = repo_root / "results"
    figures_dir = repo_root / "figures"
    results_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(exist_ok=True)

    # 1. Exact analytical verification + mesh refinement order
    k_exact, ratio_exact = analytical_homogeneous_2g(
        DEFAULT_XS.t_doppler_ref, DEFAULT_XS.rho_mod_ref
    )
    print("=== Homogeneous 2-Group Slab Analytical Verification (Zero-Flux BC) ===")
    print(f"Analytical k_eff = {k_exact:.8f} | phi1/phi2 = {ratio_exact:.5f}")

    verif_rows = []
    k_errs = []
    for nz in [20, 40, 80, 160]:
        r = solve_steady_neutronics(
            np.full(nz, DEFAULT_XS.t_doppler_ref),
            np.full(nz, DEFAULT_XS.rho_mod_ref),
            bc="zero_flux",
        )
        k_err_pcm = (r.k_eff - k_exact) * 1e5
        ratio_rel = abs(float(np.mean(r.phi1 / r.phi2)) - ratio_exact) / ratio_exact
        k_errs.append(abs(r.k_eff - k_exact))
        verif_rows.append(
            f"{nz},{r.k_eff:.8f},{k_exact:.8f},{k_err_pcm:.5f},{ratio_rel:.3e},{r.ppf_axial:.5f},{r.iterations}"
        )
        print(
            f"  N_z={nz:3d} | k_eff={r.k_eff:.8f} (err={k_err_pcm:+.4f} pcm) | "
            f"phi1/phi2 rel_err={ratio_rel:.2e} | PPF={r.ppf_axial:.5f} | it={r.iterations}"
        )

    for idx in range(len(k_errs) - 1):
        p_obs = math.log2(k_errs[idx] / k_errs[idx + 1])
        print(f"  Observed convergence order ({20 * 2**idx}->{20 * 2**(idx + 1)}): p = {p_obs:.4f}")

    # Save analytical verification table
    (results_dir / "neutronics_verification.csv").write_text(
        "n_z,k_eff_num,k_eff_exact,k_err_pcm,flux_ratio_rel_err,ppf_axial,iterations\n"
        + "\n".join(verif_rows)
        + "\n",
        encoding="utf-8",
    )

    # 2. Reactivity feedback coefficients
    fb = compute_feedback_coefficients()
    print("\n=== Reference PWR Reactivity Feedback Coefficients ===")
    print(f"  k_eff (ref)    = {fb['k_ref']:.6f}")
    print(f"  Doppler coeff  = {fb['alpha_doppler_pcm_K']:.2f} pcm/K")
    print(f"  Mod. dens.     = {fb['alpha_rho_pcm_kg_m3']:+.2f} pcm/(kg/m^3)")

    # 3. One-way neutronics preview on Phase-1 cosine TH profile
    th_csv = results_dir / "th_steady_cosine.csv"
    if th_csv.exists():
        df_th = pd.read_csv(th_csv)
        drho_dt = (df_th["rho_coolant_kg_m3"].iloc[-1] - df_th["rho_coolant_kg_m3"].iloc[0]) / (
            df_th["T_coolant_K"].iloc[-1] - df_th["T_coolant_K"].iloc[0]
        )
        print(f"  Est. MTC       = {fb['alpha_rho_pcm_kg_m3'] * drho_dt:.2f} pcm/K")

        res_hom = solve_steady_neutronics(
            np.full(len(df_th), DEFAULT_XS.t_doppler_ref),
            np.full(len(df_th), DEFAULT_XS.rho_mod_ref),
            bc="zero_flux",
        )
        res_1way = solve_steady_neutronics(
            df_th["T_doppler_K"].values,
            df_th["rho_coolant_kg_m3"].values,
            bc="zero_flux",
        )
        res_vac = solve_steady_neutronics(
            df_th["T_doppler_K"].values,
            df_th["rho_coolant_kg_m3"].values,
            bc="vacuum",
        )

        print("\n=== One-Way Neutronics on Phase-1 TH Field (Before Two-Way Coupling) ===")
        print(
            f"  Zero-flux BC: k_eff={res_1way.k_eff:.6f} | AO={res_1way.axial_offset_pct:+.2f}% | "
            f"PPF={res_1way.ppf_axial:.4f} | peak phi2={np.max(res_1way.phi2)/1e4:.2e} n/(cm^2*s) | it={res_1way.iterations}"
        )
        print(
            f"  Vacuum BC:    k_eff={res_vac.k_eff:.6f} | AO={res_vac.axial_offset_pct:+.2f}% | "
            f"PPF={res_vac.ppf_axial:.4f} | it={res_vac.iterations}"
        )

        # Plot flux and power tilt preview
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=150)

        ax1.plot(res_hom.z, res_hom.phi1 / 1e4, "--", color="#1f77b4", lw=1.6, label=r"Homogeneous $\phi_1$ (fast)")
        ax1.plot(res_hom.z, res_hom.phi2 / 1e4, "--", color="#d62728", lw=1.6, label=r"Homogeneous $\phi_2$ (thermal)")
        ax1.plot(res_1way.z, res_1way.phi1 / 1e4, "-", color="#1f77b4", lw=2.2, label=r"One-way TH $\phi_1$ (fast)")
        ax1.plot(res_1way.z, res_1way.phi2 / 1e4, "-", color="#d62728", lw=2.2, label=r"One-way TH $\phi_2$ (thermal)")
        ax1.set_xlabel("Axial Elevation $z$ [m]")
        ax1.set_ylabel(r"Neutron Flux [$\mathrm{n/(cm^2\cdot s)}$]")
        ax1.set_title("Two-Group Axial Neutron Flux")
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=8.0)

        ax2.plot(res_hom.z, res_hom.q_linear / 1e3, "--", color="#444444", lw=1.8, label=f"Homogeneous Cosine (AO = {res_hom.axial_offset_pct:+.1f}%)")
        ax2.plot(res_1way.z, res_1way.q_linear / 1e3, "-", color="#2ca02c", lw=2.2, label=f"One-way TH Feedback (AO = {res_1way.axial_offset_pct:+.1f}%)")
        ax2.set_xlabel("Axial Elevation $z$ [m]")
        ax2.set_ylabel("Linear Heat Rate $q'(z)$ [kW/m]")
        ax2.set_title("Axial Power Tilt Due to Coolant Density Gradient")
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=8.2)

        fig.tight_layout()
        fig.savefig(figures_dir / "neutronics_oneway_preview.png")
        plt.close(fig)
        print("\nSaved verification CSV to results/neutronics_verification.csv")
        print("Saved preview plot to figures/neutronics_oneway_preview.png")