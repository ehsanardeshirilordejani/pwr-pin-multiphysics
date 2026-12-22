"""
Steady-state 2D axisymmetric (r, z) fuel-pin heat conduction solver coupled
with a 1D single-phase axial coolant enthalpy channel (SI units).
"""

from dataclasses import dataclass
from pathlib import Path
import math
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

try:
    from src.config import (
        PinGeometry,
        OperatingConditions,
        MeshConfig,
        DEFAULT_GEOM,
        DEFAULT_COND,
        DEFAULT_MESH,
    )
    from src.materials import (
        k_uo2_fink,
        k_zirc4,
        h_gap,
        water_props_from_t,
        water_props_from_h,
        h_conv_water,
        t_sat_water,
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
    from materials import (
        k_uo2_fink,
        k_zirc4,
        h_gap,
        water_props_from_t,
        water_props_from_h,
        h_conv_water,
        t_sat_water,
    )


@dataclass
class ThermalHydraulicsResult:
    """Container for steady-state (r, z) solid and 1D coolant fields."""

    z: np.ndarray                 # Axial cell centers [m], shape (n_z,)
    dz: np.ndarray                # Axial cell heights [m], shape (n_z,)
    r_fuel: np.ndarray            # Fuel radial cell centers [m], shape (n_rf,)
    r_clad: np.ndarray            # Clad radial cell centers [m], shape (n_rc,)
    q_linear: np.ndarray          # Linear heat generation rate [W/m], shape (n_z,)
    t_solid: np.ndarray           # Solid temperature T[j, i] [K], shape (n_z, n_rf + n_rc)
    t_centerline: np.ndarray      # Extrapolated centerline T(r=0, z) [K], shape (n_z,)
    t_fuel_avg: np.ndarray        # Volume-averaged fuel T(z) [K], shape (n_z,)
    t_fuel_surf: np.ndarray       # Fuel outer surface T(z) [K], shape (n_z,)
    t_doppler: np.ndarray         # Rowlands effective Doppler T(z) [K], shape (n_z,)
    t_clad_in: np.ndarray         # Cladding inner surface T(z) [K], shape (n_z,)
    t_clad_out: np.ndarray        # Cladding outer surface T(z) [K], shape (n_z,)
    t_coolant: np.ndarray         # Bulk coolant temperature T_b(z) [K], shape (n_z,)
    rho_coolant: np.ndarray       # Bulk coolant density [kg/m^3], shape (n_z,)
    h_coolant: np.ndarray         # Bulk coolant enthalpy [J/kg], shape (n_z,)
    h_conv: np.ndarray            # Convective HTC [W/(m^2*K)], shape (n_z,)
    h_gap_axial: np.ndarray       # Gap conductance [W/(m^2*K)], shape (n_z,)
    q_wall: np.ndarray            # Heat transfer to coolant per slice [W], shape (n_z,)
    t_coolant_out: float          # Channel exit temperature [K]
    t_sat: float                  # Saturation temperature at system pressure [K]
    iterations: int               # Picard iterations to converge
    max_residual_k: float         # Final max |Delta T| [K]
    energy_balance_rel_err: float # |(sum(q_wall) - P_total) / P_total|


def cosine_linear_power(z: np.ndarray, dz: np.ndarray, height: float, pin_power: float) -> np.ndarray:
    """Normalized chopped-free cosine (sine on [0, H]) linear heat rate [W/m]."""
    shape = np.sin(np.pi * z / height)
    return shape * (pin_power / np.sum(shape * dz))


def _solve_coolant_channel(
    q_wall: np.ndarray,
    geom: PinGeometry,
    cond: OperatingConditions,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """March 1D single-phase coolant enthalpy from inlet to outlet."""
    n_z = len(q_wall)
    mdot = cond.mass_flux * geom.flow_area
    w_in = water_props_from_t(cond.t_inlet, cond.pressure)
    h_edge = w_in["h"]

    t_b = np.empty(n_z)
    rho = np.empty(n_z)
    h_mid = np.empty(n_z)
    h_c = np.empty(n_z)

    for j in range(n_z):
        h_next = h_edge + q_wall[j] / mdot
        h_center = 0.5 * (h_edge + h_next)
        w = water_props_from_h(h_center, cond.pressure)
        t_b[j] = w["T"]
        rho[j] = w["rho"]
        h_mid[j] = h_center
        h_c[j] = h_conv_water(
            cond.mass_flux,
            geom.hydraulic_diameter,
            w["mu"],
            w["cp"],
            w["k"],
            correlation=cond.conv_corr,
        )
        h_edge = h_next

    t_exit = water_props_from_h(h_edge, cond.pressure)["T"]
    return t_b, rho, h_mid, h_c, t_exit


def solve_steady_th(
    q_linear: np.ndarray | None = None,
    geom: PinGeometry = DEFAULT_GEOM,
    cond: OperatingConditions = DEFAULT_COND,
    mesh: MeshConfig = DEFAULT_MESH,
    include_axial_conduction: bool = True,
    tol: float = 1e-6,
    max_iter: int = 60,
    relaxation: float = 0.85,
    k_fuel_override: float | None = None,
    k_clad_override: float | None = None,
) -> ThermalHydraulicsResult:
    """
    Solve steady-state 2D axisymmetric (r, z) solid conduction coupled with
    1D single-phase coolant channel using FVM and Picard fixed-point iteration.
    """
    n_rf = mesh.n_r_fuel
    n_rc = mesh.n_r_clad
    n_r = n_rf + n_rc
    n_z = mesh.n_z
    n_dof = n_z * n_r

    # Axial grid
    z_faces = np.linspace(0.0, geom.height, n_z + 1)
    dz = np.diff(z_faces)
    z = 0.5 * (z_faces[:-1] + z_faces[1:])

    # Radial grid (fuel + cladding)
    r_faces_f = np.linspace(0.0, geom.r_fuel, n_rf + 1)
    dr_f = geom.r_fuel / n_rf
    r_f = 0.5 * (r_faces_f[:-1] + r_faces_f[1:])

    r_faces_c = np.linspace(geom.r_clad_in, geom.r_clad_out, n_rc + 1)
    dr_c = geom.clad_thickness / n_rc
    r_c = 0.5 * (r_faces_c[:-1] + r_faces_c[1:])

    r_gap_mean = 0.5 * (geom.r_fuel + geom.r_clad_in)

    # Ring cross-sectional areas A_z[i] [m^2]
    area_z = np.empty(n_r)
    area_z[:n_rf] = math.pi * (r_faces_f[1:] ** 2 - r_faces_f[:-1] ** 2)
    area_z[n_rf:] = math.pi * (r_faces_c[1:] ** 2 - r_faces_c[:-1] ** 2)
    fuel_area_total = math.pi * geom.r_fuel**2

    if q_linear is None:
        q_linear = cosine_linear_power(z, dz, geom.height, cond.pin_power)
    else:
        q_linear = np.asarray(q_linear, dtype=float)
        if q_linear.shape != (n_z,):
            raise ValueError(f"q_linear must have shape ({n_z},), got {q_linear.shape}.")

    q_vol = q_linear / fuel_area_total  # [W/m^3]
    p_slice = q_linear * dz             # [W]
    p_total = float(np.sum(p_slice))

    # Initial guesses
    t_solid = np.empty((n_z, n_r))
    t_solid[:, :n_rf] = cond.t_inlet + 300.0
    t_solid[:, n_rf:] = cond.t_inlet + 40.0
    t_gap = np.full(n_z, cond.t_inlet + 150.0)
    q_wall = p_slice.copy()

    max_diff = float("inf")
    it = 0

    for it in range(1, max_iter + 1):
        # 1. Update coolant channel
        t_b, rho_b, h_b, h_c, t_exit = _solve_coolant_channel(q_wall, geom, cond)

        # 2. Evaluate temperature-dependent solid and gap properties
        k_solid = np.empty((n_z, n_r))
        if k_fuel_override is None:
            k_solid[:, :n_rf] = k_uo2_fink(t_solid[:, :n_rf])
        else:
            k_solid[:, :n_rf] = k_fuel_override

        if k_clad_override is None:
            k_solid[:, n_rf:] = k_zirc4(t_solid[:, n_rf:])
        else:
            k_solid[:, n_rf:] = k_clad_override

        h_gap_arr = np.array(
            [
                h_gap(tg, geom.gap_thickness, cond.gap_model, cond.h_gap_constant)
                for tg in t_gap
            ]
        )

        # 3. Assemble sparse FVM linear system A * T = b
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        rhs = np.zeros(n_dof)

        def add_coupling(p: int, q: int, g: float) -> None:
            rows.extend((p, q, p, q))
            cols.extend((p, q, q, p))
            vals.extend((g, g, -g, -g))

        g_gap_arr = np.empty(n_z)
        r_half_f_arr = np.empty(n_z)
        r_half_c_in_arr = np.empty(n_z)
        g_out_arr = np.empty(n_z)

        for j in range(n_z):
            dz_j = dz[j]
            base = j * n_r

            # Fuel internal radial faces
            for i in range(n_rf - 1):
                a_face = 2.0 * math.pi * r_faces_f[i + 1] * dz_j
                res = (0.5 * dr_f) / (k_solid[j, i] * a_face) + (0.5 * dr_f) / (
                    k_solid[j, i + 1] * a_face
                )
                add_coupling(base + i, base + i + 1, 1.0 / res)

            # Gap interface between last fuel cell and first cladding cell
            i_f = n_rf - 1
            i_c = n_rf
            a_f_out = 2.0 * math.pi * geom.r_fuel * dz_j
            a_gap = 2.0 * math.pi * r_gap_mean * dz_j
            a_c_in = 2.0 * math.pi * geom.r_clad_in * dz_j

            r_half_f = (0.5 * dr_f) / (k_solid[j, i_f] * a_f_out)
            r_gap = 1.0 / (h_gap_arr[j] * a_gap)
            r_half_c_in = (0.5 * dr_c) / (k_solid[j, i_c] * a_c_in)
            g_gap = 1.0 / (r_half_f + r_gap + r_half_c_in)

            add_coupling(base + i_f, base + i_c, g_gap)
            g_gap_arr[j] = g_gap
            r_half_f_arr[j] = r_half_f
            r_half_c_in_arr[j] = r_half_c_in

            # Cladding internal radial faces
            for m in range(n_rc - 1):
                i = n_rf + m
                a_face = 2.0 * math.pi * r_faces_c[m + 1] * dz_j
                res = (0.5 * dr_c) / (k_solid[j, i] * a_face) + (0.5 * dr_c) / (
                    k_solid[j, i + 1] * a_face
                )
                add_coupling(base + i, base + i + 1, 1.0 / res)

            # Outer convective boundary at r = r_clad_out
            a_c_out = 2.0 * math.pi * geom.r_clad_out * dz_j
            r_half_c_out = (0.5 * dr_c) / (k_solid[j, n_r - 1] * a_c_out)
            r_conv = 1.0 / (h_c[j] * a_c_out)
            g_out = 1.0 / (r_half_c_out + r_conv)
            g_out_arr[j] = g_out

            p_out = base + (n_r - 1)
            rows.append(p_out)
            cols.append(p_out)
            vals.append(g_out)
            rhs[p_out] += g_out * t_b[j]

            # Volumetric heat generation in fuel cells
            for i in range(n_rf):
                rhs[base + i] += q_vol[j] * area_z[i] * dz_j

        # Axial conduction couplings (adiabatic at z = 0 and z = H)
        if include_axial_conduction and n_z > 1:
            for j in range(n_z - 1):
                base_j = j * n_r
                base_jp = (j + 1) * n_r
                for i in range(n_r):
                    res_z = (0.5 * dz[j]) / (k_solid[j, i] * area_z[i]) + (
                        0.5 * dz[j + 1]
                    ) / (k_solid[j + 1, i] * area_z[i])
                    add_coupling(base_j + i, base_jp + i, 1.0 / res_z)

        mat = coo_matrix((vals, (rows, cols)), shape=(n_dof, n_dof)).tocsc()
        t_new = spsolve(mat, rhs).reshape(n_z, n_r)

        max_diff = float(np.max(np.abs(t_new - t_solid)))
        t_solid = relaxation * t_new + (1.0 - relaxation) * t_solid

        # Reconstruct interface temperatures and wall heat transfer
        q_across_gap = g_gap_arr * (t_solid[:, n_rf - 1] - t_solid[:, n_rf])
        t_fuel_surf = t_solid[:, n_rf - 1] - q_across_gap * r_half_f_arr
        t_clad_in = t_solid[:, n_rf] + q_across_gap * r_half_c_in_arr
        t_gap = 0.5 * (t_fuel_surf + t_clad_in)

        q_wall = g_out_arr * (t_solid[:, -1] - t_b)
        a_c_out_arr = 2.0 * math.pi * geom.r_clad_out * dz
        t_clad_out = t_b + q_wall / (h_c * a_c_out_arr)

        if max_diff < tol:
            break

    # Final consistent coolant pass and derived fuel temperatures
    t_b, rho_b, h_b, h_c, t_exit = _solve_coolant_channel(q_wall, geom, cond)
    if n_rf >= 2:
        t_cl = (9.0 * t_solid[:, 0] - t_solid[:, 1]) / 8.0
    else:
        t_cl = t_solid[:, 0].copy()

    t_fuel_avg = np.sum(t_solid[:, :n_rf] * area_z[:n_rf], axis=1) / fuel_area_total
    t_doppler = (4.0 / 9.0) * t_cl + (5.0 / 9.0) * t_fuel_surf
    eb_err = abs(float(np.sum(q_wall)) - p_total) / p_total

    return ThermalHydraulicsResult(
        z=z,
        dz=dz,
        r_fuel=r_f,
        r_clad=r_c,
        q_linear=q_linear,
        t_solid=t_solid,
        t_centerline=t_cl,
        t_fuel_avg=t_fuel_avg,
        t_fuel_surf=t_fuel_surf,
        t_doppler=t_doppler,
        t_clad_in=t_clad_in,
        t_clad_out=t_clad_out,
        t_coolant=t_b,
        rho_coolant=rho_b,
        h_coolant=h_b,
        h_conv=h_c,
        h_gap_axial=h_gap_arr,
        q_wall=q_wall,
        t_coolant_out=t_exit,
        t_sat=t_sat_water(cond.pressure),
        iterations=it,
        max_residual_k=max_diff,
        energy_balance_rel_err=eb_err,
    )


def verify_constant_k_analytical() -> float:
    """
    Self-verification against exact 1D radial analytical Delta-T in UO2
    for uniform power and constant k_f = 3.5 W/(m*K):
        Delta T_fuel = q' / (4 * pi * k_f).
    """
    k_const = 3.5
    q_u = np.full(DEFAULT_MESH.n_z, DEFAULT_COND.pin_power / DEFAULT_GEOM.height)
    res = solve_steady_th(
        q_linear=q_u,
        include_axial_conduction=False,
        k_fuel_override=k_const,
        k_clad_override=16.5,
    )
    dt_num = float(np.mean(res.t_centerline - res.t_fuel_surf))
    dt_exact = float(q_u[0] / (4.0 * math.pi * k_const))
    return abs(dt_num - dt_exact) / dt_exact


def export_results_and_plot(res: ThermalHydraulicsResult, root_dir: Path) -> None:
    """Save CSV results, COMSOL interpolation tables, and summary figure."""
    import matplotlib.pyplot as plt

    results_dir = root_dir / "results"
    figures_dir = root_dir / "figures"
    results_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(exist_ok=True)

    # 1. Full axial profile CSV
    header = (
        "z_m,q_linear_W_m,T_centerline_K,T_fuel_avg_K,T_doppler_K,"
        "T_fuel_surf_K,T_clad_in_K,T_clad_out_K,T_coolant_K,rho_coolant_kg_m3,h_conv_W_m2K"
    )
    data = np.column_stack(
        [
            res.z,
            res.q_linear,
            res.t_centerline,
            res.t_fuel_avg,
            res.t_doppler,
            res.t_fuel_surf,
            res.t_clad_in,
            res.t_clad_out,
            res.t_coolant,
            res.rho_coolant,
            res.h_conv,
        ]
    )
    np.savetxt(
        results_dir / "th_steady_cosine.csv",
        data,
        delimiter=",",
        header=header,
        comments="",
        fmt="%.6f",
    )

    # 2. Two-column tables for direct COMSOL 6.2 Interpolation Function import
    np.savetxt(
        results_dir / "comsol_T_coolant.txt",
        np.column_stack([res.z, res.t_coolant]),
        header="% z[m]  T_coolant[K]",
        comments="",
        fmt="%.6f",
    )
    np.savetxt(
        results_dir / "comsol_h_conv.txt",
        np.column_stack([res.z, res.h_conv]),
        header="% z[m]  h_conv[W/(m^2*K)]",
        comments="",
        fmt="%.6f",
    )

    # 3. Publication-quality axial temperature profile figure
    fig, ax1 = plt.subplots(figsize=(8.2, 5.0), dpi=150)
    ax1.plot(res.z, res.t_centerline, lw=2.2, label="Fuel Centerline ($T_{CL}$)")
    ax1.plot(res.z, res.t_fuel_surf, lw=1.8, ls="--", label="Fuel Surface ($T_{f,s}$)")
    ax1.plot(res.z, res.t_clad_out, lw=1.8, label="Clad Outer ($T_{c,o}$)")
    ax1.plot(res.z, res.t_coolant, lw=2.0, label="Bulk Coolant ($T_b$)")
    ax1.axhline(res.t_sat, color="gray", ls=":", lw=1.2, label=f"$T_{{sat}}$ = {res.t_sat:.1f} K")

    ax1.set_xlabel("Axial Elevation $z$ [m]")
    ax1.set_ylabel("Temperature [K]")
    ax1.set_title("Steady-State PWR Pin Axial Temperature Profiles (Cosine Power)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(figures_dir / "th_steady_cosine_profiles.png")
    plt.close(fig)


if __name__ == "__main__":
    rel_err_ana = verify_constant_k_analytical()
    result = solve_steady_th()

    repo_root = Path(__file__).resolve().parent.parent
    export_results_and_plot(result, repo_root)

    print("=== Analytical Verification (Constant k, Uniform q') ===")
    print(f"Fuel Delta-T relative error: {rel_err_ana:.3e}")

    print("\n=== Steady-State Cosine PWR Pin Summary ===")
    print(f"Converged in:            {result.iterations} iterations (max dT = {result.max_residual_k:.2e} K)")
    print(f"Global energy rel. err:  {result.energy_balance_rel_err:.3e}")
    print(f"Peak linear heat rate:   {np.max(result.q_linear) / 1e3:.2f} kW/m")
    print(f"Max fuel centerline T:   {np.max(result.t_centerline):.2f} K (at z = {result.z[np.argmax(result.t_centerline)]:.2f} m)")
    print(f"Max fuel surface T:      {np.max(result.t_fuel_surf):.2f} K")
    print(f"Max clad outer T:        {np.max(result.t_clad_out):.2f} K (T_sat = {result.t_sat:.2f} K)")
    print(f"Coolant outlet T:        {result.t_coolant_out:.2f} K (subcooling = {result.t_sat - result.t_coolant_out:.2f} K)")
    print(f"Coolant density range:   {result.rho_coolant[0]:.1f} -> {result.rho_coolant[-1]:.1f} kg/m^3")
    print("\nSaved CSV/COMSOL tables to results/ and plot to figures/th_steady_cosine_profiles.png")