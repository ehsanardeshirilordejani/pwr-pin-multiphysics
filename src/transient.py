"""
Implicitly coupled 1D two-group space-time neutron kinetics (6 delayed neutron
precursor groups) and 2D axisymmetric transient fuel-pin thermal-hydraulics
solver (Backward Euler, vectorized FVM, tabulated IAPWS-97 at 15.5 MPa).

Scenarios simulated:
  1. Null Transient Verification (0 -> 5 s, zero perturbation)
  2. Un-scrammed Reactivity Insertion Accident (RIA: +0.80 $ ramp over 0.1 s)
  3. Un-scrammed Partial Loss of Flow Accident (Partial LOFA: 2-of-4 pump coastdown to 62%)
"""

from dataclasses import dataclass
from pathlib import Path
import math
import time
from typing import Callable
import numpy as np
from scipy.sparse import coo_matrix, diags, bmat, csc_matrix
from scipy.sparse.linalg import spsolve
from iapws import IAPWS97

try:
    from src.config import (
        PinGeometry,
        OperatingConditions,
        MeshConfig,
        DEFAULT_GEOM,
        DEFAULT_COND,
        DEFAULT_MESH,
    )
    from src.neutronics import (
        TwoGroupXSModel,
        DEFAULT_XS,
        solve_steady_neutronics,
        _build_1g_diffusion_matrix,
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
    from neutronics import (
        TwoGroupXSModel,
        DEFAULT_XS,
        solve_steady_neutronics,
        _build_1g_diffusion_matrix,
    )


# Standard Keepin 6-group delayed neutron parameters for U-235 thermal fission
BETA_I = np.array([0.000215, 0.001424, 0.001274, 0.002568, 0.000748, 0.000273], dtype=float)
LAMBDA_I = np.array([0.0124, 0.0305, 0.111, 0.301, 1.14, 3.01], dtype=float)  # [1/s]
BETA_TOT = float(np.sum(BETA_I))  # 0.006502 (650.2 pcm)

# Effective 2-group neutron speeds at PWR HFP [m/s]
V_FAST = 1.25e7
V_THERMAL = 3.10e3

# Solid thermophysical constants
RHO_UO2 = 10420.0    # [kg/m^3]
RHO_ZIRC4 = 6550.0   # [kg/m^3]


def k_uo2(t_k: np.ndarray) -> np.ndarray:
    """Fink (2000) UO2 thermal conductivity [W/(m*K)]."""
    t = t_k / 1000.0
    return 100.0 / (7.5408 + 17.692 * t + 3.6142 * t**2) + (6400.0 / (t**2.5)) * np.exp(-16.35 / t)


def cp_uo2(t_k: np.ndarray) -> np.ndarray:
    """Fink (2000) UO2 specific heat capacity [J/(kg*K)] (M = 0.27003 kg/mol)."""
    t = np.clip(t_k, 300.0, 3120.0) / 1000.0
    cp_mol = (
        52.1743
        + 87.951 * t
        - 84.2411 * t**2
        + 31.542 * t**3
        - 2.6334 * t**4
        - 0.71391 / (t**2)
    )
    return cp_mol / 0.27003


def k_zirc4(t_k: np.ndarray) -> np.ndarray:
    """MATPRO Zircaloy-4 thermal conductivity [W/(m*K)]."""
    return 7.51 + 2.09e-2 * t_k - 1.45e-5 * t_k**2 + 7.67e-9 * t_k**3


def cp_zirc4(t_k: np.ndarray) -> np.ndarray:
    """MATPRO alpha-Zircaloy-4 specific heat capacity [J/(kg*K)]."""
    return 255.66 + 0.1024 * t_k


def k_he(t_k: np.ndarray) -> np.ndarray:
    """Helium gap gas thermal conductivity [W/(m*K)]."""
    return 2.639e-3 * (t_k**0.7085)


class SubcooledWaterTable:
    """Fast vectorized lookup table pre-tabulated from IAPWS-97 at constant pressure."""

    def __init__(self, p_mpa: float = 15.5, t_min: float = 450.0, n_pts: int = 400):
        self.p_mpa = p_mpa
        sat = IAPWS97(P=p_mpa, x=0.0)
        self.t_sat = float(sat.T)
        t_max = self.t_sat - 0.05

        self.t_grid = np.linspace(t_min, t_max, n_pts)
        self.h_grid = np.empty(n_pts)
        self.rho_grid = np.empty(n_pts)
        self.cp_grid = np.empty(n_pts)
        self.mu_grid = np.empty(n_pts)
        self.k_grid = np.empty(n_pts)

        for i, tk in enumerate(self.t_grid):
            w = IAPWS97(P=p_mpa, T=float(tk))
            self.h_grid[i] = float(w.h) * 1000.0    # J/kg
            self.rho_grid[i] = float(w.rho)         # kg/m^3
            self.cp_grid[i] = float(w.cp) * 1000.0  # J/(kg*K)
            self.mu_grid[i] = float(w.mu)           # Pa*s
            self.k_grid[i] = float(w.k)             # W/(m*K)

    def h_from_t(self, t_k: float | np.ndarray) -> np.ndarray:
        return np.interp(t_k, self.t_grid, self.h_grid)

    def t_from_h(self, h_j_kg: np.ndarray) -> np.ndarray:
        return np.interp(h_j_kg, self.h_grid, self.t_grid)

    def properties_from_t(self, t_k: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rho = np.interp(t_k, self.t_grid, self.rho_grid)
        cp = np.interp(t_k, self.t_grid, self.cp_grid)
        mu = np.interp(t_k, self.t_grid, self.mu_grid)
        k = np.interp(t_k, self.t_grid, self.k_grid)
        return rho, cp, mu, k

    def h_conv_dittus_boelter(self, t_k: np.ndarray, mass_flux: float, d_h: float) -> np.ndarray:
        _, cp, mu, k = self.properties_from_t(t_k)
        re = np.maximum(mass_flux * d_h / mu, 2300.0)
        pr = cp * mu / k
        nu = 0.023 * (re**0.8) * (pr**0.4)
        return nu * k / d_h


def _extract_params(geom: PinGeometry, cond: OperatingConditions) -> dict[str, float]:
    """Safely extract geometry and nominal operating parameters from config dataclasses."""
    r_fuel = float(getattr(geom, "r_fuel", getattr(geom, "fuel_radius", 0.004096)))
    r_clad_in = float(getattr(geom, "r_clad_in", getattr(geom, "clad_inner_radius", 0.004180)))
    r_clad_out = float(getattr(geom, "r_clad_out", getattr(geom, "clad_outer_radius", 0.004750)))
    pitch = float(geom.pitch)
    height = float(geom.height)

    pin_power = float(cond.pin_power)
    t_inlet = float(getattr(cond, "t_inlet", getattr(cond, "inlet_temp", 565.0)))
    mass_flux = float(getattr(cond, "mass_flux", getattr(cond, "g_coolant", 3500.0)))

    p_raw = getattr(cond, "pressure_mpa", getattr(cond, "pressure", 15.5e6))
    p_mpa = float(p_raw) / 1e6 if float(p_raw) > 1e4 else float(p_raw)

    return {
        "r_fuel": r_fuel,
        "r_clad_in": r_clad_in,
        "r_clad_out": r_clad_out,
        "pitch": pitch,
        "height": height,
        "pin_power": pin_power,
        "t_inlet": t_inlet,
        "mass_flux": mass_flux,
        "p_mpa": p_mpa,
    }


@dataclass
class TransientResult:
    """Time-history container for coupled transient simulation."""

    name: str
    t: np.ndarray
    p_rel: np.ndarray
    t_cl_max: np.ndarray
    t_fs_max: np.ndarray
    t_co_max: np.ndarray
    t_out: np.ndarray
    axial_offset_pct: np.ndarray
    ppf_axial: np.ndarray
    mdot_rel: np.ndarray
    rho_ext_pcm: np.ndarray
    rho_doppler_pcm: np.ndarray
    rho_mod_pcm: np.ndarray
    rho_net_pcm: np.ndarray
    z: np.ndarray
    q_snapshots: dict[str, np.ndarray]
    t_sat: float
    wall_time_s: float
    bulk_subcooled: bool


class CoupledTransientSolver:
    """
    Implicit Backward-Euler coupled neutronics-TH transient solver.
    Initialized from its own exact coupled steady-state fixed point so that
    the unperturbed null transient preserves equilibrium to machine precision.
    """

    def __init__(
        self,
        geom: PinGeometry = DEFAULT_GEOM,
        cond: OperatingConditions = DEFAULT_COND,
        mesh: MeshConfig = DEFAULT_MESH,
        xs_model: TwoGroupXSModel = DEFAULT_XS,
        bc: str = "zero_flux",
    ):
        self.geom = geom
        self.cond = cond
        self.mesh = mesh
        self.xs_model = xs_model
        self.bc = bc

        p = _extract_params(geom, cond)
        self.r_fuel = p["r_fuel"]
        self.r_clad_in = p["r_clad_in"]
        self.r_clad_out = p["r_clad_out"]
        self.pitch = p["pitch"]
        self.height = p["height"]
        self.pin_power = p["pin_power"]
        self.t_inlet = p["t_inlet"]
        self.mass_flux_0 = p["mass_flux"]
        self.p_mpa = p["p_mpa"]

        self.a_cell = self.pitch**2
        self.a_flow = self.a_cell - math.pi * self.r_clad_out**2
        self.p_wet = 2.0 * math.pi * self.r_clad_out
        self.d_h = 4.0 * self.a_flow / self.p_wet
        self.mdot_0 = self.mass_flux_0 * self.a_flow
        self.fuel_area = math.pi * self.r_fuel**2

        self.water = SubcooledWaterTable(p_mpa=self.p_mpa)
        self.h_inlet = float(self.water.h_from_t(self.t_inlet))

        # Mesh geometry & precomputed vectorized FVM connectivity
        self.n_rf = mesh.n_r_fuel
        self.n_rc = mesh.n_r_clad
        self.n_r = self.n_rf + self.n_rc
        self.n_z = mesh.n_z
        self.n_dof = self.n_z * self.n_r

        z_faces = np.linspace(0.0, self.height, self.n_z + 1)
        self.dz = np.diff(z_faces)
        self.z = 0.5 * (z_faces[:-1] + z_faces[1:])

        r_faces_f = np.linspace(0.0, self.r_fuel, self.n_rf + 1)
        self.dr_f = self.r_fuel / self.n_rf
        r_faces_c = np.linspace(self.r_clad_in, self.r_clad_out, self.n_rc + 1)
        self.dr_c = (self.r_clad_out - self.r_clad_in) / self.n_rc
        self.gap_w = self.r_clad_in - self.r_fuel
        r_gap_mean = 0.5 * (self.r_fuel + self.r_clad_in)

        area_z = np.empty(self.n_r)
        area_z[: self.n_rf] = math.pi * (r_faces_f[1:] ** 2 - r_faces_f[:-1] ** 2)
        area_z[self.n_rf :] = math.pi * (r_faces_c[1:] ** 2 - r_faces_c[:-1] ** 2)
        self.vol_cells = np.outer(self.dz, area_z)

        idx = np.arange(self.n_dof).reshape(self.n_z, self.n_r)
        self.p_rf = idx[:, : self.n_rf - 1].ravel()
        self.q_rf = idx[:, 1 : self.n_rf].ravel()
        self.af_rf = (2.0 * math.pi * np.outer(self.dz, r_faces_f[1 : self.n_rf])).ravel()

        self.p_gap = idx[:, self.n_rf - 1]
        self.q_gap = idx[:, self.n_rf]
        self.af_f_out = 2.0 * math.pi * self.r_fuel * self.dz
        self.af_gap = 2.0 * math.pi * r_gap_mean * self.dz
        self.af_c_in = 2.0 * math.pi * self.r_clad_in * self.dz

        self.p_rc = idx[:, self.n_rf : self.n_r - 1].ravel()
        self.q_rc = idx[:, self.n_rf + 1 : self.n_r].ravel()
        self.af_rc = (2.0 * math.pi * np.outer(self.dz, r_faces_c[1 : self.n_rc])).ravel()

        self.p_ax = idx[:-1, :].ravel()
        self.q_ax = idx[1:, :].ravel()
        self.area_ax = np.broadcast_to(area_z[None, :], (self.n_z - 1, self.n_r)).ravel()
        self.dz_lo = np.broadcast_to(self.dz[:-1, None], (self.n_z - 1, self.n_r)).ravel()
        self.dz_hi = np.broadcast_to(self.dz[1:, None], (self.n_z - 1, self.n_r)).ravel()

        self.p_out = idx[:, -1]
        self.af_c_out = 2.0 * math.pi * self.r_clad_out * self.dz
        self.p_all = idx.ravel()

        # Initialize exact coupled steady-state baseline
        self._initialize_steady_state()

    def _assemble_and_solve_solid(
        self,
        ks: np.ndarray,
        hg: np.ndarray,
        h_c: np.ndarray,
        t_b: np.ndarray,
        q_vol: np.ndarray,
        cap: np.ndarray | None = None,
        t_old: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        k_rf_l = ks[:, : self.n_rf - 1].ravel()
        k_rf_r = ks[:, 1 : self.n_rf].ravel()
        g_rf = 1.0 / (0.5 * self.dr_f / (k_rf_l * self.af_rf) + 0.5 * self.dr_f / (k_rf_r * self.af_rf))

        rhf = 0.5 * self.dr_f / (ks[:, self.n_rf - 1] * self.af_f_out)
        rg = 1.0 / (hg * self.af_gap)
        rhc = 0.5 * self.dr_c / (ks[:, self.n_rf] * self.af_c_in)
        g_gap = 1.0 / (rhf + rg + rhc)

        k_rc_l = ks[:, self.n_rf : self.n_r - 1].ravel()
        k_rc_r = ks[:, self.n_rf + 1 : self.n_r].ravel()
        g_rc = 1.0 / (0.5 * self.dr_c / (k_rc_l * self.af_rc) + 0.5 * self.dr_c / (k_rc_r * self.af_rc))

        k_ax_l = ks[:-1, :].ravel()
        k_ax_r = ks[1:, :].ravel()
        g_ax = 1.0 / (0.5 * self.dz_lo / (k_ax_l * self.area_ax) + 0.5 * self.dz_hi / (k_ax_r * self.area_ax))

        g_out = 1.0 / (0.5 * self.dr_c / (ks[:, -1] * self.af_c_out) + 1.0 / (h_c * self.af_c_out))

        p_conn = np.concatenate([self.p_rf, self.p_gap, self.p_rc, self.p_ax])
        q_conn = np.concatenate([self.q_rf, self.q_gap, self.q_rc, self.q_ax])
        g_conn = np.concatenate([g_rf, g_gap, g_rc, g_ax])

        rows = np.concatenate([p_conn, q_conn, p_conn, q_conn, self.p_out])
        cols = np.concatenate([p_conn, q_conn, q_conn, p_conn, self.p_out])
        vals = np.concatenate([g_conn, g_conn, -g_conn, -g_conn, g_out])

        rhs = np.zeros((self.n_z, self.n_r))
        rhs[:, : self.n_rf] = q_vol[:, None] * self.vol_cells[:, : self.n_rf]
        rhs[:, -1] += g_out * t_b

        if cap is not None and t_old is not None:
            rows = np.concatenate([rows, self.p_all])
            cols = np.concatenate([cols, self.p_all])
            vals = np.concatenate([vals, cap.ravel()])
            rhs += cap * t_old

        mat = coo_matrix((vals, (rows, cols)), shape=(self.n_dof, self.n_dof)).tocsc()
        t_new = spsolve(mat, rhs.ravel()).reshape(self.n_z, self.n_r)
        return t_new, g_gap, rhf, rhc, g_out

    def _solve_steady_th_exact(self, q_linear: np.ndarray) -> dict[str, np.ndarray]:
        q_vol = q_linear / self.fuel_area
        t_s = np.empty((self.n_z, self.n_r))
        t_s[:, : self.n_rf] = self.t_inlet + 300.0
        t_s[:, self.n_rf :] = self.t_inlet + 40.0
        t_g = np.full(self.n_z, self.t_inlet + 150.0)
        q_wall = q_linear * self.dz

        for _ in range(60):
            h_out = self.h_inlet + np.cumsum(q_wall) / self.mdot_0
            h_in = np.concatenate(([self.h_inlet], h_out[:-1]))
            t_b = self.water.t_from_h(0.5 * (h_in + h_out))
            rho_b, _, _, _ = self.water.properties_from_t(t_b)
            h_c = self.water.h_conv_dittus_boelter(t_b, self.mass_flux_0, self.d_h)

            ks = np.empty((self.n_z, self.n_r))
            ks[:, : self.n_rf] = k_uo2(t_s[:, : self.n_rf])
            ks[:, self.n_rf :] = k_zirc4(t_s[:, self.n_rf :])
            hg = k_he(t_g) / self.gap_w

            t_new, g_gap, rhf, rhc, g_out = self._assemble_and_solve_solid(ks, hg, h_c, t_b, q_vol)
            diff = float(np.max(np.abs(t_new - t_s)))
            t_s = 0.85 * t_new + 0.15 * t_s

            qg = g_gap * (t_s[:, self.n_rf - 1] - t_s[:, self.n_rf])
            t_fs = t_s[:, self.n_rf - 1] - qg * rhf
            t_ci = t_s[:, self.n_rf] + qg * rhc
            t_g = 0.5 * (t_fs + t_ci)
            q_wall = g_out * (t_s[:, -1] - t_b)
            if diff < 1e-9:
                break

        t_cl = (9.0 * t_s[:, 0] - t_s[:, 1]) / 8.0
        t_dopp = (4.0 / 9.0) * t_cl + (5.0 / 9.0) * t_fs
        t_co = t_b + q_wall / (h_c * self.af_c_out)
        return {
            "t_solid": t_s,
            "t_gap": t_g,
            "h_out": h_out,
            "t_b": t_b,
            "rho_b": rho_b,
            "t_cl": t_cl,
            "t_fs": t_fs,
            "t_dopp": t_dopp,
            "t_co": t_co,
        }

    def _initialize_steady_state(self) -> None:
        """Converge exact coupled steady state via AA(m=3) to 1e-10 for zero-drift initialization."""
        s = np.sin(math.pi * self.z / self.height)
        q_cur = s * (self.pin_power / float(np.sum(s * self.dz)))
        x_h, r_h = [], []

        for _ in range(30):
            th0 = self._solve_steady_th_exact(q_cur)
            n0 = solve_steady_neutronics(
                th0["t_dopp"],
                th0["rho_b"],
                geom=self.geom,
                cond=self.cond,
                xs_model=self.xs_model,
                bc=self.bc,
                tol_k=1e-12,
                tol_f=1e-11,
            )
            r_v = n0.q_linear - q_cur
            if np.linalg.norm(r_v) / np.linalg.norm(n0.q_linear) < 1e-10:
                q_cur = n0.q_linear.copy()
                break

            x_h.append(q_cur.copy())
            r_h.append(r_v.copy())
            if len(x_h) > 4:
                x_h.pop(0)
                r_h.pop(0)
            m_k = len(r_h) - 1
            if m_k == 0:
                q_next = q_cur + 0.8 * r_v
            else:
                d_r = np.column_stack([r_h[i + 1] - r_h[i] for i in range(m_k)])
                d_x = np.column_stack([x_h[i + 1] - x_h[i] for i in range(m_k)])
                gamma, *_ = np.linalg.lstsq(d_r, r_h[-1], rcond=None)
                q_next = (x_h[-1] - d_x @ gamma) + 0.8 * (r_h[-1] - d_r @ gamma)
            q_next = np.maximum(q_next, 1e-3)
            q_cur = q_next * (self.pin_power / float(np.sum(q_next * self.dz)))

        # Final synchronized state
        self.th0 = self._solve_steady_th_exact(q_cur)
        self.n0 = solve_steady_neutronics(
            self.th0["t_dopp"],
            self.th0["rho_b"],
            geom=self.geom,
            cond=self.cond,
            xs_model=self.xs_model,
            bc=self.bc,
            tol_k=1e-12,
            tol_f=1e-11,
        )
        self.k_eff_0 = self.n0.k_eff
        self.phi1_0 = self.n0.phi1.copy()
        self.phi2_0 = self.n0.phi2.copy()

        xs0 = self.xs_model.evaluate(self.th0["t_dopp"], self.th0["rho_b"])
        sf0 = (xs0["nSf1"] * self.phi1_0 + xs0["nSf2"] * self.phi2_0) / self.k_eff_0
        self.c0 = (BETA_I[:, None] / LAMBDA_I[:, None]) * sf0[None, :]
        self.q0 = self.a_cell * self.xs_model.kappa_over_nu * (
            xs0["nSf1"] * self.phi1_0 + xs0["nSf2"] * self.phi2_0
        )

    def _step_th(
        self,
        t_s_old: np.ndarray,
        t_g_old: np.ndarray,
        h_o_old: np.ndarray,
        q_linear_new: np.ndarray,
        dt: float,
        mdot_new: float,
    ) -> dict[str, np.ndarray]:
        q_vol = q_linear_new / self.fuel_area
        g_flux = mdot_new / self.a_flow

        t_s = t_s_old.copy()
        t_g = t_g_old.copy()
        h_o = h_o_old.copy()

        h_in = np.concatenate(([self.h_inlet], h_o[:-1]))
        t_b = self.water.t_from_h(0.5 * (h_in + h_o))
        rho_b, _, _, _ = self.water.properties_from_t(t_b)
        h_c = self.water.h_conv_dittus_boelter(t_b, g_flux, self.d_h)

        for _ in range(15):
            ks = np.empty((self.n_z, self.n_r))
            ks[:, : self.n_rf] = k_uo2(t_s[:, : self.n_rf])
            ks[:, self.n_rf :] = k_zirc4(t_s[:, self.n_rf :])
            hg = k_he(t_g) / self.gap_w

            cap = np.empty((self.n_z, self.n_r))
            cap[:, : self.n_rf] = RHO_UO2 * cp_uo2(t_s[:, : self.n_rf]) * self.vol_cells[:, : self.n_rf] / dt
            cap[:, self.n_rf :] = RHO_ZIRC4 * cp_zirc4(t_s[:, self.n_rf :]) * self.vol_cells[:, self.n_rf :] / dt

            t_new, g_gap, rhf, rhc, g_out = self._assemble_and_solve_solid(
                ks, hg, h_c, t_b, q_vol, cap=cap, t_old=t_s_old
            )
            diff_t = float(np.max(np.abs(t_new - t_s)))
            t_s = t_new

            qg = g_gap * (t_s[:, self.n_rf - 1] - t_s[:, self.n_rf])
            t_fs = t_s[:, self.n_rf - 1] - qg * rhf
            t_ci = t_s[:, self.n_rf] + qg * rhc
            t_g = 0.5 * (t_fs + t_ci)
            q_wall = g_out * (t_s[:, -1] - t_b)

            # Implicit monotone upwind update for coolant cell-outlet enthalpies
            h_o_new = np.empty(self.n_z)
            h_prev = self.h_inlet
            for j in range(self.n_z):
                m_cell_dt = self.a_flow * rho_b[j] * self.dz[j] / dt
                h_o_new[j] = (m_cell_dt * h_o_old[j] + mdot_new * h_prev + q_wall[j]) / (m_cell_dt + mdot_new)
                h_prev = h_o_new[j]

            h_in_new = np.concatenate(([self.h_inlet], h_o_new[:-1]))
            t_b_new = self.water.t_from_h(0.5 * (h_in_new + h_o_new))
            diff_tb = float(np.max(np.abs(t_b_new - t_b)))

            h_o = h_o_new
            t_b = t_b_new
            rho_b, _, _, _ = self.water.properties_from_t(t_b)
            h_c = self.water.h_conv_dittus_boelter(t_b, g_flux, self.d_h)

            if max(diff_t, diff_tb) < 1e-6:
                break

        t_cl = (9.0 * t_s[:, 0] - t_s[:, 1]) / 8.0
        t_dopp = (4.0 / 9.0) * t_cl + (5.0 / 9.0) * t_fs
        t_co = t_b + q_wall / (h_c * self.af_c_out)
        return {
            "t_solid": t_s,
            "t_gap": t_g,
            "h_out": h_o,
            "t_b": t_b,
            "rho_b": rho_b,
            "t_cl": t_cl,
            "t_fs": t_fs,
            "t_dopp": t_dopp,
            "t_co": t_co,
        }

    def _step_kinetics(
        self,
        phi1_old: np.ndarray,
        phi2_old: np.ndarray,
        c_old: np.ndarray,
        t_dopp: np.ndarray,
        rho_m: np.ndarray,
        rho_ext: float,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        xs = self.xs_model.evaluate(t_dopp, rho_m)
        scale_f = 1.0 / (self.k_eff_0 * (1.0 - rho_ext))
        nsf1 = xs["nSf1"] * scale_f
        nsf2 = xs["nSf2"] * scale_f

        a1 = _build_1g_diffusion_matrix(xs["D1"], xs["Sa1"] + xs["S12"], self.dz, bc=self.bc)
        a2 = _build_1g_diffusion_matrix(xs["D2"], xs["Sa2"], self.dz, bc=self.bc)

        chi_eff = (1.0 - BETA_TOT) + float(np.sum((LAMBDA_I * dt / (1.0 + LAMBDA_I * dt)) * BETA_I))
        m11 = a1 + diags(self.dz / (V_FAST * dt) - chi_eff * nsf1 * self.dz, 0)
        m12 = diags(-chi_eff * nsf2 * self.dz, 0)
        m21 = diags(-xs["S12"] * self.dz, 0)
        m22 = a2 + diags(self.dz / (V_THERMAL * dt), 0)
        mat = bmat([[m11, m12], [m21, m22]], format="csc")

        delayed_src = np.sum((LAMBDA_I[:, None] / (1.0 + LAMBDA_I[:, None] * dt)) * c_old, axis=0) * self.dz
        rhs = np.concatenate(
            [
                (self.dz / (V_FAST * dt)) * phi1_old + delayed_src,
                (self.dz / (V_THERMAL * dt)) * phi2_old,
            ]
        )

        sol = spsolve(mat, rhs)
        phi1_new = sol[: self.n_z]
        phi2_new = sol[self.n_z :]

        sf_new = nsf1 * phi1_new + nsf2 * phi2_new
        c_new = (c_old + dt * BETA_I[:, None] * sf_new[None, :]) / (1.0 + LAMBDA_I[:, None] * dt)
        q_linear_new = self.a_cell * self.xs_model.kappa_over_nu * (
            xs["nSf1"] * phi1_new + xs["nSf2"] * phi2_new
        )
        return phi1_new, phi2_new, c_new, q_linear_new

    def _decompose_reactivity_pcm(
        self,
        t_dopp: np.ndarray,
        rho_m: np.ndarray,
        rho_ext: float,
    ) -> tuple[float, float, float]:
        """Exact static reactivity decomposition [pcm] relative to critical steady state."""
        k_d = solve_steady_neutronics(
            t_dopp, self.th0["rho_b"], geom=self.geom, cond=self.cond,
            xs_model=self.xs_model, bc=self.bc, tol_k=1e-9, tol_f=1e-8
        ).k_eff
        k_m = solve_steady_neutronics(
            self.th0["t_dopp"], rho_m, geom=self.geom, cond=self.cond,
            xs_model=self.xs_model, bc=self.bc, tol_k=1e-9, tol_f=1e-8
        ).k_eff
        k_both = solve_steady_neutronics(
            t_dopp, rho_m, geom=self.geom, cond=self.cond,
            xs_model=self.xs_model, bc=self.bc, tol_k=1e-9, tol_f=1e-8
        ).k_eff

        rho_d = (1.0 / self.k_eff_0 - 1.0 / k_d) * 1e5
        rho_m_fb = (1.0 / self.k_eff_0 - 1.0 / k_m) * 1e5
        rho_net = rho_ext * 1e5 + (1.0 / self.k_eff_0 - 1.0 / k_both) * 1e5
        return rho_d, rho_m_fb, rho_net

    def run(
        self,
        name: str,
        t_grid: np.ndarray,
        rho_ext_fn: Callable[[float], float],
        mdot_rel_fn: Callable[[float], float],
        track_reactivity: bool = True,
    ) -> TransientResult:
        """March coupled space-time kinetics and 2D TH forward on t_grid."""
        t0_wall = time.perf_counter()

        th_cur = {k: v.copy() for k, v in self.th0.items()}
        p1, p2, c = self.phi1_0.copy(), self.phi2_0.copy(), self.c0.copy()
        q_cur = self.q0.copy()

        n_steps = len(t_grid)
        p_rel = np.empty(n_steps)
        t_cl_max = np.empty(n_steps)
        t_fs_max = np.empty(n_steps)
        t_co_max = np.empty(n_steps)
        t_out = np.empty(n_steps)
        ao_arr = np.empty(n_steps)
        ppf_arr = np.empty(n_steps)
        mdot_rel = np.empty(n_steps)
        rho_ext_pcm = np.empty(n_steps)
        rho_d_pcm = np.zeros(n_steps)
        rho_m_pcm = np.zeros(n_steps)
        rho_net_pcm = np.zeros(n_steps)

        def record(i: int, t_val: float, q_vec: np.ndarray, th_d: dict[str, np.ndarray], re: float, mr: float) -> None:
            p_slice = q_vec * self.dz
            p_tot = float(np.sum(p_slice))
            p_bot = float(np.sum(p_slice[self.z < 0.5 * self.height]))
            p_top = float(np.sum(p_slice[self.z >= 0.5 * self.height]))

            p_rel[i] = p_tot / self.pin_power
            t_cl_max[i] = float(np.max(th_d["t_cl"]))
            t_fs_max[i] = float(np.max(th_d["t_fs"]))
            t_co_max[i] = float(np.max(th_d["t_co"]))
            t_out[i] = float(self.water.t_from_h(th_d["h_out"][-1]))
            ao_arr[i] = (p_top - p_bot) / p_tot * 100.0
            ppf_arr[i] = float(np.max(q_vec) / (p_tot / self.height))
            mdot_rel[i] = mr
            rho_ext_pcm[i] = re * 1e5
            if track_reactivity and i > 0:
                rd, rm, rn = self._decompose_reactivity_pcm(th_d["t_dopp"], th_d["rho_b"], re)
                rho_d_pcm[i], rho_m_pcm[i], rho_net_pcm[i] = rd, rm, rn

        record(0, float(t_grid[0]), q_cur, th_cur, 0.0, 1.0)
        q_snapshots = {"t=0.00 s": q_cur.copy()}
        peak_p_val = 1.0
        peak_q_snap = q_cur.copy()
        peak_t_val = 0.0
        max_h_cool = float(np.max(th_cur["h_out"]))

        for step in range(1, n_steps):
            t_now = float(t_grid[step])
            dt = t_now - float(t_grid[step - 1])
            re = float(rho_ext_fn(t_now))
            mr = float(mdot_rel_fn(t_now))
            mdot_now = self.mdot_0 * mr

            td_it = th_cur["t_dopp"]
            rb_it = th_cur["rho_b"]
            p_prev = float(np.sum(q_cur * self.dz))

            for sub in range(10):
                p1_n, p2_n, c_n, q_n = self._step_kinetics(p1, p2, c, td_it, rb_it, re, dt)
                th_n = self._step_th(
                    th_cur["t_solid"], th_cur["t_gap"], th_cur["h_out"], q_n, dt, mdot_now
                )
                p_cur = float(np.sum(q_n * self.dz))
                if (
                    sub > 0
                    and float(np.max(np.abs(th_n["t_dopp"] - td_it))) < 1e-4
                    and abs(p_cur - p_prev) / max(p_prev, 1.0) < 1e-6
                ):
                    break
                p_prev = p_cur
                td_it = th_n["t_dopp"]
                rb_it = th_n["rho_b"]

            p1, p2, c, q_cur, th_cur = p1_n, p2_n, c_n, q_n, th_n
            max_h_cool = max(max_h_cool, float(np.max(th_cur["h_out"])))
            record(step, t_now, q_cur, th_cur, re, mr)

            if p_rel[step] > peak_p_val:
                peak_p_val = float(p_rel[step])
                peak_q_snap = q_cur.copy()
                peak_t_val = t_now

        if peak_t_val > 0.0:
            q_snapshots[f"Peak (t={peak_t_val:.2f} s)"] = peak_q_snap
        q_snapshots[f"End (t={t_grid[-1]:.1f} s)"] = q_cur.copy()

        bulk_subcooled = max_h_cool < float(self.water.h_grid[-1])
        elapsed = time.perf_counter() - t0_wall
        return TransientResult(
            name=name,
            t=t_grid.copy(),
            p_rel=p_rel,
            t_cl_max=t_cl_max,
            t_fs_max=t_fs_max,
            t_co_max=t_co_max,
            t_out=t_out,
            axial_offset_pct=ao_arr,
            ppf_axial=ppf_arr,
            mdot_rel=mdot_rel,
            rho_ext_pcm=rho_ext_pcm,
            rho_doppler_pcm=rho_d_pcm,
            rho_mod_pcm=rho_m_pcm,
            rho_net_pcm=rho_net_pcm,
            z=self.z.copy(),
            q_snapshots=q_snapshots,
            t_sat=self.water.t_sat,
            wall_time_s=elapsed,
            bulk_subcooled=bulk_subcooled,
        )


def save_transient_csv(res: TransientResult, path: Path) -> None:
    """Save full time-history of a transient scenario to CSV."""
    header = (
        "t_s,P_rel,T_CL_max_K,T_fuel_surf_max_K,T_clad_out_max_K,T_coolant_out_K,"
        "axial_offset_pct,ppf_axial,mdot_rel,rho_ext_pcm,rho_doppler_pcm,rho_mod_pcm,rho_net_pcm"
    )
    data = np.column_stack(
        [
            res.t,
            res.p_rel,
            res.t_cl_max,
            res.t_fs_max,
            res.t_co_max,
            res.t_out,
            res.axial_offset_pct,
            res.ppf_axial,
            res.mdot_rel,
            res.rho_ext_pcm,
            res.rho_doppler_pcm,
            res.rho_mod_pcm,
            res.rho_net_pcm,
        ]
    )
    np.savetxt(path, data, delimiter=",", header=header, comments="", fmt="%.6e")


def plot_ria(res: TransientResult, out_path: Path) -> None:
    """Generate 2x2 publication-quality RIA figure."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6), dpi=160)

    # (a) Relative power
    ax = axes[0, 0]
    ax.plot(res.t, res.p_rel, color="#d62728", lw=2.2)
    idx_pk = int(np.argmax(res.p_rel))
    ax.plot(res.t[idx_pk], res.p_rel[idx_pk], "ko", ms=5)
    ax.annotate(
        f"Peak = {res.p_rel[idx_pk]:.2f}x\n(t = {res.t[idx_pk]:.2f} s)",
        xy=(res.t[idx_pk], res.p_rel[idx_pk]),
        xytext=(res.t[idx_pk] + 0.65, res.p_rel[idx_pk] * 0.85),
        arrowprops=dict(arrowstyle="->", color="black", lw=1.0),
        fontsize=8.5,
    )
    ax.set_xlabel("Time $t$ [s]")
    ax.set_ylabel("Relative Power $P(t)/P_0$ [-]")
    ax.set_title("(a) Reactor Power Pulse (+0.80$ Ramp, No SCRAM)")
    ax.grid(True, alpha=0.3)

    # (b) Reactivity decomposition
    ax = axes[0, 1]
    ax.axhline(0.0, color="black", ls=":", lw=0.9)
    ax.plot(res.t, res.rho_ext_pcm, "--", color="#555555", lw=1.7, label=r"External $\rho_{\mathrm{ext}}$")
    ax.plot(res.t, res.rho_doppler_pcm, "-", color="#1f77b4", lw=2.0, label=r"Doppler $\rho_D$")
    ax.plot(res.t, res.rho_mod_pcm, "-", color="#2ca02c", lw=2.0, label=r"Moderator $\rho_{\mathrm{mod}}$")
    ax.plot(res.t, res.rho_net_pcm, "-", color="#d62728", lw=2.2, label=r"Net $\rho_{\mathrm{net}}$")
    ax.set_xlabel("Time $t$ [s]")
    ax.set_ylabel("Reactivity [pcm]")
    ax.set_title("(b) Reactivity Feedback Decomposition")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8.0, framealpha=0.92)

    # (c) Temperatures (dual axis for fuel vs clad/coolant clarity)
    ax = axes[1, 0]
    ax_r = ax.twinx()
    l1 = ax.plot(res.t, res.t_cl_max, "-", color="#1f77b4", lw=2.2, label="Max Fuel Centerline $T_{CL}$ (left)")
    l2 = ax_r.plot(res.t, res.t_co_max, "-", color="#2ca02c", lw=2.0, label="Max Clad Outer $T_{c,o}$ (right)")
    l3 = ax_r.plot(res.t, res.t_out, "-", color="#d62728", lw=1.9, label="Coolant Exit $T_{\\mathrm{out}}$ (right)")
    l4 = ax_r.axhline(res.t_sat, color="gray", ls=":", lw=1.2, label=f"$T_{{sat}}$ = {res.t_sat:.1f} K")
    ax.set_xlabel("Time $t$ [s]")
    ax.set_ylabel("Fuel Centerline Temperature [K]", color="#1f77b4")
    ax_r.set_ylabel("Clad / Coolant Temperature [K]", color="#2ca02c")
    ax.set_title("(c) Thermal Response & Subcooling Margin")
    ax.grid(True, alpha=0.3)
    lines = l1 + l2 + l3 + [l4]
    ax.legend(lines, [l.get_label() for l in lines], loc="lower right", fontsize=7.6, framealpha=0.92)

    # (d) Axial power snapshots
    ax = axes[1, 1]
    colors = ["#444444", "#d62728", "#1f77b4"]
    styles = ["--", "-", "-."]
    for (lbl, q_vec), c, ls in zip(res.q_snapshots.items(), colors, styles):
        ax.plot(res.z, q_vec / 1e3, linestyle=ls, color=c, lw=2.1, label=lbl)
    ax.set_xlabel("Axial Elevation $z$ [m]")
    ax.set_ylabel("Linear Heat Rate $q'(z,t)$ [kW/m]")
    ax.set_title("(d) Space-Time Axial Power Snapshots")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8.2, framealpha=0.92)

    fig.suptitle("PWR Fuel Pin RIA Transient (+0.80$ / +520 pcm over 0.1 s, Un-scrammed)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_lofa(res: TransientResult, out_path: Path) -> None:
    """Generate 2x2 publication-quality Partial LOFA figure."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6), dpi=160)

    # (a) Flow coastdown & inherent power self-regulation
    ax = axes[0, 0]
    ax.plot(res.t, res.mdot_rel, "--", color="#1f77b4", lw=2.1, label="Relative Mass Flux $G(t)/G_0$")
    ax.plot(res.t, res.p_rel, "-", color="#d62728", lw=2.3, label="Relative Power $P(t)/P_0$")
    ax.set_xlabel("Time $t$ [s]")
    ax.set_ylabel("Normalized Value [-]")
    ax.set_title("(a) Pump Coastdown & Inherent Power Self-Regulation")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8.4, framealpha=0.92)

 # (b) Reactivity feedback decomposition
    ax = axes[0, 1]
    ax.axhline(0.0, color="black", ls=":", lw=0.9)
    ax.plot(t := res.t, res.rho_mod_pcm, "-", color="#2ca02c", lw=2.1, label=r"Moderator $\rho_{\mathrm{mod}}$ (negative)")
    ax.plot(t, res.rho_doppler_pcm, "-", color="#1f77b4", lw=2.1, label=r"Doppler $\rho_D$ (positive as fuel cools)")
    ax.plot(t, res.rho_net_pcm, "-", color="#d62728", lw=2.2, label=r"Net $\rho_{\mathrm{net}}$")
    ax.set_xlabel("Time $t$ [s]")
    ax.set_ylabel("Reactivity [pcm]")
    ax.set_title("(b) Competing Moderator & Doppler Feedbacks")
    ax.set_ylim(-138.0, 130.0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.64), fontsize=7.5, framealpha=0.94)

    # (c) Fuel cooling vs clad/coolant heating
    ax = axes[1, 0]
    ax_r = ax.twinx()
    l1 = ax.plot(res.t, res.t_cl_max, "-", color="#1f77b4", lw=2.2, label="Max Fuel Centerline $T_{CL}$ (left)")
    l2 = ax_r.plot(res.t, res.t_co_max, "-", color="#2ca02c", lw=2.1, label="Max Clad Outer $T_{c,o}$ (right)")
    l3 = ax_r.plot(res.t, res.t_out, "-", color="#d62728", lw=2.0, label="Coolant Exit $T_{\\mathrm{out}}$ (right)")
    l4 = ax_r.axhline(res.t_sat, color="gray", ls=":", lw=1.2, label=f"$T_{{sat}}$ = {res.t_sat:.1f} K")
    ax.set_xlabel("Time $t$ [s]")
    ax.set_ylabel("Fuel Centerline Temperature [K]", color="#1f77b4")
    ax_r.set_ylabel("Clad / Coolant Temperature [K]", color="#2ca02c")
    ax.set_title("(c) Fuel Cooling vs. Clad Thermal Margin Erosion")
    ax.set_ylim(1585.0, 1680.0)
    ax_r.set_ylim(600.5, 639.0)
    ax.grid(True, alpha=0.3)
    lines = l1 + l2 + l3 + [l4]
    ax_r.legend(
        lines,
        [l.get_label() for l in lines],
        loc="upper right",
        bbox_to_anchor=(0.99, 0.99),
        fontsize=7.4,
        framealpha=0.94,
    )
    
    # (d) Axial Offset evolution & power shift
    ax = axes[1, 1]
    ax.plot(res.t, res.axial_offset_pct, "-", color="#9467bd", lw=2.3, label="Axial Offset AO(t)")
    ax.set_xlabel("Time $t$ [s]")
    ax.set_ylabel("Axial Offset AO [%]")
    ax.set_title("(d) Downward Axial Power Tilt During Coastdown")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8.4, framealpha=0.92)

    fig.suptitle("PWR Fuel Pin Partial LOFA (2-of-4 Pump Coastdown to 62%, Un-scrammed)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parent.parent
    results_dir = repo_root / "results"
    figures_dir = repo_root / "figures"
    results_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(exist_ok=True)

    solver = CoupledTransientSolver()
    print(
        f"Initialized Exact Critical Steady State: k_eff_0={solver.k_eff_0:.7f} | "
        f"max T_CL={np.max(solver.th0['t_cl']):.2f} K | AO={solver.n0.axial_offset_pct:+.2f}% | "
        f"T_sat={solver.water.t_sat:.2f} K | beta_eff={BETA_TOT*1e5:.1f} pcm"
    )

    # 1. Null Transient Verification (5 s)
    t_null = np.linspace(0.0, 5.0, 51)
    res_null = solver.run(
        "Null_Transient",
        t_null,
        rho_ext_fn=lambda t: 0.0,
        mdot_rel_fn=lambda t: 1.0,
        track_reactivity=False,
    )

    # 2. RIA (+0.80 $ ramp from t=0.1 to 0.2 s, un-scrammed, 0 to 5 s)
    t_ria = np.unique(
        np.concatenate(
            [
                np.linspace(0.0, 0.1, 11),
                np.linspace(0.1, 0.5, 81),   # dt = 5 ms during fast pulse
                np.linspace(0.5, 2.0, 61),   # dt = 25 ms
                np.linspace(2.0, 5.0, 31),   # dt = 100 ms
            ]
        )
    )
    res_ria = solver.run(
        "RIA_0.80dollar_ATWS",
        t_ria,
        rho_ext_fn=lambda t: 0.0 if t <= 0.1 else 0.80 * BETA_TOT * min((t - 0.1) / 0.1, 1.0),
        mdot_rel_fn=lambda t: 1.0,
        track_reactivity=True,
    )

    # 3. Partial LOFA (2-of-4 pump coastdown to 62% flow, tau=3 s, starting t=0.5 s, un-scrammed)
    t_lofa = np.unique(
        np.concatenate(
            [
                np.linspace(0.0, 0.5, 6),
                np.linspace(0.5, 5.0, 46),
                np.linspace(5.0, 15.0, 51),
            ]
        )
    )
    res_lofa = solver.run(
        "Partial_LOFA_62pct_ATWS",
        t_lofa,
        rho_ext_fn=lambda t: 0.0,
        mdot_rel_fn=lambda t: 1.0 if t <= 0.5 else 0.62 + 0.38 / (1.0 + (t - 0.5) / 3.0),
        track_reactivity=True,
    )

    print("\n=== Coupled Transient Benchmark Summary ===")
    summary_rows = []
    for r in [res_null, res_ria, res_lofa]:
        print(
            f"  {r.name:24s} | wall={r.wall_time_s:5.2f} s | "
            f"P_rel={np.min(r.p_rel):.4f}..{np.max(r.p_rel):.4f} (end={r.p_rel[-1]:.4f}) | "
            f"T_CL_max={np.max(r.t_cl_max):7.2f} K (end={r.t_cl_max[-1]:7.2f} K) | "
            f"T_co_max={np.max(r.t_co_max):6.2f} K | T_out_max={np.max(r.t_out):6.2f} K | "
            f"AO={r.axial_offset_pct[0]:+.2f}%->{r.axial_offset_pct[-1]:+.2f}% | subcooled={r.bulk_subcooled}"
        )
        summary_rows.append(
            f"{r.name},{len(r.t)-1},{r.wall_time_s:.3f},{np.min(r.p_rel):.6f},"
            f"{np.max(r.p_rel):.6f},{r.p_rel[-1]:.6f},{r.t_cl_max[0]:.3f},"
            f"{np.max(r.t_cl_max):.3f},{r.t_cl_max[-1]:.3f},{np.max(r.t_co_max):.3f},"
            f"{np.max(r.t_out):.3f},{r.axial_offset_pct[0]:.3f},{r.axial_offset_pct[-1]:.3f},{r.bulk_subcooled}"
        )

    # Save CSVs and figures
    save_transient_csv(res_ria, results_dir / "transient_ria_history.csv")
    save_transient_csv(res_lofa, results_dir / "transient_lofa_history.csv")
    (results_dir / "transient_summary.csv").write_text(
        "scenario,steps,wall_time_s,P_rel_min,P_rel_max,P_rel_end,T_CL_init_K,"
        "T_CL_max_K,T_CL_end_K,T_clad_out_max_K,T_coolant_out_max_K,AO_init_pct,AO_end_pct,bulk_subcooled\n"
        + "\n".join(summary_rows)
        + "\n",
        encoding="utf-8",
    )

    plot_ria(res_ria, figures_dir / "transient_ria.png")
    plot_lofa(res_lofa, figures_dir / "transient_lofa.png")
    print("\nSaved CSVs to results/ and figures to figures/transient_ria.png & transient_lofa.png")