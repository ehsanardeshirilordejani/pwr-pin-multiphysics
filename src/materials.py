"""
Temperature-dependent thermophysical properties for PWR fuel pin materials
and IAPWS-97 pressurized water properties (all inputs/outputs in SI units).
"""

import math
import numpy as np
from iapws import IAPWS97


# Nominal fresh solid densities [kg/m^3] (for transient storage terms)
RHO_UO2_95TD = 10420.0   # ~95% theoretical density UO2
RHO_ZIRC4 = 6550.0


def k_uo2_fink(temperature):
    """
    Thermal conductivity of fresh 95% TD solid UO2 [W/(m*K)]
    using the Fink (2000) correlation (valid up to melting ~3113 K).
    """
    t_arr = np.asarray(temperature, dtype=float)
    if np.any(t_arr <= 0.0):
        raise ValueError("Temperature [K] must be strictly positive.")
    t = t_arr / 1000.0
    k = 100.0 / (7.5408 + 17.692 * t + 3.6142 * t**2) + (
        6400.0 / (t**2.5)
    ) * np.exp(-16.35 / t)
    return float(k) if np.ndim(temperature) == 0 else k


def k_zirc4(temperature):
    """
    Thermal conductivity of Zircaloy-4 cladding [W/(m*K)]
    using the MATPRO polynomial correlation (~300–1800 K).
    """
    t_arr = np.asarray(temperature, dtype=float)
    if np.any(t_arr <= 0.0):
        raise ValueError("Temperature [K] must be strictly positive.")
    k = (
        7.51
        + 2.09e-2 * t_arr
        - 1.45e-5 * t_arr**2
        + 7.67e-9 * t_arr**3
    )
    return float(k) if np.ndim(temperature) == 0 else k


def k_helium(temperature):
    """
    Thermal conductivity of pure helium fill gas [W/(m*K)]
    using the MATPRO power-law correlation.
    """
    t_arr = np.asarray(temperature, dtype=float)
    if np.any(t_arr <= 0.0):
        raise ValueError("Temperature [K] must be strictly positive.")
    k = 2.639e-3 * (t_arr**0.7085)
    return float(k) if np.ndim(temperature) == 0 else k


def h_gap(t_gap: float, gap_thickness: float, mode: str = "he_conduction", h_const: float = 10000.0) -> float:
    """
    Effective fuel-cladding gap conductance [W/(m^2*K)].
    Baseline "he_conduction" mode accounts for gas conduction across the
    cold gap width only (neglecting radiation and gap closure).
    """
    if mode == "constant":
        return float(h_const)
    if mode == "he_conduction":
        if gap_thickness <= 0.0:
            raise ValueError("gap_thickness must be positive.")
        return float(k_helium(t_gap) / gap_thickness)
    raise ValueError(f"Unknown gap model: {mode}")


def t_sat_water(pressure_pa: float) -> float:
    """Saturation temperature of water [K] at given pressure [Pa]."""
    return float(IAPWS97(P=pressure_pa / 1e6, x=0).T)


def water_props_from_t(temperature_k: float, pressure_pa: float = 15.5e6) -> dict:
    """Return IAPWS-97 liquid water properties [SI] at (P, T)."""
    w = IAPWS97(P=pressure_pa / 1e6, T=temperature_k)
    return {
        "T": float(w.T),
        "rho": float(w.rho),         # kg/m^3
        "h": float(w.h) * 1e3,       # J/kg
        "cp": float(w.cp) * 1e3,     # J/(kg*K)
        "mu": float(w.mu),           # Pa*s
        "k": float(w.k),             # W/(m*K)
    }


def water_props_from_h(enthalpy_j_kg: float, pressure_pa: float = 15.5e6) -> dict:
    """Return IAPWS-97 water properties [SI] at (P, h)."""
    w = IAPWS97(P=pressure_pa / 1e6, h=enthalpy_j_kg / 1e3)
    return {
        "T": float(w.T),
        "rho": float(w.rho),
        "h": float(w.h) * 1e3,
        "cp": float(w.cp) * 1e3,
        "mu": float(w.mu),
        "k": float(w.k),
    }


def h_conv_water(
    mass_flux: float,
    d_h: float,
    mu: float,
    cp: float,
    k: float,
    correlation: str = "gnielinski",
) -> float:
    """
    Single-phase turbulent forced convection heat transfer coefficient [W/(m^2*K)].
    Supports "dittus_boelter" (heating, n=0.4) and "gnielinski" (1976).
    """
    re = mass_flux * d_h / mu
    pr = mu * cp / k

    if correlation == "dittus_boelter":
        nu = 0.023 * (re**0.8) * (pr**0.4)
    elif correlation == "gnielinski":
        if re <= 3000.0:
            raise ValueError(f"Gnielinski requires Re > 3000 (got {re:.1f}).")
        f_darcy = (0.790 * math.log(re) - 1.64) ** (-2)
        nu = (
            (f_darcy / 8.0)
            * (re - 1000.0)
            * pr
            / (1.0 + 12.7 * math.sqrt(f_darcy / 8.0) * (pr ** (2.0 / 3.0) - 1.0))
        )
    else:
        raise ValueError(f"Unknown convection correlation: {correlation}")

    return float(nu * k / d_h)


if __name__ == "__main__":
    from config import DEFAULT_GEOM, DEFAULT_COND

    p = DEFAULT_COND.pressure
    t_in = DEFAULT_COND.t_inlet
    w_in = water_props_from_t(t_in, p)
    h_c_db = h_conv_water(
        DEFAULT_COND.mass_flux, DEFAULT_GEOM.hydraulic_diameter,
        w_in["mu"], w_in["cp"], w_in["k"], "dittus_boelter"
    )
    h_c_gn = h_conv_water(
        DEFAULT_COND.mass_flux, DEFAULT_GEOM.hydraulic_diameter,
        w_in["mu"], w_in["cp"], w_in["k"], "gnielinski"
    )

    print("=== Geometry Check ===")
    print(f"Flow area:          {DEFAULT_GEOM.flow_area * 1e4:.4f} cm^2")
    print(f"Hydraulic diameter: {DEFAULT_GEOM.hydraulic_diameter * 1e2:.4f} cm")
    print(f"Gap thickness:      {DEFAULT_GEOM.gap_thickness * 1e6:.1f} um")

    print("\n=== Material Properties Check ===")
    print(f"k_UO2(1000 K):      {k_uo2_fink(1000.0):.3f} W/(m*K)")
    print(f"k_Zirc4(600 K):     {k_zirc4(600.0):.3f} W/(m*K)")
    print(f"h_gap(He, 800 K):   {h_gap(800.0, DEFAULT_GEOM.gap_thickness):.1f} W/(m^2*K)")

    print("\n=== Coolant Inlet Check (15.5 MPa, 565 K) ===")
    print(f"T_sat(15.5 MPa):    {t_sat_water(p):.2f} K")
    print(f"rho_in:             {w_in['rho']:.2f} kg/m^3")
    print(f"cp_in:              {w_in['cp']:.1f} J/(kg*K)")
    print(f"h_conv (D-B):       {h_c_db:.0f} W/(m^2*K)")
    print(f"h_conv (Gnielinski):{h_c_gn:.0f} W/(m^2*K)")