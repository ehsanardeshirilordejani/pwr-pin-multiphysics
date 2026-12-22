"""
Benchmark geometry, operating conditions, and numerical mesh settings
for a standard Westinghouse 17x17 PWR single fuel pin (SI units).
"""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class PinGeometry:
    """Standard Westinghouse 17x17 PWR fuel pin dimensions [m]."""

    r_fuel: float = 0.004096      # UO2 pellet outer radius (0.4096 cm)
    r_clad_in: float = 0.004180   # Zircaloy-4 cladding inner radius (0.4180 cm)
    r_clad_out: float = 0.004750  # Zircaloy-4 cladding outer radius (0.4750 cm)
    pitch: float = 0.01260        # Lattice pin pitch (1.260 cm)
    height: float = 3.6576        # Active fuel height (365.76 cm / 144 in)

    @property
    def gap_thickness(self) -> float:
        return self.r_clad_in - self.r_fuel

    @property
    def clad_thickness(self) -> float:
        return self.r_clad_out - self.r_clad_in

    @property
    def flow_area(self) -> float:
        return self.pitch**2 - math.pi * self.r_clad_out**2

    @property
    def wetted_perimeter(self) -> float:
        return 2.0 * math.pi * self.r_clad_out

    @property
    def hydraulic_diameter(self) -> float:
        return 4.0 * self.flow_area / self.wetted_perimeter


@dataclass(frozen=True)
class OperatingConditions:
    """Nominal steady-state single-phase PWR pin conditions (SI units)."""

    pressure: float = 15.5e6       # System pressure [Pa] (15.5 MPa)
    t_inlet: float = 565.0         # Coolant inlet temperature [K]
    mass_flux: float = 3500.0      # Coolant mass flux [kg/(m^2*s)]
    pin_power: float = 66945.0     # Nominal rod power [W] (~18.3 kW/m average)
    gap_model: str = "he_conduction"  # "he_conduction" or "constant"
    h_gap_constant: float = 10000.0   # Used if gap_model == "constant" [W/(m^2*K)]
    conv_corr: str = "gnielinski"     # "dittus_boelter" or "gnielinski"


@dataclass(frozen=True)
class MeshConfig:
    """Baseline structured mesh counts for the (r, z) thermal-hydraulics solver."""

    n_r_fuel: int = 10   # Radial control volumes in UO2 pellet
    n_r_clad: int = 4    # Radial control volumes in Zircaloy-4 cladding
    n_z: int = 40        # Axial control volumes along active height


DEFAULT_GEOM = PinGeometry()
DEFAULT_COND = OperatingConditions()
DEFAULT_MESH = MeshConfig()