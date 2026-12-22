# \# Coupled Neutronics–Thermal-Hydraulics Multiphysics Solver for a PWR Fuel Pin

# 

# A first-principles, modular Python multiphysics solver for steady-state and transient analysis of a Westinghouse 17×17 Pressurized Water Reactor (PWR) fuel pin. The framework couples a \*\*2D axisymmetric $(r,z)$ finite-volume thermal-hydraulics model\*\* (with temperature-dependent $\\text{UO}\_2$, helium gap, and Zircaloy-4 properties plus `IAPWS-97` subcooled water at 15.5 MPa) to a \*\*1D axial two-group neutron diffusion and 6-group space-time kinetics solver\*\* with Doppler ($\\sqrt{T\_f}$) and moderator density ($\\rho\_m$) reactivity feedback.

# 

# The thermal-hydraulics core is independently verified against an analytical constant-$k$ solution and a 2D axisymmetric Finite Element Method (FEM) reference model built in \*\*COMSOL Multiphysics 6.2\*\*.

# 

# \---

# 

# \## Key Capabilities

# 

# \* \*\*2D Axisymmetric Fuel-Pin Thermal-Hydraulics (`src/thermal\_hydraulics.py`):\*\* Sparse FVM conduction in $\\text{UO}\_2$ pellet (Fink 2000), helium gap conductance, and Zircaloy-4 cladding (MATPRO) coupled to a 1D single-phase coolant channel using `IAPWS-97` steam tables and Dittus–Boelter convection.

# \* \*\*COMSOL Multiphysics 6.2 Cross-Verification (`tests/verify\_comsol.py`):\*\* Mesh-refinement study confirming exact second-order radial convergence ($p = 2.000$) and $<0.03\\%$ peak centerline temperature discrepancy against a 2,400-element mapped FEM reference.

# \* \*\*1D Two-Group Neutron Diffusion (`src/neutronics.py`):\*\* FVM eigenvalue solver accelerated with \*\*Wielandt shift\*\* (\~19 iterations from a flat guess), supporting zero-flux and Marshak vacuum boundary conditions, verified to $0.013\\text{ pcm}$ against analytical two-group slab theory ($p = 2.000$).

# \* \*\*Steady-State Multiphysics Coupling Benchmark (`src/coupling.py`):\*\* Direct comparison of unrelaxed Picard ($\\omega = 1.0$), fixed under-relaxed Picard ($\\omega = 0.5, 0.6$), dynamic \*\*Aitken's $\\Delta^2$\*\*, and \*\*Anderson Acceleration (`AA(m=3)`)\*\*—demonstrating $2.0\\times$ to $2.9\\times$ iteration and wall-time reduction.

# \* \*\*Implicit Space-Time Transients (`src/transient.py`):\*\* Vectorized Backward-Euler solver with 6-group Keepin delayed neutrons ($^{235}\\text{U}$) and pre-tabulated `IAPWS-97` water properties, simulating a \*\*Null Transient\*\* equilibrium test, an un-scrammed \*\*Reactivity Insertion Accident (RIA, +0.80\\$)\*\*, and an un-scrammed \*\*Partial Loss of Flow Accident (LOFA, 2-of-4 pump coastdown to 62%)\*\* with full reactivity feedback decomposition.

# 

# \---

# 

# \## Reference PWR Pin Specifications

# 

# | Parameter | Value |

# | :--- | :--- |

# | Fuel pellet outer radius ($r\_f$) | `4.096 mm` |

# | Cladding inner / outer radius ($r\_{c,i}$ / $r\_{c,o}$) | `4.180 mm` / `4.750 mm` (gap `84 µm`) |

# | Lattice pitch ($P$) / Active fuel height ($H$) | `12.60 mm` / `3.6576 m` |

# | Nominal pin thermal power ($P\_{\\text{pin}}$) | `66.945 kW` (avg. linear heat rate `18.30 kW/m`) |

# | Coolant pressure / Inlet temperature | `15.5 MPa` ($T\_{\\text{sat}} = 617.94\\text{ K}$) / `565.0 K` |

# | Nominal coolant mass flux ($G\_0$) | `3500 kg/(m²·s)` |

# | Baseline FVM mesh ($N\_{r,f} \\times N\_{r,c} \\times N\_z$) | `10 × 4 × 40` |

# | Reference feedback coefficients (HFP) | $\\alpha\_D = -2.83\\text{ pcm/K}$, $\\alpha\_\\rho = +6.57\\text{ pcm/(kg/m}^3)$, $\\text{MTC} \\approx -15.6\\text{ pcm/K}$ |

# 

# \---

# 

# \## Verification \& Benchmark Highlights

# 

# \### 1. Thermal-Hydraulics Verification vs. COMSOL Multiphysics 6.2

# 

# Cosine power profile ($q'\_{\\max} = 28.72\\text{ kW/m}$) compared against a 2,400-element mapped 2D axisymmetric FEM model in COMSOL 6.2:

# 

# | Python Mesh ($N\_{r,f}\\times N\_{r,c}\\times N\_z$) | Profile | Python Peak \[K] | COMSOL Peak \[K] | Max $\\Vert{}\\Delta T\\Vert{}$ \[K] | RMSE \[K] | Max Rel. Error |

# | :--- | :--- | :---: | :---: | :---: | :---: | :---: |

# | Baseline (`10×4×40`) | Fuel Centerline ($T\_{CL}$) | `1814.90` | `1810.14` | `5.18` | `3.14` | `0.286%` |

# | Refined (`20×6×40`) | Fuel Centerline ($T\_{CL}$) | `1810.25` | `1810.14` | `0.53` | `0.31` | `0.029%` |

# | Fine (`40×8×40`) | Fuel Centerline ($T\_{CL}$) | `1809.09` | `1810.14` | `0.64` | `0.40` | `0.035%` |

# | Baseline (`10×4×40`) | Fuel Surface ($T\_{f,s}$) | `955.84` | `956.28` | `0.43` | `0.27` | `0.045%` |

# | Baseline (`10×4×40`) | Clad Outer ($T\_{c,o}$) | `616.99` | `617.00` | `0.007` | `0.005` | `0.001%` |

# 

# !\[Python FVM vs COMSOL 6.2 Verification](figures/verification\_python\_vs\_comsol.png)

# 

# \### 2. Steady-State Coupling Acceleration \& Axial Power Shift

# 

# Coupling neutronics and thermal-hydraulics shifts the power peak downward due to the axial coolant density gradient ($\\text{AO} = -8.65\\%$) while Doppler feedback flattens the peak power ($\\text{PPF}: 1.569 \\to 1.433$), reducing peak fuel centerline temperature by \*\*`143.6 K`\*\* (`1814.90 K` $\\to$ `1671.33 K`):

# 

# | Coupling Method | Status | Iterations | Wall Time \[s] | $k\_{\\text{eff}}$ | Axial Offset \[%] | Max $T\_{CL}$ \[K] | Final Rel. Residual |

# | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |

# | Picard ($\\omega = 1.0$) | Oscillated | `35` | `28.46` | `1.0091007` | `-59.26` | `2252.58` | `9.48e-01` |

# | Picard ($\\omega = 0.6$) | Converged | `23` | `18.45` | `1.0022176` | `-8.65` | `1671.33` | `6.45e-08` |

# | Picard ($\\omega = 0.5$) | Converged | `16` | `12.42` | `1.0022176` | `-8.65` | `1671.33` | `9.61e-08` |

# | Aitken's $\\Delta^2$ (dynamic) | Converged | `11` | `9.05` | `1.0022176` | `-8.65` | `1671.33` | `9.40e-08` |

# | \*\*Anderson `AA(m=3)`\*\* | \*\*Converged\*\* | \*\*`8`\*\* | \*\*`6.24`\*\* | \*\*`1.0022176`\*\* | \*\*`-8.65`\*\* | \*\*`1671.33`\*\* | \*\*`1.38e-08`\*\* |

# 

# !\[Coupling Convergence Comparison](figures/coupling\_convergence\_comparison.png)

# !\[Coupled Steady-State Results](figures/coupled\_steady\_results.png)

# 

# \### 3. Implicit Space-Time Transient Benchmarks (Un-scrammed / ATWS)

# 

# | Scenario | Steps | Wall Time \[s] | $P/P\_0$ Range (End) | Peak / End $T\_{CL}$ \[K] | Max $T\_{c,o}$ \[K] | Max $T\_{\\text{out}}$ \[K] | $\\text{AO}$ Shift \[%] |

# | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |

# | \*\*Null Transient (5 s)\*\* | `50` | `0.31` | `1.0000 .. 1.0000` (`1.0000`) | `1670.02` / `1670.02` | `614.38` | `602.32` | `-8.68 → -8.68` |

# | \*\*RIA (+0.80\\$ / 0.1 s, 5 s)\*\* | `180` | `10.80` | `1.0000 .. 3.8642` (`1.2261`) | `2007.82` / `2007.82` | `625.74` | `610.63` | `-8.68 → -11.19` |

# | \*\*Partial LOFA (62%, 15 s)\*\* | `100` | `7.29` | `0.9017 .. 1.0000` (`0.9017`) | `1670.02` / `1591.10` | `626.12` | `612.18` | `-8.68 → -13.18` |

# 

# \* \*\*RIA:\*\* Prompt Doppler feedback (`-412.8 pcm`) arrests the `3.86×` power excursion at `t = 0.23 s` without SCRAM, keeping peak fuel centerline temperature more than `1,110 K` below the $\\text{UO}\_2$ melting limit (`\~3120 K`).

# \* \*\*Partial LOFA:\*\* Negative moderator density feedback (`-125.8 pcm`) self-regulates power down by `9.8%` while competing against positive Doppler feedback (`+114.4 pcm`) as fuel cools by `78.9 K`; bulk coolant remains subcooled (`5.8 K` margin), whereas peak cladding outer temperature rises `+8.2 K` above $T\_{\\text{sat}}$, indicating the onset of localized subcooled nucleate boiling.

# 

# !\[RIA Transient Response](figures/transient\_ria.png)

# !\[Partial LOFA Transient Response](figures/transient\_lofa.png)

# 

# \---

# 

# \## Repository Structure

# 

# ```text

# pwr-pin-multiphysics/

# ├── src/

# │   ├── \_\_init\_\_.py

# │   ├── config.py                  # Pin geometry, operating conditions, and mesh dataclasses

# │   ├── materials.py               # UO2 (Fink), Zircaloy-4 (MATPRO), He gap, IAPWS-97 water

# │   ├── thermal\_hydraulics.py      # Phase 1: 2D (r,z) FVM solid + 1D coolant solver

# │   ├── neutronics.py              # Phase 2: 1D 2-group diffusion solver + Wielandt shift

# │   ├── coupling.py                # Phase 3: Picard, Aitken, and Anderson steady coupling

# │   └── transient.py               # Phase 4: Implicit 6-group kinetics + 2D transient TH

# ├── tests/

# │   └── verify\_comsol.py           # Quantitative comparison \& mesh convergence vs. COMSOL 6.2

# ├── results/                       # Verified CSV outputs and COMSOL Cut Line 2D exports

# ├── figures/                       # Publication-quality plots and COMSOL 2D temperature contour

# ├── requirements.txt

# ├── LICENSE

# └── README.md

# ```

# 

# \---

# 

# \## Quick Start

# 

# \### Installation

# ```bash

# git clone \[https://github.com/ehsanardeshirilordejani/pwr-pin-multiphysics.git](https://github.com/ehsanardeshirilordejani/pwr-pin-multiphysics.git)

# cd pwr-pin-multiphysics

# pip install -r requirements.txt

# ```

# 

# \### Running the Modules (CLI or Spyder)

# Set your working directory to the repository root (`pwr-pin-multiphysics`) and run any module directly in \*\*Spyder\*\* or from the command line:

# 

# ```bash

# \# Phase 1: Steady-state thermal-hydraulics (cosine power) \& COMSOL verification

# python src/thermal\_hydraulics.py

# python tests/verify\_comsol.py

# 

# \# Phase 2: 1D 2-group neutronics analytical verification \& one-way TH preview

# python src/neutronics.py

# 

# \# Phase 3: Coupled steady-state solver \& Picard/Aitken/Anderson benchmark

# python src/coupling.py

# 

# \# Phase 4: Implicit transient simulations (Null, RIA, Partial LOFA)

# python src/transient.py

# ```

# 

# \---

# 

# \## Author

# 

# \*\*Ehsan Ardeshiri Lordejani\*\*  

# M.Sc. Student in Nuclear Reactor Engineering, Department of Energy Engineering  

# Sharif University of Technology, Tehran, Iran  

# GitHub: \[@ehsanardeshirilordejani](https://github.com/ehsanardeshirilordejani)

