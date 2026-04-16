# ExoHabit Framework
**Version 1.2.0**

A comprehensive, automated exoplanet data analysis framework built for large-scale planetary characterization, habitable zone calculations, and diversity analysis.

Originally designed for the **SS4202 — Data Analysis in Astronomy** term project, ExoHabit allows researchers to process individual systems or entire populations (like the NASA Exoplanet Archive) to estimate planetary habitability, tidal locking, and physical classifications.

---

##  Key Features

1. **Habitable Zone (HZ) Calculation**
   - Calculates Optimistic and Conservative HZ boundaries based on the **Kopparapu et al. (2013, 2014)** models.
   - Accurately classifies a planet's location (Too Hot, Conservative HZ, Optimistic HZ, or Too Cold).

2. **HITE Habitability Index**
   - Computes the Habitability Index for Transiting Exoplanets (HITE) incorporating distance, tidal heating (orbital eccentricity), stellar type, and planetary size.

3. **Stellar & Planetary Classifications**
   - **Planets:** Classifies mass and radius into regimes (Terran, Sub-Neptune, Hot Jupiter, etc.) applying bounds like the **Fulton Gap**.
   - **Stars:** Identifies Morgan-Keenan spectral types (M, K, G, etc.) and tags them as sub-solar or super-solar.

4. **Tidal Locking Estimation**
   - Estimates tidal synchronization timescales $\tau_{sync}$ based on Gladman et al. (1996).
   - Detects potential wind patterns by identifying ingress/egress atmospheric blue- and red-shifts.

5. **Built-in NASA TAP API & Batch Processing**
   - Automates the downloading and cleaning of planetary data via the NASA Exoplanet Archive API.
   - Evaluates over 5000+ planets on all the above metrics, outputting full population statistical reports.

6. **Uncertainty Propagation**
   - Employs Monte Carlo sampling to propagate errors on parameters derived from transit depths (e.g., equilibrium temperature, derived radius).

---

##  Quickstart Usage

You do not need to download your own CSV constraint data! Use the powerful `wrapper.py` script provided to automatically run a full pipeline:

```bash
# Run the complete pipeline (downloads NASA data and generates plots)
python wrapper.py

# Run the pipeline WITHOUT the massive backend data download
python wrapper.py --skip-nasa
```

### 1. Single-System Deep Dive (Jupyter Notebooks)

You can import ExoHabit to quickly classify a specific system (e.g., TRAPPIST-1 e):

```python
from term_project1 import analyze_system

results = analyze_system(
    T_eff=2566,              # Stellar temperature (K)
    L_star=0.000553,         # Stellar luminosity
    M_star=0.0898,           # Stellar mass
    R_star=0.1192,           # Stellar radius
    planet_radius=0.920,     # Planet radius (R_earth)
    orbital_period=6.101,    # Period in days
    system_age=7.6           # System Age (Gyr)
)

print(results['planet']['hz_zone'])
print(results['tidal_locking']['is_tidally_locked'])
```

### 2. Large Scale Population Analysis

To extract intelligence from thousands of exoplanets at once:

```python
from term_project1 import PopulationAnalyzer

# Initialize
analyzer = PopulationAnalyzer(use_mors=True)

# Directly pull from the NASA Exoplanet Archive via API
df = analyzer.load_data(download=True)

# Run full batch analysis
analyzed_df = analyzer.analyze_population(df)

# Print a formatted terminal report on the population
analyzer.diversity_report(analyzed_df)

# Save off for paper figures
analyzer.save_results(analyzed_df, "my_population.csv")
```

---

## 📁 Core Directory Structure

- `__init__.py`: Master module containing the quick `analyze_system` wrapper.
- `wrapper.py`: Ready-to-go executable to run all module features.
- `population_analysis.py`: Handles batch operations & NASA archive API loading.
- `habitable_zone.py`: Contains the Kopparapu (2014) polynomial coefficients.
- `tidal_locking.py`: Timescale derivations and atmospheric shift detectors.
- `planet_classifier.py`: Implementation of the HITE index and Fulton gap detection.
- `stellar_classifier.py`: Stellar profiling and X-ray/UV estimates.
- `transit_utils.py`: Converts transit depths into radius/temperatures using Monte Carlo uncertainty scaling.
- `plotting.py`: Generates publication-ready `matplotlib` charts.

---

## 📚 References incorporated

* Kopparapu, R. K., et al. (2013/2014) — Habitable zones around main-sequence stars.
* Fulton, B. J., et al. (2017) — The California-Kepler Survey. III. A Gap in the Radius Distribution of Small Planets.
* Barnes, R., et al. (2015) — The Habitability Index for Transiting Exoplanets.
* Gladman, B., et al. (1996) — Synchronous Rotation of Earth-mass Planets in the Habitable Zone of Lower-mass Stars.
* Seager, S. & Mallen-Ornelas, G. (2003) — A Unique Solution of Planet and Star Parameters from an Extrasolar Planet Transit Light Curve.


# ExoHabit: Exoplanet Population & Kinematic Analysis Framework

## Overview
ExoHabit is a comprehensive, physics-first Python framework designed for the extraction, validation, and characterization of planetary systems. Moving beyond simple data ingestion, the framework reconstructs exoplanetary parameters directly from raw observables (photometry and spectroscopy) utilizing Markov Chain Monte Carlo (MCMC) simulations and strictly analytical forward models. 

This repository was finalized for a term project analyzing planetary habitability, tidal synchronization, and demographic distributions without reliance on black-box machine learning optimizers.

---

## Core Capabilities

1. **NASA Exoplanet Archive Integration**
   Connects directly to the NASA Exoplanet Archive TAP service to automatically download and classify demographic populations.
   
2. **Habitability & Classification Indexing**
   Classifies planets based on exact derived physical bounds (Mass-Radius relations) and the Habitable Index for exoplanet Transit Emission (HITE). Calculates strict Kopparapu boundaries for Conservative and Optimistic Habitable Zones.

3. **MCMC Photometric Transit Fitter**
   Ingests raw `.fits` or `.csv` Lightkurve data from Kepler/TESS. Resolves the degeneracy between scaled orbital distance and impact parameter by casting geometric Bayesian walkers.

4. **Rossiter-McLaughlin (RM) Tidal Solver**
   Validates Tidal Synchronization (spin-orbit alignment and super-rotation atmospheric drag) by simulating and fitting anomalous Radial Velocity (RV) shifts against the analytical Ohta-Taruya-Suto (OTS) kinematic profile.

5. **Publication-Quality Demographics Dashboard**
   Generates completely automated, print-ready, academic-styled derivations including Fulton Gap distributions, M-Dwarf HZ mappings, and Monte Carlo Corner Plots.

---

## Physical Framework & Analytical Formulations

The framework relies heavily on recent literature to constrain physical boundaries.

### 1. Habitable Zone Boundaries (Kopparapu et al. 2013 & 2014)
The empirical estimation of the stellar flux arriving at the top of the planetary atmosphere is modeled using the classical 1D radiative-convective climate flux equation:
S_eff = S_{eff,\odot} + a \cdot T_* + b \cdot T_*^2 + c \cdot T_*^3 + d \cdot T_*^4
Where $T_* = T_{eff} - 5780$ K. The framework utilizes specific planetary mass classes (e.g., Earth-like vs Super-Earth) to dynamically assign the polynomial coefficients (a, b, c, d) for Recent Venus and Early Mars limits.

### 2. MCMC Likelihood Estimation (emcee)
Transit light curves are modeled using a pure geometrical circle-circle intersection approximation to preserve cross-platform compatibility. The MCMC sampler maximizes the log-likelihood:
\ln \mathcal{L}(\theta) = - \frac{1}{2} \sum \left[ \frac{(F_{obs} - F_{model}(\theta))^2}{\sigma^2} + \ln(\sigma^2) \right]
Where $\theta$ encapsulates $R_p/R_*$ (Radius Ratio), $a/R_*$ (Scaled Orbital Distance), and $b$ (Impact Parameter).

### 3. Asymmetric Uncertainty Propagation
Deriving parameters from raw transits requires preserving the inherently skewed error distributions found in Monte Carlo approaches. ExoHabit employs split-normal distributions for propagating asymmetrical errors:
P(x) = \frac{\sqrt{2/\pi}}{\sigma_L + \sigma_R} \exp\left( -\frac{(x - \mu)^2}{2\sigma_i^2} \right)
Where $\sigma_i = \sigma_L$ if $x < \mu$ else $\sigma_R$.

### 4. Tidal Locking & Rossiter-McLaughlin Kinematics (OTS Model)
To detect atmospheric super-rotation drag and characterize Tidal Synchronization, the framework solves the Rossiter-McLaughlin (RM) anomaly resulting from the planet obscuring the rotating stellar disk:
\Delta v \approx v \sin i \cdot \left(\frac{R_p}{R_*}\right)^2 \cdot \sqrt{1 - b^2}
The localized position of the planet on the rotated coordinate surface isolates the spin-orbit obliquity angle ($\lambda$). Misalignments ($\lambda > 20^\circ$) flag severe dynamic interactions indicating a departure from synchronous lock.

---

## Installation & Setup

1. **Environment Requirements:**
   Requires Python 3.10 or higher.
   
2. **Library Dependencies:**
   Install the required analytical and networking packages via pip:
   ```bash
   pip install numpy pandas matplotlib scipy astropy lightkurve emcee corner
   ```

---

## Usage Instructions

The entire physics engine is controlled through `wrapper.py`, heavily modularized to run natively via Terminal CLI or inside Jupyter Notebooks.

### Option A: Command Line Interface (CLI)

1. **Run the Standard Batch Pipeline:**
   Downloads the latest archive data, processes classification, computes validation residuals, and spits out all demographics plots.
   ```bash
   python wrapper.py
   ```

2. **Isolate Specific Pipelines:**
   Toggle specific frameworks if you wish to skip large NASA downloads.
   ```bash
   python wrapper.py --skip-nasa --run-validation --plot-demographics
   ```
   
3. **Execute Single-System Deep Dive (MCMC):**
   Run the MCMC Corner Plot generator for explicitly coded test cases (e.g., TRAPPIST-1e).
   ```bash
   python wrapper.py --run-single-system
   ```

4. **Launch the Raw MCMC + RM Tidal Solver:**
   Provide the system target name to trigger an automatic TESS download via MAST, MCMC light curve optimization, and Rossiter-McLaughlin kinematic solver.
   ```bash
   python wrapper.py --run-mcmc Kepler-186
   ```

### Option B: Jupyter Notebook Execution

If running inside a Jupyter `.ipynb` cell, CLI arguments are not accessible. 
Instead, utilize the dedicated `JUPYTER NOTEBOOK CONFIGURATION OVERRIDES` block located at the bottom of the `wrapper.py` file to manipulate execution paths directly:

```python
    JUPYTER_OVERRIDE_SKIP_NASA = True
    JUPYTER_OVERRIDE_RUN_VALIDATION = False
    JUPYTER_OVERRIDE_PLOT_DEMOGRAPHICS = False
    JUPYTER_OVERRIDE_RUN_SINGLE_SYSTEM = False
    JUPYTER_OVERRIDE_RUN_MCMC = "Kepler-186" 
```
Modify these variables as needed, and execute the cell containing `%run wrapper.py` or execute the code block natively.

---

## Outputs & Figures

All generated physical data is structured and saved automatically to the local directory:
* `analyzed_nasa_population.csv`: The massive processed dataset merging NASA variables with ExoHabit derivations.
* `./output_plots/`: Directory containing all generated metrics.
  * `corner_posteriors.png`: Visualization of the MCMC Bayesian walkers crossing $R_p/R_*$ against $a/R_*$.
  * `tidal_locking_rm_plot.png`: Analytical fit of the RV anomaly showcasing the calculated Projected Velocity ($v \sin i$) and Spin-Orbit $\lambda$.
  * `radius_period_gap.png`: The classical Fulton Gap confirming structural planetary regimes.

---

## References & Literature

* Cristo, E., et al. (2024). "Transmission spectroscopy and RM effect anomalies." Astronomy & Astrophysics, 683, A227.
* Espinoza-Retamal, J., et al. (2024). "Spin-Orbit alignment of exoplanetary systems." Monthly Notices of the Royal Astronomical Society, 532(2).
* Foreman-Mackey, D., et al. (2013). "emcee: The MCMC Hammer." Publications of the Astronomical Society of the Pacific, 125(925).
* Kopparapu, R. K., et al. (2013). "Habitable Zones around Main-Sequence Stars: New Estimates." The Astrophysical Journal, 765(2).
* Ohta, Y., Taruya, A., & Suto, Y. (2005). "The Rossiter-McLaughlin Effect and Analytic Radial Velocity Curves for Transiting Planetary Systems." The Astrophysical Journal, 622(2).

## License
MIT License. See `LICENSE` for details.
