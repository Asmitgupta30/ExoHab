# ExoHab Framework
**Version 1.1.0**

A comprehensive, automated exoplanet data analysis framework built for large-scale planetary characterization, habitable zone calculations, and diversity analysis.

Originally designed for the **SS4202 — Data Analysis in Astronomy** term project, ExoHabit allows for processing individual systems or entire populations (like the NASA Exoplanet Archive) to estimate planetary habitability, tidal locking, and physical classifications.

---

## Key Features

1. **Habitable Zone (HZ) Calculation**
   - Calculates Optimistic and Conservative HZ boundaries based on the **Kopparapu et al. (2013, 2014)** models.
   - Accurately classifies a planet's location (Too Hot, Conservative HZ, Optimistic HZ, or Too Cold).

2. **HITE Habitability Index**
   - Computes the Habitability Index for Transiting Exoplanets (HITE), incorporating distance, tidal heating (orbital eccentricity), stellar type, and planetary size.

3. **Stellar & Planetary Classifications**
   - **Planets:** Classifies mass and radius into regimes (Terran, Sub-Neptune, Hot Jupiter, etc.), applying bounds like the **Fulton Gap**.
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

## Quickstart Usage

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

### 2. Large-Scale Population Analysis and Demograpphics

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

## Core Directory Structure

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

##  References incorporated

* Kopparapu, R. K., et al. (2013/2014) — Habitable zones around main-sequence stars.
* Fulton, B. J., et al. (2017) — The California-Kepler Survey. III. A Gap in the Radius Distribution of Small Planets.
* Barnes, R., et al. (2015) — The Habitability Index for Transiting Exoplanets.
* Gladman, B., et al. (1996) — Synchronous Rotation of Earth-mass Planets in the Habitable Zone of Lower-mass Stars.
* Seager, S. & Mallen-Ornelas, G. (2003) — A Unique Solution of Planet and Star Parameters from an Extrasolar Planet Transit Light Curve.

## License
MIT License. See `LICENSE` for details.
