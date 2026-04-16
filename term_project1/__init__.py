"""
ExoHabit Framework
==================
A comprehensive exoplanet data analysis framework for:
  - Habitable zone calculation (Kopparapu et al. 2013/2014)
  - Planet classification (Fulton et al. 2017 + HITE index)
  - Stellar characterization (MK spectral types + solar comparison + XUV)
  - Tidal locking estimation + atmospheric wind detection
  - Transit parameter derivation + uncertainty propagation
  - Population diversity analysis

Author:  Asmit
Course:  SS4202 — Data Analysis in Astronomy
Version: 1.1.0
"""

__version__ = "1.1.0"
__author__  = "Asmit"

from .constants         import *
from .habitable_zone    import HabitableZoneCalculator
from .stellar_classifier import StellarClassifier
from .planet_classifier  import PlanetClassifier
from .transit_utils      import TransitAnalyzer
from .tidal_locking      import TidalLockingEstimator
from .population_analysis import PopulationAnalyzer
from . import plotting


# ===========================================================================
# Convenience: quick single-system analysis
# ===========================================================================

def analyze_system(T_eff, L_star, R_star=None, M_star=None,
                   planet_radius=None, orbital_period=None,
                   semi_major_axis=None, transit_depth=None,
                   Fe_H=None, system_age=None, eccentricity=0.0,
                   transit_depth_err=None, R_star_err=None,
                   P_err=None, M_star_err=None, T_eff_err=None):
    """
    Quick, comprehensive analysis of a single star-planet system.

    Parameters
    ----------
    T_eff : float           Stellar effective temperature (K)
    L_star : float          Stellar luminosity (L_sun)
    R_star : float, opt     Stellar radius (R_sun)
    M_star : float, opt     Stellar mass (M_sun)
    planet_radius : float   Planet radius (R_Earth)
    orbital_period : float  Orbital period (days)
    semi_major_axis : float Semi-major axis (AU)
    transit_depth : float   Transit depth (fractional, e.g. 0.01 for 1%)
    Fe_H : float            Stellar metallicity [Fe/H]
    system_age : float      System age (Gyr)
    eccentricity : float    Orbital eccentricity (default 0)
    transit_depth_err … T_eff_err : float, opt
                            1-sigma uncertainties for Monte Carlo propagation.
                            All must be provided together to trigger propagation.

    Returns
    -------
    dict  Comprehensive analysis results.
    """
    results = {}

    sc = StellarClassifier()
    ta = TransitAnalyzer()

    # --- Stellar classification ---
    results['stellar'] = sc.classify(
        T_eff, L_star, R_star, M_star, Fe_H,
        age_Gyr=system_age, a_AU=semi_major_axis
    )

    # --- Habitable zone ---
    hz = HabitableZoneCalculator()
    results['habitable_zone'] = hz.compute_boundaries(T_eff, L_star)

    # --- Derive missing planet params ---
    if transit_depth is not None and R_star is not None and planet_radius is None:
        planet_radius = ta.planet_radius_from_depth(transit_depth, R_star)
        results['derived_planet_radius_Rearth'] = planet_radius

    if orbital_period is not None and M_star is not None and semi_major_axis is None:
        semi_major_axis = ta.semi_major_axis(orbital_period, M_star)
        results['derived_semi_major_axis_AU'] = semi_major_axis

    # --- Planet classification + HITE ---
    if planet_radius is not None:
        pc = PlanetClassifier(hz_calculator=hz)
        results['planet'] = pc.classify(
            planet_radius, orbital_period, T_eff, L_star,
            semi_major_axis, eccentricity=eccentricity
        )

    # --- HZ orbit classification ---
    if semi_major_axis is not None:
        results['hz_orbit'] = hz.classify_orbit(T_eff, L_star, semi_major_axis)

    # --- Tidal locking ---
    if semi_major_axis is not None and M_star is not None and planet_radius is not None:
        tl = TidalLockingEstimator()
        results['tidal_locking'] = tl.estimate(
            semi_major_axis, M_star, planet_radius,
            system_age_gyr=system_age
        )
        results['tidal_zone'] = tl.tidal_locking_zone(M_star, system_age or 5.0)

    # --- Transit parameter derivation (if full set provided) ---
    if (transit_depth is not None and orbital_period is not None
            and R_star is not None and M_star is not None):
        results['transit_params'] = ta.derive_planet_params(
            transit_depth, orbital_period, R_star, M_star, T_eff, L_star
        )

    # --- Uncertainty propagation (Monte Carlo) ---
    _errs = [transit_depth_err, R_star_err, P_err, M_star_err, T_eff_err]
    if (transit_depth is not None and orbital_period is not None
            and R_star is not None and M_star is not None
            and all(e is not None for e in _errs)):
        results['uncertainties'] = ta.propagate_uncertainties(
            transit_depth, transit_depth_err,
            R_star, R_star_err,
            orbital_period, P_err,
            M_star, M_star_err,
            T_eff, T_eff_err,
        )

    return results
