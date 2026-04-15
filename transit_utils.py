"""
Transit Analysis Utilities
===========================
Extract planetary and orbital parameters from transit observations,
with optional uncertainty propagation via Monte Carlo sampling.

Provides:
  - Transit depth → planet radius (+ inverse)
  - Kepler's Third Law (period ↔ semi-major axis)
  - Equilibrium temperature & insolation flux
  - Transit duration (T14)
  - Stellar density from transit shape
  - Uncertainty propagation (Monte Carlo)
  - Data loading: NASA Exoplanet Archive + CSV

References:
  - Seager & Mallén-Ornelas 2003, ApJ, 585, 1038
"""

import numpy as np
from .constants import (
    G_SI, M_SUN_SI, R_SUN_SI, R_EARTH_SI, R_JUPITER_SI,
    AU_M, DAY_S, T_EFF_SUN, R_JUPITER_REARTH
)


class TransitAnalyzer:
    """
    Utility class for transit photometry analysis.
    """

    def __init__(self):
        pass

    # ------------------------------------------------------------------
    @staticmethod
    def planet_radius_from_depth(transit_depth, R_star_Rsun):
        """
        Compute planet radius from transit depth.
        R_p / R_* = sqrt(δ)

        Parameters
        ----------
        transit_depth : float or array-like  — transit depth δ (fractional)
        R_star_Rsun : float                  — stellar radius (R_sun)

        Returns
        -------
        float or ndarray  — planet radius (R_Earth)
        """
        delta = np.asarray(transit_depth, dtype=float)
        R_p_m = R_star_Rsun * R_SUN_SI * np.sqrt(delta)
        R_p_Re = R_p_m / R_EARTH_SI
        return float(R_p_Re) if R_p_Re.ndim == 0 else R_p_Re

    @staticmethod
    def transit_depth_from_radius(R_planet_Rearth, R_star_Rsun):
        """Compute transit depth δ = (R_p / R_*)²."""
        R_p = R_planet_Rearth * R_EARTH_SI
        R_s = R_star_Rsun   * R_SUN_SI
        return float((R_p / R_s) ** 2)

    # ------------------------------------------------------------------
    @staticmethod
    def semi_major_axis(P_orbital_days, M_star_Msun):
        """
        Semi-major axis from Kepler's Third Law.
        a = (G M_* P² / 4π²)^(1/3)

        Returns
        -------
        float or ndarray — semi-major axis (AU)
        """
        P = np.asarray(P_orbital_days, dtype=float)
        P_s = P * DAY_S
        M_s = M_star_Msun * M_SUN_SI
        a_m = (G_SI * M_s * P_s**2 / (4 * np.pi**2)) ** (1.0/3.0)
        a_AU = a_m / AU_M
        return float(a_AU) if a_AU.ndim == 0 else a_AU

    @staticmethod
    def orbital_period(a_AU, M_star_Msun):
        """
        Orbital period from semi-major axis (inverse Kepler's 3rd law).

        Returns
        -------
        float — orbital period (days)
        """
        a_m  = a_AU * AU_M
        M_s  = M_star_Msun * M_SUN_SI
        P_s  = 2 * np.pi * np.sqrt(a_m**3 / (G_SI * M_s))
        return float(P_s / DAY_S)

    # ------------------------------------------------------------------
    @staticmethod
    def equilibrium_temperature(T_eff_star, R_star_Rsun, a_AU, albedo=0.3):
        """
        Planetary equilibrium temperature (no greenhouse).
        T_eq = T_* * sqrt(R_* / 2a) * (1 - A)^(1/4)

        Returns
        -------
        float — equilibrium temperature (K)
        """
        R_star_m = R_star_Rsun * R_SUN_SI
        a_m      = a_AU * AU_M
        T_eq = T_eff_star * np.sqrt(R_star_m / (2 * a_m)) * (1 - albedo)**0.25
        return float(T_eq)

    @staticmethod
    def insolation_flux(L_star_Lsun, a_AU):
        """
        Insolation flux received by the planet.
        S = L_* / a²  (S_Earth units)
        """
        a = np.asarray(a_AU, dtype=float)
        return L_star_Lsun / a**2

    # ------------------------------------------------------------------
    @staticmethod
    def transit_duration(P_orbital_days, R_star_Rsun, a_AU,
                         R_planet_Rearth=None, impact_param=0.0):
        """
        Total transit duration T14 (circular orbit).
        T14 = (P/π) * arcsin(sqrt((R_* + R_p)² - (b R_*)²) / a)

        Returns
        -------
        float — transit duration (hours)
        """
        P    = P_orbital_days * DAY_S
        R_s  = R_star_Rsun * R_SUN_SI
        a    = a_AU * AU_M
        R_p  = R_planet_Rearth * R_EARTH_SI if R_planet_Rearth is not None else 0.0

        num   = np.sqrt((R_s + R_p)**2 - (impact_param * R_s)**2)
        ratio = min(num / a, 1.0)
        T14   = (P / np.pi) * np.arcsin(ratio)
        return float(T14 / 3600.0)

    # ------------------------------------------------------------------
    @staticmethod
    def density_from_transit(transit_depth, P_orbital_days, transit_duration_hours):
        """
        Estimate stellar mean density from transit observables.
        (Seager & Mallén-Ornelas 2003)

        Returns
        -------
        float — stellar density (g/cm³), approximate
        """
        P_s   = P_orbital_days * DAY_S
        T14_s = transit_duration_hours * 3600.0
        rho   = (3 * np.pi / (G_SI * 1000)) * (P_s / T14_s**3) * transit_depth**(3./4.)
        return float(rho)

    # ------------------------------------------------------------------
    def derive_planet_params(self, transit_depth, P_orbital_days,
                             R_star_Rsun, M_star_Msun,
                             T_eff_star, L_star_Lsun=None,
                             albedo=0.3):
        """
        Derive all planet parameters from transit observables.

        Returns
        -------
        dict — all derived planetary parameters
        """
        if L_star_Lsun is None:
            L_star_Lsun = R_star_Rsun**2 * (T_eff_star / T_EFF_SUN)**4

        R_planet = self.planet_radius_from_depth(transit_depth, R_star_Rsun)
        a        = self.semi_major_axis(P_orbital_days, M_star_Msun)
        T_eq     = self.equilibrium_temperature(T_eff_star, R_star_Rsun, a, albedo)
        S        = self.insolation_flux(L_star_Lsun, a)
        T_dur    = self.transit_duration(P_orbital_days, R_star_Rsun, a, R_planet)

        return {
            'planet_radius_Rearth':   R_planet,
            'planet_radius_Rjupiter': R_planet / R_JUPITER_REARTH,
            'semi_major_axis_AU':     a,
            'equilibrium_temp_K':     T_eq,
            'insolation_S_earth':     S,
            'transit_duration_hours': T_dur,
            'transit_depth':          transit_depth,
            'orbital_period_days':    P_orbital_days,
            'assumed_albedo':         albedo,
            'L_star_Lsun':            L_star_Lsun,
        }

    # ------------------------------------------------------------------
    def propagate_uncertainties(self, transit_depth, transit_depth_err,
                                R_star_Rsun, R_star_err,
                                P_orbital_days, P_err,
                                M_star_Msun, M_star_err,
                                T_eff_star, T_eff_err,
                                n_samples=10000, albedo=0.3):
        """
        Monte Carlo uncertainty propagation for transit-derived parameters.

        Samples from Gaussian distributions on input observables and
        propagates uncertainties through all derived quantities.

        Parameters
        ----------
        transit_depth : float       Central value of transit depth
        transit_depth_err : float   1-sigma uncertainty
        R_star_Rsun : float         Stellar radius (R_sun)
        R_star_err : float          1-sigma uncertainty (R_sun)
        P_orbital_days : float      Orbital period (days)
        P_err : float               1-sigma uncertainty (days)
        M_star_Msun : float         Stellar mass (M_sun)
        M_star_err : float          1-sigma uncertainty (M_sun)
        T_eff_star : float          Stellar T_eff (K)
        T_eff_err : float           1-sigma uncertainty (K)
        n_samples : int             Number of Monte Carlo samples
        albedo : float              Bond albedo (assumed exact)

        Returns
        -------
        dict
            Per-parameter dicts with 'median', 'lower_1sigma', 'upper_1sigma',
            'samples', 'relative_err_pct'
        """
        rng = np.random.default_rng(42)

        # Sample from Gaussians (clamp physically impossible values)
        depths   = np.abs(rng.normal(transit_depth, transit_depth_err, n_samples))
        R_stars  = np.abs(rng.normal(R_star_Rsun,   R_star_err,        n_samples))
        periods  = np.abs(rng.normal(P_orbital_days, P_err,             n_samples))
        M_stars  = np.abs(rng.normal(M_star_Msun,    M_star_err,        n_samples))
        T_effs   = np.abs(rng.normal(T_eff_star,     T_eff_err,         n_samples))

        # Derived samples
        R_p_samples  = np.array([self.planet_radius_from_depth(d, r)
                                  for d, r in zip(depths, R_stars)])
        a_samples    = np.array([self.semi_major_axis(p, m)
                                  for p, m in zip(periods, M_stars)])
        T_eq_samples = np.array([self.equilibrium_temperature(t, r, a, albedo)
                                  for t, r, a in zip(T_effs, R_stars, a_samples)])
        S_samples    = np.array([self.insolation_flux(r**2 * (t / T_EFF_SUN)**4, a)
                                  for r, t, a in zip(R_stars, T_effs, a_samples)])

        def _stats(samples):
            lo, med, hi = np.percentile(samples, [15.87, 50.0, 84.13])
            return {
                'median': float(med),
                'lower_1sigma': float(med - lo),
                'upper_1sigma': float(hi - med),
                'samples': samples,
                'relative_err_pct': float(100 * (hi - lo) / (2 * abs(med)))
                                     if abs(med) > 0 else np.nan,
            }

        return {
            'planet_radius_Rearth':  _stats(R_p_samples),
            'semi_major_axis_AU':    _stats(a_samples),
            'equilibrium_temp_K':    _stats(T_eq_samples),
            'insolation_S_earth':    _stats(S_samples),
            'n_samples': n_samples,
            'input_values': {
                'transit_depth': transit_depth,   'transit_depth_err': transit_depth_err,
                'R_star_Rsun': R_star_Rsun,       'R_star_err': R_star_err,
                'P_orbital_days': P_orbital_days, 'P_err': P_err,
                'M_star_Msun': M_star_Msun,       'M_star_err': M_star_err,
                'T_eff_star': T_eff_star,         'T_eff_err': T_eff_err,
            },
        }

    # ------------------------------------------------------------------
    @staticmethod
    def load_nasa_archive(filepath=None, download=False):
        """
        Load exoplanet data from NASA Exoplanet Archive or local CSV.

        Parameters
        ----------
        filepath : str, optional    — path to local CSV
        download : bool             — download from NASA TAP service

        Returns
        -------
        pandas.DataFrame
        """
        import pandas as pd

        if filepath is not None:
            df = pd.read_csv(filepath, comment='#')
            print(f"Loaded {len(df)} entries from {filepath}")
            return df

        if download:
            url = (
                "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?"
                "query=select+pl_name,hostname,sy_snum,sy_pnum,"
                "pl_orbper,pl_orbsmax,pl_rade,pl_radj,pl_bmasse,pl_bmassj,"
                "pl_orbeccen,pl_insol,pl_eqt,pl_trandep,pl_trandur,"
                "st_teff,st_rad,st_mass,st_lum,st_logg,st_met,st_age,"
                "disc_year,discoverymethod"
                "+from+pscomppars&format=csv"
            )
            try:
                df = pd.read_csv(url)
                print(f"Downloaded {len(df)} entries from NASA Exoplanet Archive")
                return df
            except Exception as e:
                print(f"Download failed: {e}")
                print("Download manually from: https://exoplanetarchive.ipac.caltech.edu/")
                return pd.DataFrame()

        print("Provide filepath or set download=True")
        return pd.DataFrame()

    @staticmethod
    def load_csv(filepath, column_mapping=None):
        """
        Load exoplanet data from any CSV with optional column mapping.

        Parameters
        ----------
        filepath : str
        column_mapping : dict, optional
            Map from your CSV column names to NASA Archive standard names.

        Returns
        -------
        pandas.DataFrame
        """
        import pandas as pd
        df = pd.read_csv(filepath, comment='#')
        print(f"Loaded {len(df)} entries from {filepath}")
        if column_mapping:
            df = df.rename(columns=column_mapping)
            print(f"Applied column mapping: {column_mapping}")
        return df
