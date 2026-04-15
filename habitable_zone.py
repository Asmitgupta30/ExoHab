"""
Habitable Zone Calculator
=========================
Computes habitable zone boundaries using the Kopparapu et al. (2013, 2014)
parameterization of stellar flux limits as a function of effective temperature.

Five boundaries:
  Recent Venus        →  Optimistic inner edge
  Runaway Greenhouse  →  Conservative inner edge
  Moist Greenhouse    →  Water loss inner edge
  Maximum Greenhouse  →  Conservative outer edge
  Early Mars          →  Optimistic outer edge

References:
  - Kopparapu et al. 2013, ApJ, 765, 131  (arXiv:1301.6674)
  - Kopparapu et al. 2014, ApJ, 787, L29  (arXiv:1404.5292)
"""

import numpy as np
import warnings
from .constants import (
    KOPPARAPU_COEFFICIENTS, KOPPARAPU_MASS_DEPENDENT, T_EFF_SUN
)


class HabitableZoneCalculator:
    """
    Calculate habitable zone boundaries for main-sequence stars.

    Uses the 4th-order polynomial parameterization from Kopparapu et al.:
        S_eff = S_eff_sun + a*T* + b*T*^2 + c*T*^3 + d*T*^4
    where T* = T_eff - 5780 K

    Valid for T_eff in [2600, 7200] K.
    """

    BOUNDARY_NAMES = [
        'recent_venus', 'runaway_greenhouse', 'moist_greenhouse',
        'maximum_greenhouse', 'early_mars'
    ]

    BOUNDARY_LABELS = {
        'recent_venus':        'Recent Venus (Optimistic Inner)',
        'runaway_greenhouse':  'Runaway Greenhouse (Conservative Inner)',
        'moist_greenhouse':    'Moist Greenhouse (Water Loss)',
        'maximum_greenhouse':  'Maximum Greenhouse (Conservative Outer)',
        'early_mars':          'Early Mars (Optimistic Outer)',
    }

    TEFF_MIN = 2600
    TEFF_MAX = 7200

    def __init__(self, planet_mass_earth=1.0):
        """
        Parameters
        ----------
        planet_mass_earth : float
            Planet mass (M_Earth). Affects runaway greenhouse inner edge via
            Kopparapu et al. 2014 mass-dependent coefficients.
            Supported: 0.1, 0.5, 1.0, 2.0, 5.0 (interpolated otherwise).
        """
        self.planet_mass = planet_mass_earth
        self._coefficients = self._get_coefficients(planet_mass_earth)

    def _get_coefficients(self, planet_mass):
        """Interpolated coefficients for a given planetary mass."""
        coeffs = {k: dict(v) for k, v in KOPPARAPU_COEFFICIENTS.items()}

        if planet_mass in KOPPARAPU_MASS_DEPENDENT:
            for boundary, vals in KOPPARAPU_MASS_DEPENDENT[planet_mass].items():
                coeffs[boundary] = {**coeffs[boundary], **vals}
        elif 0.1 <= planet_mass <= 5.0:
            available = sorted(KOPPARAPU_MASS_DEPENDENT.keys())
            log_avail = np.log10(available)
            log_target = np.log10(planet_mass)
            for boundary in ['runaway_greenhouse', 'maximum_greenhouse']:
                for key in ['S_eff_sun', 'a', 'b', 'c', 'd']:
                    values = [KOPPARAPU_MASS_DEPENDENT[m][boundary][key]
                              for m in available]
                    coeffs[boundary][key] = float(np.interp(log_target, log_avail, values))
        return coeffs

    # ------------------------------------------------------------------
    def compute_seff(self, T_eff, boundary='runaway_greenhouse'):
        """
        Effective stellar flux at a given HZ boundary.

        Parameters
        ----------
        T_eff : float or array-like
            Stellar effective temperature (K)
        boundary : str
            HZ boundary name.

        Returns
        -------
        float or ndarray
            S_eff in units of Earth's solar constant.
        """
        T_eff = np.asarray(T_eff, dtype=float)
        if boundary not in self._coefficients:
            raise ValueError(f"Unknown boundary '{boundary}'.")
        c = self._coefficients[boundary]
        T_star = T_eff - T_EFF_SUN
        S_eff = (c['S_eff_sun']
                 + c['a'] * T_star
                 + c['b'] * T_star**2
                 + c['c'] * T_star**3
                 + c['d'] * T_star**4)
        return float(S_eff) if S_eff.ndim == 0 else S_eff

    def seff_to_distance(self, L_star, S_eff):
        """Convert S_eff to orbital distance: d = sqrt(L/S_eff) [AU]."""
        return np.sqrt(L_star / np.asarray(S_eff, dtype=float))

    # ------------------------------------------------------------------
    def compute_boundaries(self, T_eff, L_star):
        """
        Compute all HZ boundary distances for a given star.

        Parameters
        ----------
        T_eff : float  — Stellar effective temperature (K)
        L_star : float — Stellar luminosity (L_sun)

        Returns
        -------
        dict
            Per-boundary dicts with 'S_eff', 'distance_AU', 'label'.
            Also: 'conservative_hz', 'optimistic_hz' (inner, outer) tuples.
        """
        self._validate_teff(T_eff)
        result = {'T_eff': T_eff, 'L_star': L_star, 'planet_mass_earth': self.planet_mass}

        for b in self.BOUNDARY_NAMES:
            seff = self.compute_seff(T_eff, b)
            dist = float(self.seff_to_distance(L_star, seff))
            result[b] = {'S_eff': seff, 'distance_AU': dist, 'label': self.BOUNDARY_LABELS[b]}

        result['conservative_hz'] = (
            result['runaway_greenhouse']['distance_AU'],
            result['maximum_greenhouse']['distance_AU']
        )
        result['optimistic_hz'] = (
            result['recent_venus']['distance_AU'],
            result['early_mars']['distance_AU']
        )
        return result

    # ------------------------------------------------------------------
    def classify_orbit(self, T_eff, L_star, semi_major_axis):
        """
        Determine which zone a planet falls into.

        Returns
        -------
        dict
            'zone', 'insolation_S_earth', 'in_conservative_hz',
            'in_optimistic_hz', 'boundaries'
        """
        b = self.compute_boundaries(T_eff, L_star)
        a = semi_major_axis
        insolation = L_star / a**2

        rv  = b['recent_venus']['distance_AU']
        rg  = b['runaway_greenhouse']['distance_AU']
        mg  = b['moist_greenhouse']['distance_AU']
        mxg = b['maximum_greenhouse']['distance_AU']
        em  = b['early_mars']['distance_AU']

        if a < rv:
            zone = 'Interior to HZ (Too Hot)'
        elif a < rg:
            zone = 'Optimistic HZ Inner (Venus-like)'
        elif a < mg:
            zone = 'Conservative HZ Inner'
        elif a < mxg:
            zone = 'Conservative HZ (Habitable)'
        elif a < em:
            zone = 'Optimistic HZ Outer (Mars-like)'
        else:
            zone = 'Exterior to HZ (Too Cold)'

        return {
            'zone': zone,
            'insolation_S_earth': float(insolation),
            'semi_major_axis_AU': a,
            'in_conservative_hz': bool(rg <= a <= mxg),
            'in_optimistic_hz':   bool(rv <= a <= em),
            'boundaries': b,
        }

    # ------------------------------------------------------------------
    def compute_hz_for_teff_range(self, T_eff_range=None, L_star_func=None):
        """
        HZ boundaries across a range of stellar temperatures.

        Parameters
        ----------
        T_eff_range : array-like, optional  — default 2600–7200 K
        L_star_func : callable, optional    — L(T_eff), default main-seq approx.

        Returns
        -------
        dict
            Arrays per boundary.
        """
        if T_eff_range is None:
            T_eff_range = np.linspace(2600, 7200, 200)
        T_eff_range = np.asarray(T_eff_range)

        if L_star_func is None:
            def L_star_func(T):
                return (T / T_EFF_SUN) ** 5.5

        result = {'T_eff': T_eff_range}
        for b in self.BOUNDARY_NAMES:
            s_effs = self.compute_seff(T_eff_range, b)
            L_stars = np.array([L_star_func(T) for T in T_eff_range])
            result[b] = {
                'S_eff': s_effs,
                'distance_AU': self.seff_to_distance(L_stars, s_effs),
            }
        return result

    # ------------------------------------------------------------------
    def earth_benchmark(self):
        """Validate against the Sun-Earth system."""
        b = self.compute_boundaries(T_EFF_SUN, 1.0)
        orbit = self.classify_orbit(T_EFF_SUN, 1.0, 1.0)

        expected = {
            'recent_venus':       {'S_eff': 1.7763, 'distance_AU': 0.750},
            'runaway_greenhouse': {'S_eff': 1.0385, 'distance_AU': 0.981},
            'moist_greenhouse':   {'S_eff': 1.0146, 'distance_AU': 0.993},
            'maximum_greenhouse': {'S_eff': 0.3507, 'distance_AU': 1.688},
            'early_mars':         {'S_eff': 0.3207, 'distance_AU': 1.765},
        }
        bmark = {
            'earth_zone': orbit['zone'],
            'earth_insolation': orbit['insolation_S_earth'],
            'in_conservative_hz': orbit['in_conservative_hz'],
            'in_optimistic_hz':   orbit['in_optimistic_hz'],
            'boundaries': {},
        }
        for bname in self.BOUNDARY_NAMES:
            cs = b[bname]['S_eff']
            cd = b[bname]['distance_AU']
            exp = expected[bname]
            bmark['boundaries'][bname] = {
                'computed_S_eff': cs,  'expected_S_eff': exp['S_eff'],
                'S_eff_match': abs(cs - exp['S_eff']) < 0.01,
                'computed_distance_AU': cd, 'expected_distance_AU': exp['distance_AU'],
                'distance_match': abs(cd - exp['distance_AU']) < 0.01,
            }
        return bmark

    # ------------------------------------------------------------------
    def print_boundaries(self, T_eff, L_star):
        """Pretty-print HZ boundaries."""
        b = self.compute_boundaries(T_eff, L_star)
        print(f"{'='*65}")
        print(f"  Habitable Zone Boundaries — Kopparapu et al. 2013/2014")
        print(f"  Star: T_eff={T_eff} K, L={L_star} L☉  |  Planet: {self.planet_mass} M⊕")
        print(f"{'='*65}")
        print(f"  {'Boundary':<32} {'S_eff':>8}  {'Distance (AU)':>14}")
        print(f"  {'-'*56}")
        for name in self.BOUNDARY_NAMES:
            label = name.replace('_', ' ').title()
            print(f"  {label:<32} {b[name]['S_eff']:>8.4f}  {b[name]['distance_AU']:>14.4f}")
        print(f"\n  Conservative HZ: {b['conservative_hz'][0]:.3f} — {b['conservative_hz'][1]:.3f} AU")
        print(f"  Optimistic HZ:   {b['optimistic_hz'][0]:.3f} — {b['optimistic_hz'][1]:.3f} AU")
        print(f"{'='*65}")

    # ------------------------------------------------------------------
    @staticmethod
    def _validate_teff(T_eff):
        if isinstance(T_eff, (int, float)):
            if T_eff < 2600 or T_eff > 7200:
                warnings.warn(
                    f"T_eff={T_eff} K outside valid range [2600, 7200] K. "
                    "Kopparapu coefficients may be unreliable.",
                    UserWarning, stacklevel=3
                )
