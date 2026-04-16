"""
Planet Classifier
=================
Classifies exoplanets by type, habitable zone placement, and computes the
Habitability Index for Transiting Exoplanets (HITE).

References:
  - Fulton et al. (2017) — Radius Valley / Fulton Gap
  - Chen & Kipping (2017) — Mass-radius relations
  - Barnes et al. (2015, arXiv:1509.08922) — HITE index
  - Van Eylen et al. (2018) — Period-dependent radius valley
"""

import numpy as np
from .constants import (
    PLANET_RADIUS_BOUNDARIES, PERIOD_BOUNDARIES, RADIUS_VALLEY,
    MASS_RADIUS_RELATIONS, R_JUPITER_REARTH,
    STELLAR_HABITABILITY_SCORES, HITE_WEIGHTS
)
from .habitable_zone import HabitableZoneCalculator


class PlanetClassifier:
    """
    Classify exoplanets into physical categories.

    Classifications:
    - Size-based: Sub-Earth → Gas Giant (Fulton boundaries)
    - Period-refined: Hot Jupiter, Warm Neptune, USP, etc.
    - HZ-aware: Conservative / Optimistic HZ flags
    - HITE habitability index
    """

    def __init__(self, hz_calculator=None):
        self.hz = hz_calculator or HabitableZoneCalculator()

    # ------------------------------------------------------------------
    def classify_by_radius(self, R_planet):
        """
        Basic size classification from planet radius.

        Returns
        -------
        dict  size_class, radius_R_earth, radius_R_jupiter,
              in_radius_valley, description
        """
        size_class = 'unknown'
        for cls, (r_min, r_max) in PLANET_RADIUS_BOUNDARIES.items():
            if r_min <= R_planet < r_max:
                size_class = cls
                break

        descriptions = {
            'sub_earth':    'Smaller than Earth — likely rocky, thin/no atmosphere',
            'terran':       'Earth-sized — potentially rocky with atmosphere',
            'super_earth':  'Super-Earth — below radius valley, likely rocky',
            'sub_neptune':  'Sub-Neptune — H/He envelope, above radius valley',
            'neptune_like': 'Neptune-class — significant gaseous envelope',
            'sub_saturn':   'Sub-Saturn — transitional gas envelope',
            'gas_giant':    'Gas Giant — Jupiter-class',
        }

        # Van Eylen et al. (2018): radius valley is period-dependent
        # This is the flat check; period-corrected version in classify()
        in_valley = RADIUS_VALLEY[0] <= R_planet <= RADIUS_VALLEY[1]

        return {
            'size_class': size_class,
            'radius_R_earth': R_planet,
            'radius_R_jupiter': R_planet / R_JUPITER_REARTH,
            'in_radius_valley': in_valley,
            'description': descriptions.get(size_class, 'Unclassified'),
        }

    # ------------------------------------------------------------------
    def classify_by_period(self, R_planet, P_orbital):
        """
        Refined classification using radius AND orbital period.

        Includes Van Eylen et al. (2018) period-dependent radius valley:
            R_valley = 1.9 * (P/10 days)^{-0.11}
        """
        size = self.classify_by_radius(R_planet)
        size_class = size['size_class']

        period_class = 'unknown'
        for p_name, (p_min, p_max) in PERIOD_BOUNDARIES.items():
            if p_min <= P_orbital < p_max:
                period_class = p_name
                break

        # Period-dependent radius valley (Van Eylen et al. 2018)
        r_valley_center = 1.9 * (P_orbital / 10.0) ** (-0.11) if P_orbital > 0 else 1.7
        r_valley_lo = r_valley_center * 0.85
        r_valley_hi = r_valley_center * 1.15
        in_period_valley = r_valley_lo <= R_planet <= r_valley_hi

        # Refined type
        if size_class == 'gas_giant':
            if P_orbital < 10:    planet_type = 'Hot Jupiter'
            elif P_orbital < 200: planet_type = 'Warm Jupiter'
            else:                  planet_type = 'Cold Jupiter'
        elif size_class == 'sub_saturn':
            planet_type = 'Hot Sub-Saturn' if P_orbital < 10 else 'Sub-Saturn'
        elif size_class == 'neptune_like':
            if P_orbital < 10:    planet_type = 'Hot Neptune'
            elif P_orbital < 200: planet_type = 'Warm Neptune'
            else:                  planet_type = 'Cold Neptune'
        elif size_class == 'sub_neptune':
            planet_type = 'Hot Sub-Neptune' if P_orbital < 10 else 'Sub-Neptune'
        elif size_class == 'super_earth':
            if P_orbital < 1:     planet_type = 'Ultra-Short Period Super-Earth'
            elif P_orbital < 10:  planet_type = 'Hot Super-Earth'
            else:                  planet_type = 'Super-Earth'
        elif size_class == 'terran':
            if P_orbital < 1:     planet_type = 'Ultra-Short Period Terran'
            else:                  planet_type = 'Terran'
        elif size_class == 'sub_earth':
            planet_type = 'Sub-Earth'
        else:
            planet_type = size_class.replace('_', ' ').title()

        return {
            'type': planet_type,
            'size_class': size_class,
            'period_class': period_class,
            'period_days': P_orbital,
            'in_period_radius_valley': in_period_valley,
            'r_valley_center_Rearth': float(r_valley_center),
            **size,
        }

    # ------------------------------------------------------------------
    def classify(self, R_planet, P_orbital=None, T_eff_star=None,
                 L_star=None, semi_major_axis=None, M_star=None,
                 system_age_Gyr=None, eccentricity=0.0):
        """
        Full planet classification: size + period + HZ + HITE index.

        Parameters
        ----------
        R_planet : float        Planet radius (R_Earth)
        P_orbital : float       Orbital period (days)
        T_eff_star : float      Host star T_eff (K)
        L_star : float          Host star luminosity (L_sun)
        semi_major_axis : float Semi-major axis (AU)
        M_star : float          Host star mass (M_sun)
        system_age_Gyr : float  System age (Gyr) — used in HITE
        eccentricity : float    Orbital eccentricity — used in HITE

        Returns
        -------
        dict  Comprehensive planet classification
        """
        result = {}

        # Basic radius classification
        result.update(self.classify_by_radius(R_planet))

        # Period-based refinement
        if P_orbital is not None:
            result.update(self.classify_by_period(R_planet, P_orbital))

        # HZ classification
        if T_eff_star is not None and L_star is not None and semi_major_axis is not None:
            hz_result = self.hz.classify_orbit(T_eff_star, L_star, semi_major_axis)
            result['hz_zone']            = hz_result['zone']
            result['insolation_S_earth'] = hz_result['insolation_S_earth']
            result['in_conservative_hz'] = hz_result['in_conservative_hz']
            result['in_optimistic_hz']   = hz_result['in_optimistic_hz']

            if hz_result['in_conservative_hz']:
                result['habitability_label'] = (
                    f"{result.get('type', result['size_class'])} (Conservative HZ)"
                )
            elif hz_result['in_optimistic_hz']:
                result['habitability_label'] = (
                    f"{result.get('type', result['size_class'])} (Optimistic HZ)"
                )
            else:
                result['habitability_label'] = result.get('type', result['size_class'])

            # HITE index
            from .stellar_classifier import StellarClassifier
            sc = StellarClassifier()
            sp_class = sc.get_spectral_type(T_eff_star)['spectral_class']
            result['hite_index'] = self.compute_hite(
                R_planet, semi_major_axis, T_eff_star, L_star,
                sp_class, eccentricity
            )

        # Mass estimate
        result['estimated_mass'] = self.estimate_mass(R_planet)

        return result

    # ------------------------------------------------------------------
    def compute_hite(self, R_planet, a_AU, T_eff_star, L_star,
                     spectral_class='G', eccentricity=0.0):
        """
        Habitability Index for Transiting Exoplanets (Barnes et al. 2015).

        HITE combines:
        1. HZ flux factor — how centered the planet is in the HZ
        2. Tidal heating factor — eccentricity-driven heating penalty
        3. Stellar type factor — habitability of the host star class
        4. Radius factor — preference for rocky/Earth-sized planets

        Returns a score in [0, 1]; higher = more potentially habitable.

        Parameters
        ----------
        R_planet : float        Planet radius (R_Earth)
        a_AU : float            Semi-major axis (AU)
        T_eff_star : float      Stellar T_eff (K)
        L_star : float          Stellar luminosity (L_sun)
        spectral_class : str    Spectral class letter ('G', 'K', etc.)
        eccentricity : float    Orbital eccentricity

        Returns
        -------
        dict
            hite_score, hz_factor, tidal_factor, stellar_factor,
            radius_factor, interpretation
        """
        # 1. HZ flux factor: Gaussian centred on the optimum flux
        # Optimum insolation for habitability (Kopparapu conservative HZ midpoint)
        # For the Sun: optimum ~ 0.7 S_Earth (midpoint of conservative HZ)
        hz = self.hz.compute_boundaries(T_eff_star, L_star)
        S_inner = hz['runaway_greenhouse']['S_eff']
        S_outer = hz['maximum_greenhouse']['S_eff']
        S_optimum = (S_inner + S_outer) / 2.0
        S_width   = (S_inner - S_outer) / 2.0  # Half-width

        S_planet = L_star / a_AU**2
        hz_factor = np.exp(-0.5 * ((S_planet - S_optimum) / S_width)**2)
        hz_factor = float(np.clip(hz_factor, 0, 1))

        # 2. Tidal heating factor: suppress for high eccentricity
        # Simple penalty: factor = exp(-5 * e^2)
        tidal_factor = float(np.exp(-5.0 * eccentricity**2))

        # 3. Stellar habitability factor
        stellar_factor = STELLAR_HABITABILITY_SCORES.get(spectral_class, 0.1)

        # 4. Radius factor: prefer Terran/Super-Earth sizes
        # Gaussian centered on 1.0 R_Earth, sigma ~ 0.5 R_Earth
        radius_factor = float(np.exp(-0.5 * ((R_planet - 1.0) / 1.0)**2))
        radius_factor = float(np.clip(radius_factor, 0, 1))

        # Weighted combination
        w = HITE_WEIGHTS
        hite = (w['hz_flux']       * hz_factor
              + w['tidal_factor']  * tidal_factor
              + w['stellar_type']  * stellar_factor
              + w['radius_factor'] * radius_factor)

        if hite > 0.7:
            interpretation = 'Potentially habitable — high priority target'
        elif hite > 0.4:
            interpretation = 'Marginally habitable — worth follow-up'
        elif hite > 0.2:
            interpretation = 'Low habitability potential'
        else:
            interpretation = 'Unlikely habitable'

        return {
            'hite_score': float(hite),
            'hz_factor': hz_factor,
            'tidal_factor': tidal_factor,
            'stellar_factor': stellar_factor,
            'radius_factor': radius_factor,
            'interpretation': interpretation,
        }

    # ------------------------------------------------------------------
    @staticmethod
    def estimate_mass(R_planet):
        """
        Estimate planet mass from radius (Chen & Kipping 2017).

        Returns
        -------
        dict  mass_M_earth, mass_M_jupiter, regime, note
        """
        for regime, params in MASS_RADIUS_RELATIONS.items():
            C, gamma = params['C'], params['gamma']
            m_min, m_max = params['M_range']
            if abs(gamma) < 1e-10:
                continue
            M_est = (R_planet / C) ** (1.0 / gamma)
            if m_min <= M_est <= m_max:
                return {
                    'mass_M_earth': float(M_est),
                    'mass_M_jupiter': float(M_est / 317.8),
                    'regime': regime,
                    'note': f'Chen & Kipping 2017 ({regime} regime)',
                }
        # Fallback
        M_fb = float(R_planet ** 2.06)
        return {
            'mass_M_earth': M_fb,
            'mass_M_jupiter': M_fb / 317.8,
            'regime': 'unknown',
            'note': 'Rough power-law (R^2.06)',
        }

    # ------------------------------------------------------------------
    def classify_population(self, radii, periods=None, T_effs=None,
                            L_stars=None, semi_major_axes=None):
        """Classify an array of planets."""
        n = len(radii)
        results = []
        for i in range(n):
            R = radii[i]
            if np.isnan(R):
                results.append({'size_class': 'unknown', 'type': 'unknown'})
                continue
            P = periods[i] if periods is not None else None
            T = T_effs[i] if T_effs is not None else None
            L = L_stars[i] if L_stars is not None else None
            a = semi_major_axes[i] if semi_major_axes is not None else None
            results.append(self.classify(R, P, T, L, a))
        return results

    # ------------------------------------------------------------------
    def print_classification(self, R_planet, P_orbital=None,
                             T_eff_star=None, L_star=None, semi_major_axis=None):
        """Pretty-print planet classification."""
        c = self.classify(R_planet, P_orbital, T_eff_star, L_star, semi_major_axis)
        print(f"{'='*60}")
        print(f"  Planet Classification Report")
        print(f"{'='*60}")
        print(f"  Radius:       {R_planet:.3f} R⊕  ({R_planet/R_JUPITER_REARTH:.4f} R_J)")
        print(f"  Size Class:   {c['size_class'].replace('_',' ').title()}")
        if 'type' in c:
            print(f"  Type:         {c['type']}")
        if P_orbital:
            print(f"  Period:       {P_orbital:.4f} days")
        if 'insolation_S_earth' in c:
            print(f"  Insolation:   {c['insolation_S_earth']:.3f} S⊕")
        if 'hz_zone' in c:
            print(f"  HZ Zone:      {c['hz_zone']}")
        if 'hite_index' in c:
            h = c['hite_index']
            print(f"  HITE Index:   {h['hite_score']:.3f} — {h['interpretation']}")
        em = c.get('estimated_mass', {})
        if em:
            print(f"  Est. Mass:    {em.get('mass_M_earth', '?'):.2f} M⊕ ({em.get('regime','?')})")
        if c.get('in_period_radius_valley'):
            print(f"  ⚠ Near period-corrected Radius Valley")
        print(f"{'='*60}")
