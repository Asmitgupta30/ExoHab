"""
Stellar Classifier
==================
Characterizes host stars: spectral type, solar comparison, XUV flux evolution,
and habitability-relevant stellar properties.

References:
  - Morgan-Keenan spectral classification
  - Pecaut & Mamajek (2013) — Modern spectral type calibrations
  - Johnstone et al. (2021) / Ribas et al. (2005) — XUV evolution
  - Barnes et al. (2015) — Stellar habitability scores
"""

import numpy as np
from .constants import (
    T_EFF_SUN, SPECTRAL_TYPES,
    XUV_PARAMETERS, STELLAR_HABITABILITY_SCORES
)


class StellarClassifier:
    """
    Classify and characterize host stars.

    Provides:
    - Morgan-Keenan spectral typing
    - Super/sub-solar composite classification
    - XUV flux estimation (stellar activity / atmospheric erosion)
    - Main-sequence lifetime and parameter estimation
    """

    # Pecaut & Mamajek (2013) sub-type T_eff calibration
    SPECTRAL_SUBTYPE_TEFF = {
        'O': [50000, 48000, 44000, 41000, 38000, 35500, 33500, 32000, 31000, 30000],
        'B': [30000, 25000, 20600, 17000, 16400, 15700, 14500, 14000, 12300, 10700],
        'A': [10000, 9500, 9000, 8500, 8250, 8000, 7800, 7500, 7350, 7200],
        'F': [7200, 7000, 6810, 6720, 6640, 6510, 6340, 6240, 6170, 6060],
        'G': [5980, 5900, 5770, 5720, 5680, 5660, 5600, 5550, 5480, 5380],
        'K': [5280, 5170, 5040, 4840, 4620, 4450, 4200, 4050, 3970, 3880],
        'M': [3850, 3700, 3550, 3400, 3200, 3050, 2800, 2650, 2600, 2500],
    }

    # Main sequence M(T_eff) relation (interpolation table)
    MS_MASS_TEMP = [
        (2500, 0.08), (2800, 0.12), (3000, 0.16), (3200, 0.21),
        (3400, 0.27), (3700, 0.39), (3850, 0.45), (4000, 0.51),
        (4200, 0.59), (4500, 0.67), (4800, 0.74), (5000, 0.79),
        (5200, 0.84), (5500, 0.92), (5780, 1.00), (6000, 1.06),
        (6200, 1.14), (6500, 1.26), (6800, 1.36), (7200, 1.50),
        (7500, 1.60), (8000, 1.75), (8500, 1.90), (9000, 2.05),
        (9500, 2.20), (10000, 2.35),
    ]

    def __init__(self):
        pass

    # ------------------------------------------------------------------
    def get_spectral_type(self, T_eff):
        """
        Determine spectral type from effective temperature.

        Returns
        -------
        dict
            spectral_class, subtype, full_type, luminosity_class,
            full_designation, description
        """
        spectral_class = 'M'
        for stype, (t_min, t_max) in SPECTRAL_TYPES.items():
            if t_min <= T_eff < t_max:
                spectral_class = stype
                break

        subtype = 5
        if spectral_class in self.SPECTRAL_SUBTYPE_TEFF:
            for i, t_boundary in enumerate(self.SPECTRAL_SUBTYPE_TEFF[spectral_class]):
                if T_eff >= t_boundary:
                    subtype = i
                    break
            else:
                subtype = 9

        descriptions = {
            'O': 'Blue supergiant, extremely hot and luminous',
            'B': 'Blue-white star, very hot main-sequence',
            'A': 'White star, Sirius/Vega type',
            'F': 'Yellow-white star, slightly hotter than Sun',
            'G': 'Yellow star, solar type — ideal for habitability',
            'K': 'Orange dwarf, quieter and longer-lived than Sun',
            'M': 'Red dwarf, most common, long-lived but flares frequently',
            'L': 'Brown dwarf / ultracool, not a true main-sequence star',
            'T': 'Cold brown dwarf',
            'Y': 'Ultra-cold brown dwarf',
        }

        return {
            'spectral_class': spectral_class,
            'subtype': subtype,
            'full_type': f'{spectral_class}{subtype}',
            'luminosity_class': 'V',
            'full_designation': f'{spectral_class}{subtype}V',
            'description': descriptions.get(spectral_class, 'Unknown type'),
            'habitability_score': STELLAR_HABITABILITY_SCORES.get(spectral_class, 0.1),
        }

    # ------------------------------------------------------------------
    def classify_solar(self, T_eff=None, L_star=None, R_star=None,
                       M_star=None, Fe_H=None):
        """
        Classify star as super-solar, solar-like, or sub-solar.

        Uses a composite scoring system across all available parameters.

        Returns
        -------
        dict
            classification, score, details, n_parameters
        """
        scores = []
        details = {}

        if T_eff is not None:
            ratio = T_eff / T_EFF_SUN
            scores.append(ratio - 1.0)
            details['T_eff'] = {
                'value': T_eff, 'solar': T_EFF_SUN, 'ratio': ratio,
                'assessment': 'hotter' if ratio > 1 else 'cooler'
            }

        if L_star is not None:
            log_ratio = np.log10(L_star)
            scores.append(np.clip(log_ratio, -2, 2) / 2)
            details['L_star'] = {
                'value': L_star, 'solar': 1.0, 'ratio': L_star,
                'assessment': 'brighter' if L_star > 1 else 'dimmer'
            }

        if R_star is not None:
            ratio = R_star
            scores.append((ratio - 1.0) * 0.5)
            details['R_star'] = {
                'value': R_star, 'solar': 1.0, 'ratio': ratio,
                'assessment': 'larger' if ratio > 1 else 'smaller'
            }

        if M_star is not None:
            scores.append(M_star - 1.0)
            details['M_star'] = {
                'value': M_star, 'solar': 1.0, 'ratio': M_star,
                'assessment': 'more massive' if M_star > 1 else 'less massive'
            }

        if Fe_H is not None:
            scores.append(np.clip(Fe_H, -1, 1))
            details['Fe_H'] = {
                'value': Fe_H, 'solar': 0.0, 'ratio': 10**Fe_H,
                'assessment': 'metal-rich' if Fe_H > 0 else 'metal-poor'
            }

        if not scores:
            return {'classification': 'unknown', 'score': 0.0,
                    'details': details, 'n_parameters': 0}

        composite = float(np.mean(scores))
        if composite > 0.05:
            classification = 'super-solar'
        elif composite < -0.05:
            classification = 'sub-solar'
        else:
            classification = 'solar-like'

        return {
            'classification': classification,
            'score': composite,
            'details': details,
            'n_parameters': len(scores),
        }

    # ------------------------------------------------------------------
    def estimate_xuv_flux(self, T_eff, L_star, age_Gyr, a_AU):
        """
        Estimate XUV flux at a given orbital distance.

        Uses the power-law decay model of Ribas et al. (2005) /
        Johnstone et al. (2021):
            L_XUV/L_bol = f_sat          for t < t_sat
            L_XUV/L_bol = f_sat*(t/t_sat)^{-alpha}   for t >= t_sat

        Parameters
        ----------
        T_eff : float   Stellar T_eff (K)
        L_star : float  Stellar luminosity (L_sun)
        age_Gyr : float System age (Gyr)
        a_AU : float    Orbital semi-major axis (AU)

        Returns
        -------
        dict
            L_XUV_Lsun, flux_XUV_at_planet (W/m^2), regime, notes
        """
        from .constants import L_SUN_SI, AU_M

        # Get spectral class for XUV parameters
        sp = self.get_spectral_type(T_eff)
        sc = sp['spectral_class']
        params = XUV_PARAMETERS.get(sc, XUV_PARAMETERS['G'])

        f_sat    = params['f_sat']
        t_sat    = params['t_sat_Gyr']
        alpha    = params['alpha']

        if age_Gyr <= t_sat:
            ratio = f_sat
            regime = 'saturated'
        else:
            ratio = f_sat * (age_Gyr / t_sat) ** (-alpha)
            regime = 'decaying'

        L_XUV = ratio * L_star  # in L_sun units
        L_XUV_W = L_XUV * L_SUN_SI  # Watts

        # Flux at planet (W/m^2)
        area = 4 * np.pi * (a_AU * AU_M)**2
        flux_XUV = L_XUV_W / area

        # Earth reference XUV flux ~ 4.64 erg/cm^2/s ~ 4.64e-3 W/m^2
        flux_XUV_earth_units = flux_XUV / 4.64e-3

        return {
            'L_XUV_Lsun': L_XUV,
            'L_XUV_to_Lbol': ratio,
            'flux_XUV_W_m2': flux_XUV,
            'flux_XUV_earth_units': flux_XUV_earth_units,
            'regime': regime,
            'spectral_class': sc,
            'note': (
                f"XUV {'saturated' if regime == 'saturated' else 'decaying'} phase "
                f"(t_sat={t_sat} Gyr). "
                f"Flux = {flux_XUV_earth_units:.2f} × Earth's XUV."
            )
        }

    # ------------------------------------------------------------------
    def estimate_mass_from_teff(self, T_eff):
        """Estimate stellar mass (M_sun) from T_eff via main-sequence relation."""
        temps  = [t for t, m in self.MS_MASS_TEMP]
        masses = [m for t, m in self.MS_MASS_TEMP]
        return float(np.interp(T_eff, temps, masses))

    def estimate_luminosity(self, T_eff, R_star=None):
        """
        Estimate luminosity (L_sun).
        With R_star: Stefan-Boltzmann: L = R²(T/T☉)⁴
        Without: main-sequence approximation via M-L relation.
        """
        if R_star is not None:
            return float(R_star**2 * (T_eff / T_EFF_SUN)**4)
        M = self.estimate_mass_from_teff(T_eff)
        return float(M ** 3.5)

    def estimate_radius(self, T_eff=None, M_star=None):
        """Estimate stellar radius (R_sun): R ~ M^0.8."""
        if M_star is not None:
            return float(M_star ** 0.8)
        M = self.estimate_mass_from_teff(T_eff)
        return float(M ** 0.8)

    def estimate_lifetime(self, M_star):
        """Estimate main-sequence lifetime (Gyr): τ ~ 10 × M^{-2.5}."""
        return float(10.0 * M_star / (M_star ** 3.5))

    # ------------------------------------------------------------------
    def classify(self, T_eff, L_star=None, R_star=None, M_star=None,
                 Fe_H=None, log_g=None, age_Gyr=None, a_AU=None):
        """
        Comprehensive stellar classification.

        Returns
        -------
        dict
            spectral_type, solar_classification, parameters,
            ms_lifetime_Gyr, [xuv_flux if age_Gyr and a_AU given]
        """
        spectral = self.get_spectral_type(T_eff)

        M_est = M_star if M_star is not None else self.estimate_mass_from_teff(T_eff)
        L_est = L_star if L_star is not None else self.estimate_luminosity(T_eff, R_star)
        R_est = R_star if R_star is not None else self.estimate_radius(T_eff=T_eff)

        solar_class = self.classify_solar(T_eff, L_star, R_star, M_star, Fe_H)
        lifetime = self.estimate_lifetime(M_est)

        result = {
            'spectral_type': spectral,
            'solar_classification': solar_class,
            'parameters': {
                'T_eff_K': T_eff,
                'L_star_Lsun': L_est,
                'R_star_Rsun': R_est,
                'M_star_Msun': M_est,
                'Fe_H': Fe_H,
                'log_g': log_g,
                'L_estimated': L_star is None,
                'R_estimated': R_star is None,
                'M_estimated': M_star is None,
            },
            'ms_lifetime_Gyr': lifetime,
        }

        if age_Gyr is not None and a_AU is not None:
            result['xuv_flux'] = self.estimate_xuv_flux(T_eff, L_est, age_Gyr, a_AU)

        return result

    # ------------------------------------------------------------------
    def print_classification(self, T_eff, L_star=None, R_star=None,
                             M_star=None, Fe_H=None):
        """Pretty-print stellar classification."""
        c = self.classify(T_eff, L_star, R_star, M_star, Fe_H)
        sp = c['spectral_type']
        sc = c['solar_classification']
        p  = c['parameters']

        print(f"{'='*60}")
        print(f"  Stellar Classification Report")
        print(f"{'='*60}")
        print(f"  Spectral Type:     {sp['full_designation']}")
        print(f"  Description:       {sp['description']}")
        print(f"  Habitability Score:{sp['habitability_score']:.2f}")
        print(f"  Solar Class:       {sc['classification'].upper()} (score: {sc['score']:+.3f})")
        print(f"{'─'*60}")
        est = ' (est.)' if p['L_estimated'] else ''
        print(f"  T_eff:     {p['T_eff_K']:.0f} K")
        print(f"  L_star:    {p['L_star_Lsun']:.4f} L☉{est}")
        est = ' (est.)' if p['R_estimated'] else ''
        print(f"  R_star:    {p['R_star_Rsun']:.4f} R☉{est}")
        est = ' (est.)' if p['M_estimated'] else ''
        print(f"  M_star:    {p['M_star_Msun']:.4f} M☉{est}")
        if p['Fe_H'] is not None:
            print(f"  [Fe/H]:    {p['Fe_H']:+.3f} dex")
        print(f"  MS Life:   {c['ms_lifetime_Gyr']:.2f} Gyr")
        print(f"{'='*60}")
