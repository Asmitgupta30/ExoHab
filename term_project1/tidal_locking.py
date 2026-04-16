"""
Tidal Locking Estimator
========================
Estimates tidal synchronization timescale and probability using:
  1. Classical τ_sync formula (Gladman et al. 1996 / Goldreich & Soter 1966)
  2. Atmospheric redshift / blueshift analysis from transit ingress vs egress
     — directly usable with real spectroscopic transmission data

For a tidally locked planet with equatorial super-rotating jets:
  - Net blueshift in transmission spectrum (Snellen et al. 2010, HD 209458b: ~2 km/s)
  - Ingress / egress velocity asymmetry (Louden & Wheatley 2015, HD 189733b: ~1.7 km/s)

References:
  - Gladman et al. 1996, Icarus, 122, 166
  - Goldreich & Soter 1966, Icarus, 5, 375
  - Showman & Polvani 2011, ApJ, 738, 71
  - Snellen et al. 2010, Nature, 465, 1049
  - Louden & Wheatley 2015, ApJ, 814, L24
"""

import numpy as np
from .constants import (
    G_SI, M_SUN_SI, M_EARTH_SI, R_EARTH_SI, AU_M, DAY_S, YEAR_S,
    EARTH_OMEGA, TIDAL_Q, LOVE_NUMBER_K2, R_JUPITER_REARTH,
    MASS_RADIUS_RELATIONS, C_KM_S
)


class TidalLockingEstimator:
    """
    Estimate tidal locking probability and detect atmospheric wind signatures.

    Tidal locking assessment:
    - Synchronization timescale (Gladman 1996)
    - Comparison with system age
    - Sensitivity analysis over Q–k₂ parameter space

    Atmospheric wind detection from transit spectroscopy:
    - Ingress vs egress velocity asymmetry
    - Cross-correlation or line-center method
    - Physical interpretation (day-night flow, super-rotating jet)
    """

    def __init__(self):
        pass

    # ------------------------------------------------------------------
    @staticmethod
    def _estimate_planet_mass_kg(R_planet_Rearth):
        """Estimate planet mass (kg) from radius via Chen & Kipping (2017)."""
        for _, params in MASS_RADIUS_RELATIONS.items():
            C, gamma = params['C'], params['gamma']
            m_min, m_max = params['M_range']
            if abs(gamma) < 1e-10:
                continue
            M_est = (R_planet_Rearth / C) ** (1.0 / gamma)
            if m_min <= M_est <= m_max:
                return M_est * M_EARTH_SI
        return (R_planet_Rearth ** 2.06) * M_EARTH_SI

    # ------------------------------------------------------------------
    @staticmethod
    def sync_timescale(a_AU, M_star_Msun, R_planet_Rearth,
                       Q=100, k2=0.299, omega0=None,
                       planet_type='rocky_earth_like',
                       M_planet_Mearth=None):
        """
        Tidal synchronization timescale (Gladman et al. 1996).

        τ_sync = (2π ξ / 9) × ω₀ × M_p × Q × a⁶ / (G × k₂ × M_*² × R_p³)

        ξ ≈ 0.33 for rocky, 0.25 for gas giants.

        Parameters
        ----------
        a_AU : float            Semi-major axis (AU)
        M_star_Msun : float     Stellar mass (M_sun)
        R_planet_Rearth : float Planet radius (R_Earth)
        Q : float               Tidal dissipation factor
        k2 : float              Love number
        omega0 : float          Initial spin rate (rad/s), default Earth's
        planet_type : str       For Q/k2 defaults
        M_planet_Mearth : float Optional planet mass override

        Returns
        -------
        dict  tau_sync_yr, tau_sync_Gyr, tau_sync_log10_yr, parameters_used
        """
        if planet_type in TIDAL_Q and Q == 100:
            Q = TIDAL_Q[planet_type]
        if planet_type in LOVE_NUMBER_K2 and k2 == 0.299:
            k2 = LOVE_NUMBER_K2[planet_type]
        if omega0 is None:
            omega0 = EARTH_OMEGA

        a   = a_AU * AU_M
        M_s = M_star_Msun * M_SUN_SI
        R_p = R_planet_Rearth * R_EARTH_SI
        M_p = (M_planet_Mearth * M_EARTH_SI
               if M_planet_Mearth is not None
               else TidalLockingEstimator._estimate_planet_mass_kg(R_planet_Rearth))

        xi  = 0.25 if planet_type in ('gas_giant', 'ice_giant') else 0.33
        C   = 2.0 * np.pi * xi / 9.0

        tau_s  = (C * omega0 * M_p * Q * a**6) / (G_SI * k2 * M_s**2 * R_p**3)
        tau_yr = tau_s / YEAR_S
        tau_Gy = tau_yr / 1e9

        return {
            'tau_sync_yr':       tau_yr,
            'tau_sync_Gyr':      tau_Gy,
            'tau_sync_log10_yr': np.log10(max(tau_yr, 1e-30)),
            'parameters_used': {
                'a_AU': a_AU, 'M_star_Msun': M_star_Msun,
                'R_planet_Rearth': R_planet_Rearth,
                'M_planet_Mearth': M_p / M_EARTH_SI,
                'Q': Q, 'k2': k2, 'omega0_rad_s': omega0,
                'planet_type': planet_type, 'xi': xi,
            }
        }

    # ------------------------------------------------------------------
    def estimate(self, a_AU, M_star_Msun, R_planet_Rearth,
                 system_age_gyr=None, Q=100, k2=0.299,
                 planet_type='rocky_earth_like'):
        """
        Determine if a planet is likely tidally locked.

        Compares τ_sync with system age to assess locking probability.

        Returns
        -------
        dict
            is_tidally_locked, confidence, description,
            tau_sync_Gyr, system_age_Gyr, age_to_tau_ratio, parameters
        """
        if system_age_gyr is None:
            system_age_gyr = 5.0

        # Auto-infer planet type from radius
        if planet_type == 'rocky_earth_like':
            if R_planet_Rearth > 6.0:   planet_type = 'gas_giant'
            elif R_planet_Rearth > 4.0: planet_type = 'ice_giant'
            elif R_planet_Rearth > 2.0: planet_type = 'icy'

        tau      = self.sync_timescale(a_AU, M_star_Msun, R_planet_Rearth,
                                       Q, k2, planet_type=planet_type)
        tau_gyr  = tau['tau_sync_Gyr']
        ratio    = system_age_gyr / tau_gyr if tau_gyr > 0 else np.inf

        if ratio > 10:
            locked, conf = True, 'high'
            desc = (f"Very likely tidally locked. "
                    f"Age ({system_age_gyr:.2f} Gyr) >> τ_sync ({tau_gyr:.3g} Gyr).")
        elif ratio > 1:
            locked, conf = True, 'moderate'
            desc = (f"Likely tidally locked. "
                    f"Age ({system_age_gyr:.2f} Gyr) > τ_sync ({tau_gyr:.3g} Gyr). "
                    f"Q and k₂ uncertainties could alter this.")
        elif ratio > 0.1:
            locked, conf = False, 'uncertain'
            desc = (f"Uncertain. Age ({system_age_gyr:.2f} Gyr) "
                    f"~ τ_sync ({tau_gyr:.3g} Gyr). "
                    f"Possibly pseudo-synchronous rotation.")
        else:
            locked, conf = False, 'high'
            desc = (f"Not tidally locked. "
                    f"Age ({system_age_gyr:.2f} Gyr) << τ_sync ({tau_gyr:.3g} Gyr).")

        return {
            'is_tidally_locked': locked,
            'confidence': conf,
            'description': desc,
            'tau_sync_Gyr': tau_gyr,
            'system_age_Gyr': system_age_gyr,
            'age_to_tau_ratio': float(ratio),
            'parameters': tau['parameters_used'],
        }

    # ------------------------------------------------------------------
    def tidal_locking_zone(self, M_star_Msun, system_age_gyr=5.0,
                           R_planet_Rearth=1.0, Q=100, k2=0.299,
                           planet_type='rocky_earth_like'):
        """
        Maximum orbital distance at which a planet would be tidally locked
        within the given system age.

        Solves τ_sync(a_max) = system_age for a_max.

        Returns
        -------
        dict  a_lock_AU, P_lock_days, M_star_Msun, system_age_Gyr
        """
        if planet_type in TIDAL_Q:   Q  = TIDAL_Q[planet_type]
        if planet_type in LOVE_NUMBER_K2: k2 = LOVE_NUMBER_K2[planet_type]

        tau_s  = system_age_gyr * 1e9 * YEAR_S
        M_s    = M_star_Msun * M_SUN_SI
        R_p    = R_planet_Rearth * R_EARTH_SI
        M_p    = self._estimate_planet_mass_kg(R_planet_Rearth)
        xi     = 0.25 if planet_type in ('gas_giant', 'ice_giant') else 0.33
        C      = 2.0 * np.pi * xi / 9.0

        a_m  = (tau_s * G_SI * k2 * M_s**2 * R_p**3
                / (C * EARTH_OMEGA * M_p * Q)) ** (1.0/6.0)
        a_AU = a_m / AU_M
        P_s  = 2 * np.pi * np.sqrt(a_m**3 / (G_SI * M_s))

        return {
            'a_lock_AU': float(a_AU),
            'P_lock_days': float(P_s / DAY_S),
            'M_star_Msun': M_star_Msun,
            'system_age_Gyr': system_age_gyr,
            'planet_type': planet_type,
        }

    # ------------------------------------------------------------------
    @staticmethod
    def atmospheric_wind_signature(v_ingress_km_s, v_egress_km_s,
                                   v_err_km_s=None):
        """
        Analyze atmospheric wind signatures from transit spectroscopy.

        Physical picture (Showman & Polvani 2011):
          For a tidally locked planet, equatorial super-rotating jets
          redirect day-side heat toward the leading (evening) limb:
          - Ingress probes the MORNING limb → redshifted (receding)
          - Egress probes the EVENING limb  → blueshifted (approaching)
          - Disk-integrated: net blueshift
          HD 209458b: ~2 km/s blueshift (Snellen et al. 2010)
          HD 189733b: ~1.7 km/s (Louden & Wheatley 2015)

        Parameters
        ----------
        v_ingress_km_s : float   RV shift during ingress (km/s)
                                 negative = blueshift = wind toward observer
        v_egress_km_s : float    RV shift during egress (km/s)
        v_err_km_s : float, opt  Measurement uncertainty (km/s); used for
                                 significance assessment

        Returns
        -------
        dict
            wind_pattern, tidal_locked_indicator, v_ingress_km_s,
            v_egress_km_s, delta_v_km_s, mean_shift_km_s,
            asymmetry_km_s, significance_sigma, description,
            physical_interpretation
        """
        delta_v    = v_egress_km_s - v_ingress_km_s  # positive = prograde jet
        mean_v     = (v_ingress_km_s + v_egress_km_s) / 2.0
        asymmetry  = abs(delta_v)

        # Significance (number of sigma)
        significance = asymmetry / v_err_km_s if v_err_km_s else None

        THRESHOLD_ASYM = 0.5    # km/s — minimum detectable asymmetry
        THRESHOLD_NET  = 0.5    # km/s — minimum net blueshift

        if v_ingress_km_s < -THRESHOLD_NET and v_egress_km_s > THRESHOLD_NET:
            pattern = 'Equatorial super-rotation (prograde jet)'
            locked  = True
            phys    = ('Ingress (morning limb) shows redshift; '
                       'egress (evening limb) shows blueshift. '
                       'Consistent with strong equatorial super-rotating jet '
                       'on a tidally locked planet.')
            desc    = (f'Strong limb asymmetry Δv={delta_v:.2f} km/s. '
                       f'Net shift {mean_v:.2f} km/s.')

        elif mean_v < -THRESHOLD_NET:
            pattern = 'Net atmospheric blueshift (day-to-night flow)'
            locked  = True
            phys    = ('Disk-integrated blueshift indicates atmospheric flow '
                       'from the irradiated day side toward the observer. '
                       'Typical for tidally locked planets with night-side '
                       'convergence and day-to-night winds.')
            desc    = (f'Net blueshift {abs(mean_v):.2f} km/s. '
                       f'Asymmetry {asymmetry:.2f} km/s.')

        elif asymmetry > THRESHOLD_ASYM:
            pattern = 'Moderate asymmetry — possible partial synchronization'
            locked  = None
            phys    = ('Moderate ingress-egress asymmetry detected. '
                       'Could indicate partial tidal synchronization, '
                       'spin-orbit resonance, or asymmetric cloud coverage.')
            desc    = f'Asymmetry {asymmetry:.2f} km/s (below threshold for confident detection).'

        else:
            pattern = 'Symmetric / No strong wind signature'
            locked  = False
            phys    = ('No significant ingress-egress asymmetry. '
                       'Planet may be freely rotating, have weak atmospheric '
                       'circulation, or be observed with insufficient S/N.')
            desc    = f'Δv={delta_v:.2f} km/s — consistent with no wind detection.'

        result = {
            'wind_pattern': pattern,
            'tidal_locked_indicator': locked,
            'v_ingress_km_s': v_ingress_km_s,
            'v_egress_km_s':  v_egress_km_s,
            'delta_v_km_s':   float(delta_v),
            'mean_shift_km_s': float(mean_v),
            'asymmetry_km_s': float(asymmetry),
            'significance_sigma': (float(significance) if significance else None),
            'description': desc,
            'physical_interpretation': phys,
        }
        return result

    # ------------------------------------------------------------------
    @staticmethod
    def transmission_spectrum_shift(wavelengths, flux_ingress, flux_egress,
                                    rest_wavelength=None):
        """
        Compute radial velocity shift between ingress and egress spectra.

        Two methods:
        1. Line-center fitting (if rest_wavelength given)
           — fits a parabola to the absorption minimum near the rest wavelength
        2. Cross-correlation (default)
           — maximizes correlation between the two spectra

        Parameters
        ----------
        wavelengths : array-like    Wavelength array (any units)
        flux_ingress : array-like   Normalized flux during ingress
        flux_egress : array-like    Normalized flux during egress
        rest_wavelength : float, optional   Reference line wavelength

        Returns
        -------
        dict  velocity_shift_km_s, method, and method-specific diagnostics
        """
        wavelengths  = np.asarray(wavelengths, dtype=float)
        flux_ingress = np.asarray(flux_ingress, dtype=float)
        flux_egress  = np.asarray(flux_egress, dtype=float)

        if rest_wavelength is not None:
            # Line-center method
            window = np.abs(wavelengths - rest_wavelength) < 5.0
            if np.sum(window) < 3:
                return {'error': 'Insufficient data near rest wavelength'}

            wl_w = wavelengths[window]

            def _find_center(wl, fl):
                idx_min = np.argmin(fl)
                lo = max(0, idx_min - 2)
                hi = min(len(fl), idx_min + 3)
                if hi - lo < 3:
                    return wl[idx_min]
                coeffs = np.polyfit(wl[lo:hi], fl[lo:hi], 2)
                if coeffs[0] > 0:
                    return -coeffs[1] / (2 * coeffs[0])
                return wl[idx_min]

            c_in  = _find_center(wl_w, flux_ingress[window])
            c_eg  = _find_center(wl_w, flux_egress[window])
            d_lam = c_eg - c_in
            v_shift = (d_lam / rest_wavelength) * C_KM_S

            return {
                'method': 'line_center',
                'rest_wavelength': rest_wavelength,
                'center_ingress': float(c_in),
                'center_egress':  float(c_eg),
                'delta_lambda': float(d_lam),
                'velocity_shift_km_s': float(v_shift),
            }

        else:
            # Cross-correlation method
            f_in = (flux_ingress - np.mean(flux_ingress)) / (np.std(flux_ingress) + 1e-30)
            f_eg = (flux_egress  - np.mean(flux_egress))  / (np.std(flux_egress) + 1e-30)

            corr      = np.correlate(f_in, f_eg, mode='full')
            lag       = np.arange(-len(f_in) + 1, len(f_in))
            peak_idx  = np.argmax(corr)
            pix_shift = int(lag[peak_idx])

            dl_per_pix   = float(np.median(np.diff(wavelengths)))
            lam_center   = float(np.median(wavelengths))
            v_shift      = (pix_shift * dl_per_pix / lam_center) * C_KM_S

            return {
                'method': 'cross_correlation',
                'pixel_shift': pix_shift,
                'velocity_shift_km_s': float(v_shift),
                'correlation_peak': float(corr[peak_idx]),
            }

    # ------------------------------------------------------------------
    def sensitivity_analysis(self, a_AU, M_star_Msun, R_planet_Rearth,
                             system_age_gyr=5.0):
        """
        Tidal locking sensitivity over plausible Q–k₂ parameter space.

        Returns
        -------
        dict
            detailed_results (list), lock_probability,
            n_locked_scenarios, total_scenarios, system_params
        """
        Q_values  = [10, 50, 100, 500, 1000, 1e4, 1e5]
        k2_values = [0.1, 0.2, 0.3, 0.4, 0.5]

        results = []
        for Q in Q_values:
            for k2 in k2_values:
                tau   = self.sync_timescale(a_AU, M_star_Msun, R_planet_Rearth,
                                            Q=Q, k2=k2)
                ratio = system_age_gyr / tau['tau_sync_Gyr'] if tau['tau_sync_Gyr'] > 0 else np.inf
                results.append({
                    'Q': Q, 'k2': k2,
                    'tau_sync_Gyr': tau['tau_sync_Gyr'],
                    'age_to_tau_ratio': float(ratio),
                    'locked': ratio > 1,
                })

        n_locked = sum(1 for r in results if r['locked'])
        total    = len(results)

        return {
            'detailed_results': results,
            'lock_probability': float(n_locked / total),
            'n_locked_scenarios': n_locked,
            'total_scenarios': total,
            'system_params': {
                'a_AU': a_AU, 'M_star_Msun': M_star_Msun,
                'R_planet_Rearth': R_planet_Rearth,
                'system_age_Gyr': system_age_gyr,
            },
        }

    # ------------------------------------------------------------------
    def earth_benchmark(self):
        """Validate: Earth should NOT be tidally locked; Moon SHOULD be."""
        earth = self.estimate(1.0, 1.0, 1.0, system_age_gyr=4.6,
                              Q=100, k2=0.299, planet_type='rocky_earth_like')
        moon_tau = self.sync_timescale(
            a_AU=0.00257, M_star_Msun=3.0e-6, R_planet_Rearth=0.2727,
            Q=27, k2=0.024)
        return {
            'earth': {**earth, 'expected_locked': False,
                      'test_passed': not earth['is_tidally_locked']},
            'moon_tau_sync': moon_tau,
        }

    # ------------------------------------------------------------------
    def print_estimate(self, a_AU, M_star_Msun, R_planet_Rearth,
                       system_age_gyr=None, planet_type='rocky_earth_like'):
        """Pretty-print tidal locking assessment."""
        r = self.estimate(a_AU, M_star_Msun, R_planet_Rearth,
                          system_age_gyr, planet_type=planet_type)
        print(f"{'='*62}")
        print(f"  Tidal Locking Assessment")
        print(f"{'='*62}")
        print(f"  a = {a_AU:.4f} AU  |  M* = {M_star_Msun:.3f} M☉  "
              f"|  Rp = {R_planet_Rearth:.3f} R⊕")
        print(f"  System age: {r['system_age_Gyr']:.2f} Gyr  "
              f"|  Planet type: {r['parameters']['planet_type']}")
        print(f"{'─'*62}")
        print(f"  τ_sync:          {r['tau_sync_Gyr']:.4g} Gyr")
        print(f"  Age / τ_sync:    {r['age_to_tau_ratio']:.4g}")
        print(f"  Tidally locked:  {'YES ✓' if r['is_tidally_locked'] else 'NO ✗'}")
        print(f"  Confidence:      {r['confidence']}")
        print(f"{'─'*62}")
        print(f"  {r['description']}")
        print(f"{'='*62}")
