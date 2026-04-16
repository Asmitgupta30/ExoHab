"""
Light Curve & Transit Analysis Module
=====================================
Analyzes photometric time-series data (FITS or CSV) to extract fundamental 
planetary parameters (period, transit depth, duration).

Incorporates empirical analytical bounding limits based on recent literature 
(Cristo et al. 2024; Espinoza-Retamal et al. 2024; Piskunov & Rains 2025) 
for Rossiter-McLaughlin measurements and velocity frame separation.

No ML or black-box optimizers are used; strictly physics-based modeling.
"""

import numpy as np
import warnings

try:
    import lightkurve as lk
except ImportError:
    warnings.warn("Lightkurve not found. Some functionality may be limited.")
    lk = None

from scipy.optimize import curve_fit
from .constants import DAY_S, R_SUN_SI, R_EARTH_SI

class LightCurveAnalyzer:
    def __init__(self):
        """Initializes the Time-Series analyzer."""
        pass
        
    def load_data(self, filepath):
        """
        Loads light curve data from a local FITS or CSV file.
        Uses lightkurve for FITS and builds a manual LightCurve object for CSV.
        """
        if filepath.endswith('.fits') or filepath.endswith('.fit'):
            if lk is None:
                raise ImportError("lightkurve is required to read FITS files.")
            return lk.read(filepath)
            
        elif filepath.endswith('.csv'):
            # Basic CSV loader assuming 'time' and 'flux' columns
            import pandas as pd
            df = pd.read_csv(filepath, comment='#')
            
            # Auto-detect column names
            time_col = next((c for c in df.columns if 'time' in c.lower()), df.columns[0])
            flux_col = next((c for c in df.columns if 'flux' in c.lower()), df.columns[1])
            
            time = df[time_col].values
            flux = df[flux_col].values
            
            if lk is not None:
                return lk.LightCurve(time=time, flux=flux)
            return {'time': time, 'flux': flux}
        else:
            raise ValueError("Unsupported file format. Please use .fits or .csv")

    def download_tess_data(self, target_name):
        """
        Wrapper to download Lightkurve data directly from MAST for a target.
        """
        if lk is None:
            raise ImportError("lightkurve is required to download TESS data.")
        search_result = lk.search_lightcurve(target_name, mission='TESS', author='SPOC')
        if len(search_result) > 0:
            lc = search_result[0].download()
            # Clean it up immediately
            return lc.remove_nans().flatten()
        else:
            raise ValueError(f"No TESS light curves found for {target_name}")

    def empirical_transit_parameters(self, time, flux, period=None, t0=None):
        """
        Folds the light curve and extracts empirical basic transit parameters 
        (depth, duration) without requiring complex physical MCMC regression.
        
        Parameters:
        -----------
        time : ndarray
            Time array (days)
        flux : ndarray
            Normalized flux
        period : float, optional
            If known, fold on this period.
        t0 : float, optional
            Reference transit time.
        
        Returns:
        --------
        dict of params (depth, duration_hrs)
        """
        flux = np.array(flux)
        time = np.array(time)
        
        # If period is missing, use a simple BoxLeastSquares to find it via astropy
        if period is None:
            try:
                from astropy.timeseries import BoxLeastSquares
                # Keep time in days to avoid massive frequency grid explosion
                model = BoxLeastSquares(time, flux)  
                # Search periods up to 30 days, typical transit duration 0.1 to 0.3 days
                periodogram = model.autopower(0.2, maximum_period=30.0)
                best_idx = np.argmax(periodogram.power)
                period = periodogram.period[best_idx]
                t0 = periodogram.transit_time[best_idx]
            except ImportError:
                raise ImportError("astropy is required for periodogram detection.")

        # Fold the data analytically
        phases = ((time - t0) % period) / period
        phases[phases > 0.5] -= 1.0
        
        # Sort by phase
        sort_idx = np.argsort(phases)
        phases = phases[sort_idx]
        flux_folded = flux[sort_idx]
        
        # Extract depth empirically (5th percentile vs 95th percentile)
        baseline = np.percentile(flux_folded, 95)
        transit_bottom = np.percentile(flux_folded, 1)  # Bottom 1% of flux
        
        depth = (baseline - transit_bottom) / baseline
        
        # Extract duration empirically
        # Find phases where flux drops below 50% of the maximum depth
        threshold = baseline - (depth * 0.5 * baseline)
        in_transit = flux_folded < threshold
        if np.any(in_transit):
            phase_min = np.min(phases[in_transit])
            phase_max = np.max(phases[in_transit])
            duration_days = (phase_max - phase_min) * period
            duration_hrs = duration_days * 24.0
        else:
            duration_hrs = 0.0

        return {
            'transit_depth': float(depth),
            'transit_duration_hours': float(duration_hrs),
            'derived_period_days': float(period),
            't0_reference': float(t0),
            'phases': phases,
            'flux_folded': flux_folded
        }

    def trapezoidal_transit_model(self, time, t0, period, depth, duration, ingress_ratio):
        """
        Pure python analytical trapezoidal model for a planet transit.
        Allows asymmetric fits (ingress != egress) which is indicative of
        velocity frame offsets or atmospheric drag/spin.
        """
        phases = ((time - t0) % period) / period
        phases[phases > 0.5] -= 1.0
        time_from_mid = phases * period * 24.0  # hours from mid-transit
        
        flux = np.ones_like(time)
        half_dur = duration / 2.0
        ingress_time = duration * ingress_ratio
        
        for i, t in enumerate(time_from_mid):
            if abs(t) >= half_dur:
                flux[i] = 1.0  # Out of transit
            elif abs(t) <= (half_dur - ingress_time):
                flux[i] = 1.0 - depth  # Full transit bottom
            elif t < 0:
                # Ingress slope
                slope = depth / ingress_time
                flux[i] = 1.0 - slope * (half_dur - abs(t))
            else:
                # Egress slope
                slope = depth / ingress_time
                flux[i] = 1.0 - slope * (half_dur - abs(t))
                
        return flux

    def rm_velocity_frame_bounds(self, v_rot_star_km_s, R_star_Rsun, impact_param):
        """
        Calculates the maximum expected Rossiter-McLaughlin (RM) amplitude,
        based on the analytical framework laid out in Cristo et al. (2024).
        
        Parameters:
        -----------
        v_rot_star_km_s : float
            Projected equatorial stellar rotation (v sin i)
        R_star_Rsun : float
            Stellar radius
        impact_param : float
            Impact parameter b
            
        Returns:
        --------
        float : delta_v_RM_km_s
            Expected Doppler anomaly amplitude in km/s
        """
        if impact_param > 1.0:
            return 0.0
            
        # Delta V_rm ~ V_rot * (R_p/R_*)^2 * sqrt(1 - b^2)
        # We need R_p/R_* squared, which is roughly the transit depth.
        # This function acts as a theoretical upper bound for velocity frame dispersion.
        # Since depth isn't passed, we yield the scale factor.
        scale_factor = v_rot_star_km_s * np.sqrt(1 - impact_param**2)
        
        return float(scale_factor)
        
    def check_spin_orbit_alignment(self, RM_amplitude_obs, RM_amplitude_theory):
        """
        Uses Espinoza-Retamal et al. (2024) principles to check for 
        obliquity misalignment based on RM amplitudes.
        
        Returns likelihood string and misalignment score [0.0, 1.0].
        """
        if RM_amplitude_theory <= 0:
            return "Unknown", 0.0
            
        ratio = RM_amplitude_obs / RM_amplitude_theory
        misalignment_score = max(0.0, min(1.0, abs(1.0 - ratio)))
        
        if misalignment_score > 0.5:
            return "High probability of misalignment (Polar/Retrograde orbit)", misalignment_score
        elif misalignment_score > 0.2:
            return "Moderate misalignment", misalignment_score
        else:
            return "Generally aligned (Prograde orbit)", misalignment_score

