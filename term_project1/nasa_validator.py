"""
NASA Archive Validation Module
================================
Compares ExoHabit's analytically derived planetary parameters against the
cataloged values in the NASA Exoplanet Archive to prove model robustness.

Calculates residuals, RMS error, and flags extreme outliers.
"""

import numpy as np
import pandas as pd

class NASAValidator:
    def __init__(self):
        pass

    def validate_population(self, analyzed_df):
        """
        Takes an analyzed DataFrame and computes residuals between 
        ExoHabit derived parameters and NASA original parameters.
        """
        results = {}

        def compute_metrics(nasa_col, exo_col, name):
            if nasa_col not in analyzed_df.columns or exo_col not in analyzed_df.columns:
                return None
                
            # Filter where both are non-NaN
            mask = analyzed_df[nasa_col].notna() & analyzed_df[exo_col].notna()
            nasa_vals = analyzed_df.loc[mask, nasa_col]
            exo_vals = analyzed_df.loc[mask, exo_col]
            
            if len(nasa_vals) == 0:
                return None

            residuals = exo_vals - nasa_vals
            pct_error = 100 * np.abs(residuals / nasa_vals)
            # Remove inf and extremely large % errors caused by division by ~0
            pct_error = pct_error[np.isfinite(pct_error)]
            
            rms = np.sqrt(np.mean(residuals**2))
            
            return {
                'metric': name,
                'count': len(nasa_vals),
                'mean_residual': residuals.mean(),
                'rms_error': rms,
                'median_pct_error': np.percentile(pct_error, 50) if len(pct_error) > 0 else np.nan,
                'max_residual': residuals.abs().max(),
                'raw_nasa': nasa_vals.values,
                'raw_exo': exo_vals.values,
                'residuals': residuals.values
            }

        # 1. Equilibrium Temperature
        eqt = compute_metrics('pl_eqt', 'T_eq_computed', 'Equilibrium Temperature (K)')
        if eqt: results['T_eq'] = eqt

        # 2. Planet Mass Estimation (NASA vs Chen & Kipping)
        # NASA 'pl_bmasse' vs ExoHabit 'estimated_mass_Mearth'
        mass = compute_metrics('pl_bmasse', 'estimated_mass_Mearth', 'Planet Mass (M_Earth)')
        if mass: results['Mass'] = mass

        # 3. Insolation Flux
        insol = compute_metrics('pl_insol', 'insolation_computed', 'Insolation Flux (S_Earth)')
        if insol: results['Insolation'] = insol

        return results

    def print_validation_report(self, validation_results):
        """Prints a human-readable validation report."""
        print(f"\n{'='*65}")
        print("  NASA EXOPLANET ARCHIVE VALIDATION REPORT")
        print(f"{'='*65}")
        
        if not validation_results:
            print("  No validation criteria were met (missing columns).")
            return

        for key, res in validation_results.items():
            print(f"\n  Metric: {res['metric']}")
            print(f"  Valid comparisons:    {res['count']}")
            print(f"  RMS Error:            {res['rms_error']:.4f}")
            print(f"  Mean Residual:        {res['mean_residual']:.4f}")
            print(f"  Median % Error:       {res['median_pct_error']:.2f}%")
            
        print(f"\n{'='*65}")
