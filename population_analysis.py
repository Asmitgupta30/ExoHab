"""
Population Analysis Pipeline
==============================
Batch processing framework for analyzing entire exoplanet catalogs.

Supports:
  - NASA Exoplanet Archive data (download or local CSV)
  - Custom CSV with flexible column mapping
  - Full pipeline: HZ + Planet Type + Stellar Class + Tidal Locking + HITE
  - XUV flux estimation
  - Mors integration (optional)
  - Population statistics and diversity reports
"""

import numpy as np
import warnings

from .habitable_zone import HabitableZoneCalculator
from .planet_classifier import PlanetClassifier
from .stellar_classifier import StellarClassifier
from .transit_utils import TransitAnalyzer
from .tidal_locking import TidalLockingEstimator
from .constants import T_EFF_SUN


class PopulationAnalyzer:
    """
    Batch analysis pipeline for exoplanet populations.

    Enriches a catalog DataFrame with:
    - HZ boundaries + planet zone placement
    - Planet type classification + HITE index
    - Stellar classification (spectral type, solar comparison)
    - Tidal locking estimates
    - XUV flux at planet (if age available)
    - Derived parameters (fills NaN where possible)
    """

    NASA_COLUMNS = {
        'pl_name':     'Planet Name',
        'hostname':    'Host Star',
        'pl_orbper':   'Orbital Period (days)',
        'pl_orbsmax':  'Semi-Major Axis (AU)',
        'pl_rade':     'Planet Radius (R_Earth)',
        'pl_radj':     'Planet Radius (R_Jupiter)',
        'pl_bmasse':   'Planet Mass (M_Earth)',
        'pl_bmassj':   'Planet Mass (M_Jupiter)',
        'pl_orbeccen': 'Eccentricity',
        'pl_insol':    'Insolation Flux (S_Earth)',
        'pl_eqt':      'Equilibrium Temp (K)',
        'pl_trandep':  'Transit Depth (fraction)',
        'st_teff':     'Stellar T_eff (K)',
        'st_rad':      'Stellar Radius (R_Sun)',
        'st_mass':     'Stellar Mass (M_Sun)',
        'st_lum':      'Stellar Luminosity (log L_Sun)',
        'st_logg':     'Stellar log(g)',
        'st_met':      'Stellar Metallicity [Fe/H]',
        'st_age':      'Stellar Age (Gyr)',
        'disc_year':   'Discovery Year',
        'discoverymethod': 'Discovery Method',
    }

    def __init__(self, use_mors=False, mors_star_evo_dir=None):
        """
        Parameters
        ----------
        use_mors : bool         Attempt to load Mors stellar evolution package.
        mors_star_evo_dir : str Path to Spada et al. models (for Mors).
        """
        self.hz  = HabitableZoneCalculator()
        self.pc  = PlanetClassifier(hz_calculator=self.hz)
        self.sc  = StellarClassifier()
        self.ta  = TransitAnalyzer()
        self.tl  = TidalLockingEstimator()
        self.use_mors = use_mors
        self.mors = None
        if use_mors:
            self._init_mors(mors_star_evo_dir)

    # ------------------------------------------------------------------
    def _init_mors(self, star_evo_dir=None):
        """Initialize Mors stellar evolution package."""
        import sys, os
        for attempt in ['Mors', None]:
            try:
                if attempt == 'Mors':
                    import Mors as mors
                else:
                    mors_path = os.path.join(
                        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        'Mors_draft-master', 'src'
                    )
                    if not os.path.exists(mors_path):
                        break
                    sys.path.insert(0, mors_path)
                    import Mors as mors
                self.mors = mors
                print("✓ Mors loaded")
                return
            except Exception:
                pass
        print("⚠ Mors unavailable — using built-in XUV estimates.")
        self.use_mors = False

    # ------------------------------------------------------------------
    def load_data(self, filepath=None, download=False, column_mapping=None):
        """Load exoplanet catalog from file or NASA Archive."""
        if filepath is not None:
            return self.ta.load_csv(filepath, column_mapping)
        elif download:
            return self.ta.load_nasa_archive(download=True)
        else:
            raise ValueError("Provide filepath or set download=True")

    # ------------------------------------------------------------------
    def analyze_population(self, df, progress=True):
        """
        Run full analysis pipeline on an exoplanet catalog DataFrame.

        Expected column names follow the NASA Exoplanet Archive convention
        (see NASA_COLUMNS).

        Parameters
        ----------
        df : pandas.DataFrame
        progress : bool  Print progress every 500 rows.

        Returns
        -------
        pandas.DataFrame  — input DataFrame with analysis columns appended.
        """
        import pandas as pd
        n = len(df)
        if progress:
            print(f"Analyzing {n} exoplanets...")

        records = []
        for i in range(n):
            row = df.iloc[i]
            try:
                records.append(self._analyze_single_row(row))
            except Exception:
                records.append({})
            if progress and (i + 1) % 500 == 0:
                print(f"  {i+1}/{n} ({100*(i+1)/n:.0f}%)")

        result_df = df.copy()
        # Collect all possible keys
        all_keys = set()
        for r in records:
            all_keys.update(r.keys())
        for key in all_keys:
            result_df[key] = [r.get(key, np.nan) for r in records]

        if progress:
            print(f"✓ Done. {n} planets processed.")
        return result_df

    # ------------------------------------------------------------------
    def _analyze_single_row(self, row):
        """Analyze a single catalog row. Returns a flat dict of new columns."""
        out = {}

        def _f(col):
            try:
                v = row[col]
                if v is None:
                    return None
                f = float(v)
                return None if np.isnan(f) else f
            except Exception:
                return None

        T_eff   = _f('st_teff')
        R_star  = _f('st_rad')
        M_star  = _f('st_mass')
        log_L   = _f('st_lum')
        Fe_H    = _f('st_met')
        st_age  = _f('st_age')
        R_pl    = _f('pl_rade')
        P_orb   = _f('pl_orbper')
        a_AU    = _f('pl_orbsmax')
        ecc     = _f('pl_orbeccen') or 0.0

        # Linear luminosity
        L_star = 10**log_L if log_L is not None else None

        # Estimate missing stellar params
        if T_eff is not None:
            if L_star is None:
                L_star = self.sc.estimate_luminosity(T_eff, R_star)
            if M_star is None:
                M_star = self.sc.estimate_mass_from_teff(T_eff)
            if R_star is None:
                R_star = self.sc.estimate_radius(T_eff=T_eff)

        out['L_star_linear'] = L_star

        # Derive semi-major axis if missing
        if a_AU is None and P_orb is not None and M_star is not None:
            a_AU = self.ta.semi_major_axis(P_orb, M_star)

        # --- Stellar classification ---
        if T_eff is not None:
            sp = self.sc.get_spectral_type(T_eff)
            out['spectral_type']    = sp['full_designation']
            out['spectral_class']   = sp['spectral_class']
            sc_ = self.sc.classify_solar(T_eff, L_star, R_star, M_star, Fe_H)
            out['solar_class']  = sc_['classification']
            out['solar_score']  = sc_['score']
            out['habitability_star_score'] = sp['habitability_score']

        # --- HZ boundaries ---
        if T_eff is not None and L_star is not None:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                hz = self.hz.compute_boundaries(T_eff, L_star)
            out['hz_inner_conservative_AU'] = hz['conservative_hz'][0]
            out['hz_outer_conservative_AU'] = hz['conservative_hz'][1]
            out['hz_inner_optimistic_AU']   = hz['optimistic_hz'][0]
            out['hz_outer_optimistic_AU']   = hz['optimistic_hz'][1]

            if a_AU is not None:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    orb = self.hz.classify_orbit(T_eff, L_star, a_AU)
                out['hz_zone']           = orb['zone']
                out['in_conservative_hz'] = bool(orb['in_conservative_hz'])
                out['in_optimistic_hz']   = bool(orb['in_optimistic_hz'])
                out['insolation_computed'] = orb['insolation_S_earth']

        # --- Planet classification ---
        if R_pl is not None:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                pc_ = self.pc.classify(
                    R_pl, P_orb, T_eff, L_star, a_AU,
                    eccentricity=ecc
                )
            out['planet_size_class'] = pc_['size_class']
            out['planet_type']       = pc_.get('type', pc_['size_class'])
            out['planet_hz_zone']    = pc_.get('hz_zone', '')
            em = pc_.get('estimated_mass', {})
            out['estimated_mass_Mearth'] = em.get('mass_M_earth', np.nan)
            if 'hite_index' in pc_:
                out['hite_score']        = pc_['hite_index']['hite_score']
                out['hite_interpretation'] = pc_['hite_index']['interpretation']

        # --- Equilibrium temperature ---
        if T_eff is not None and R_star is not None and a_AU is not None:
            out['T_eq_computed'] = self.ta.equilibrium_temperature(T_eff, R_star, a_AU)

        # --- XUV flux ---
        if T_eff is not None and L_star is not None and st_age is not None and a_AU is not None:
            try:
                if self.use_mors and self.mors is not None:
                    # Use Mors if available
                    xuv = self._mors_xuv(T_eff, L_star, M_star, st_age, a_AU)
                else:
                    xuv = self.sc.estimate_xuv_flux(T_eff, L_star, st_age, a_AU)
                out['flux_XUV_earth_units'] = xuv.get('flux_XUV_earth_units', np.nan)
                out['xuv_regime']           = xuv.get('regime', '')
            except Exception:
                pass

        # --- Tidal locking ---
        if a_AU is not None and M_star is not None and R_pl is not None:
            tl_ = self.tl.estimate(a_AU, M_star, R_pl, system_age_gyr=st_age)
            out['tau_sync_Gyr']    = tl_['tau_sync_Gyr']
            out['tidally_locked']  = bool(tl_['is_tidally_locked'])
            out['tidal_confidence'] = tl_['confidence']

        return out

    # ------------------------------------------------------------------
    def _mors_xuv(self, T_eff, L_star, M_star, age_Gyr, a_AU):
        """Attempt Mors XUV computation; fall back to built-in."""
        try:
            age_Myr = age_Gyr * 1000
            # Mors.aOrbHZ-style interface; actual API varies by version
            L_xuv_ratio = self.mors.Lxuv(Mstar=M_star, Age=age_Myr) / (L_star * 3.828e33)
            from .constants import L_SUN_SI, AU_M
            import math
            L_xuv_W = L_xuv_ratio * L_star * L_SUN_SI
            area    = 4 * math.pi * (a_AU * AU_M)**2
            flux    = L_xuv_W / area
            return {'flux_XUV_earth_units': flux / 4.64e-3,
                    'L_XUV_to_Lbol': L_xuv_ratio, 'regime': 'mors'}
        except Exception:
            return self.sc.estimate_xuv_flux(T_eff, L_star, age_Gyr, a_AU)

    # ------------------------------------------------------------------
    def population_statistics(self, df):
        """Compute summary statistics for an analyzed population."""
        stats = {'total_planets': len(df)}

        for col, key in [('planet_type', 'planet_type_distribution'),
                         ('planet_size_class', 'size_class_distribution'),
                         ('solar_class', 'stellar_classification'),
                         ('spectral_class', 'spectral_class_distribution')]:
            if col in df.columns:
                stats[key] = df[col].value_counts().to_dict()

        if 'in_conservative_hz' in df.columns:
            n_con = int(df['in_conservative_hz'].sum())
            n_opt = int(df['in_optimistic_hz'].sum()) if 'in_optimistic_hz' in df.columns else 0
            stats['hz_statistics'] = {
                'n_conservative_hz': n_con,
                'n_optimistic_hz':   n_opt,
                'fraction_conservative_hz': n_con / len(df) if len(df) > 0 else 0,
                'fraction_optimistic_hz':   n_opt / len(df) if len(df) > 0 else 0,
            }

        if 'tidally_locked' in df.columns:
            locked = df['tidally_locked'].dropna()
            if len(locked) > 0:
                n_l = int(locked.sum())
                stats['tidal_locking'] = {
                    'n_locked':        n_l,
                    'n_not_locked':    len(locked) - n_l,
                    'fraction_locked': n_l / len(locked),
                }

        if 'hite_score' in df.columns:
            hs = df['hite_score'].dropna()
            stats['hite_statistics'] = {
                'mean': float(hs.mean()),
                'median': float(hs.median()),
                'max': float(hs.max()),
                'n_high_hite': int((hs > 0.5).sum()),
                'n_moderate_hite': int(((hs > 0.3) & (hs <= 0.5)).sum()),
            }

        if 'planet_type' in df.columns and 'solar_class' in df.columns:
            cross = {}
            for sc_v in df['solar_class'].dropna().unique():
                sub = df[df['solar_class'] == sc_v]
                cross[sc_v] = sub['planet_type'].value_counts().to_dict()
            stats['planet_type_by_stellar_class'] = cross

        return stats

    # ------------------------------------------------------------------
    def diversity_report(self, df):
        """Generate and print a population diversity report."""
        stats  = self.population_statistics(df)
        lines  = []
        _hr    = lambda: lines.append(f"  {'─'*54}")
        _sep   = lambda: lines.append('=' * 65)

        _sep()
        lines.append('  EXOPLANET POPULATION DIVERSITY REPORT — ExoHabit')
        _sep()
        lines.append(f"\n  Total planets analyzed: {stats['total_planets']}")

        if 'planet_type_distribution' in stats:
            lines.append('\n  Planet Type Distribution:')
            _hr()
            for ptype, cnt in sorted(stats['planet_type_distribution'].items(),
                                     key=lambda x: -x[1]):
                pct = 100 * cnt / stats['total_planets']
                bar = '█' * int(pct / 2)
                lines.append(f"  {ptype:<32} {cnt:>5} ({pct:5.1f}%) {bar}")

        if 'stellar_classification' in stats:
            lines.append('\n  Stellar Classification (Solar):')
            _hr()
            for sc_v, cnt in stats['stellar_classification'].items():
                lines.append(f"  {sc_v:<22} {cnt:>5} ({100*cnt/stats['total_planets']:5.1f}%)")

        if 'spectral_class_distribution' in stats:
            lines.append('\n  Spectral Classes:')
            _hr()
            for sc_v, cnt in sorted(stats['spectral_class_distribution'].items()):
                lines.append(f"  {sc_v:<10} {cnt:>5} ({100*cnt/stats['total_planets']:5.1f}%)")

        if 'hz_statistics' in stats:
            hz = stats['hz_statistics']
            lines.append('\n  Habitable Zone:')
            _hr()
            lines.append(f"  Conservative HZ: {hz['n_conservative_hz']:>5} "
                         f"({100*hz['fraction_conservative_hz']:.2f}%)")
            lines.append(f"  Optimistic HZ:   {hz['n_optimistic_hz']:>5} "
                         f"({100*hz['fraction_optimistic_hz']:.2f}%)")

        if 'tidal_locking' in stats:
            tl = stats['tidal_locking']
            lines.append('\n  Tidal Locking:')
            _hr()
            lines.append(f"  Locked:     {tl['n_locked']:>5} ({100*tl['fraction_locked']:.1f}%)")
            lines.append(f"  Not locked: {tl['n_not_locked']:>5}")

        if 'hite_statistics' in stats:
            hs = stats['hite_statistics']
            lines.append('\n  HITE Index Summary:')
            _hr()
            lines.append(f"  Mean HITE: {hs['mean']:.3f}  |  Max: {hs['max']:.3f}")
            lines.append(f"  High HITE (>0.5):     {hs['n_high_hite']}")
            lines.append(f"  Moderate HITE (>0.3): {hs['n_moderate_hite']}")

        if 'planet_type_by_stellar_class' in stats:
            lines.append('\n  Planet Types by Stellar Class:')
            _hr()
            for sc_v, ptypes in stats['planet_type_by_stellar_class'].items():
                lines.append(f"\n  {sc_v.upper()}:")
                for pt, cnt in sorted(ptypes.items(), key=lambda x: -x[1])[:5]:
                    lines.append(f"    {pt:<30} {cnt:>4}")

        _sep()
        report_str = '\n'.join(lines)
        print(report_str)
        return report_str

    # ------------------------------------------------------------------
    def mors_hz_boundaries(self, M_star_Msun, age_Myr=5000):
        """HZ boundaries via Mors (if available)."""
        if not self.use_mors or self.mors is None:
            return None
        try:
            hz_m = self.mors.aOrbHZ(Mstar=M_star_Msun, Age=age_Myr)
            return {
                'recent_venus_AU':          hz_m.get('RecentVenus'),
                'runaway_greenhouse_AU':    hz_m.get('RunawayGreenhouse'),
                'moist_greenhouse_AU':      hz_m.get('MoistGreenhouse'),
                'maximum_greenhouse_AU':    hz_m.get('MaximumGreenhouse'),
                'early_mars_AU':            hz_m.get('EarlyMars'),
                'hz_midpoint_AU':           hz_m.get('HZ'),
                'source': 'Mors (Johnstone et al. 2021 + Kopparapu et al. 2013)',
            }
        except Exception as e:
            print(f"Mors HZ failed: {e}")
            return None

    def compare_kopparapu_vs_mors(self, T_eff, L_star, M_star=None, age_Myr=5000):
        """Side-by-side comparison of Kopparapu vs Mors HZ boundaries."""
        kop = self.hz.compute_boundaries(T_eff, L_star)
        result = {
            'kopparapu': {
                'recent_venus_AU':       kop['recent_venus']['distance_AU'],
                'runaway_greenhouse_AU': kop['runaway_greenhouse']['distance_AU'],
                'moist_greenhouse_AU':   kop['moist_greenhouse']['distance_AU'],
                'maximum_greenhouse_AU': kop['maximum_greenhouse']['distance_AU'],
                'early_mars_AU':         kop['early_mars']['distance_AU'],
            },
            'mors': None,
            'differences': None,
        }
        if M_star is not None:
            mors_r = self.mors_hz_boundaries(M_star, age_Myr)
            if mors_r:
                result['mors'] = mors_r
                diffs = {}
                for k in ['recent_venus_AU', 'runaway_greenhouse_AU',
                           'maximum_greenhouse_AU', 'early_mars_AU']:
                    kv = result['kopparapu'][k]
                    mv = mors_r.get(k)
                    if mv is not None:
                        diffs[k] = {
                            'kopparapu': kv, 'mors': mv,
                            'difference_AU': abs(kv - mv),
                            'difference_pct': 100 * abs(kv - mv) / kv if kv else 0,
                        }
                result['differences'] = diffs
        return result

    # ------------------------------------------------------------------
    def save_results(self, df, filepath):
        """Save analyzed DataFrame to CSV."""
        df.to_csv(filepath, index=False)
        print(f"✓ Results saved to {filepath}")
