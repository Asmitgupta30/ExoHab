"""
ExoHabit Framework v2.0 - Complete Wrapper
=============================================
This script provides a complete wrapper to easily interact with the Exoplanet
Framework. It demonstrates:
 1. Automatic data download from the NASA Exoplanet Archive API
 2. Batch processing of an entire planetary population
 3. Statistical diversity reports
 4. Direct Lightcurve Analysis (FITS/CSV ingestion)
 5. NASA Data Validation (Residual computation)
 6. Generation of comprehensive demographics dashboards

Usage:
    python wrapper.py [OPTIONS]
"""

import sys
import os
import argparse
import matplotlib.pyplot as plt
import numpy as np

# Ensure local framework can be imported as a package
try:
    _base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
except NameError:
    # If running in a Jupyter Notebook or interactive console, __file__ is not defined
    _base_dir = os.path.dirname(os.path.abspath(''))
sys.path.insert(0, _base_dir)

from term_project1 import (
    PopulationAnalyzer,
    analyze_system,
    plotting
)
from term_project1.lightcurve_analysis import LightCurveAnalyzer
from term_project1.nasa_validator import NASAValidator

# Force reload for Jupyter Notebook environments so newly written functions appear
import importlib
try:
    importlib.reload(plotting)
    importlib.reload(sys.modules['term_project1.nasa_validator'])
    importlib.reload(sys.modules['term_project1.lightcurve_analysis'])
    importlib.reload(sys.modules['term_project1.mcmc_fitter'])
    importlib.reload(sys.modules['term_project1.rm_solver'])
except KeyError:
    pass

def section(title):
    print(f"\n{'='*75}")
    print(f" {title}")
    print(f"{'='*75}\n")


def run_nasa_archive_pipeline():
    """Download data from NASA Archive, analyze it, and save the results."""
    section("1. NASA EXOPLANET ARCHIVE POPULATION PIPELINE")
    
    analyzer = PopulationAnalyzer(use_mors=False)
    
    print("Connecting to NASA Exoplanet Archive (TAP Service)...")
    df = analyzer.load_data(download=True)
    
    if df.empty:
        print("Failed to download data. Please check your internet connection.")
        return None
        
    print("\nRunning the full ExoHabit Analysis Pipeline...")
    analyzed_df = analyzer.analyze_population(df, progress=True)
    
    analyzer.diversity_report(analyzed_df)
    
    out_csv = "analyzed_nasa_population.csv"
    analyzer.save_results(analyzed_df, out_csv)
    return analyzed_df


def run_validation_pipeline(analyzed_df):
    """Run empirical validation of derived parameters against NASA archive."""
    section("2. NASA DATA VALIDATION PIPELINE")
    if analyzed_df is None:
        print("No analyzed data provided. Skipping validation.")
        return None
        
    validator = NASAValidator()
    results = validator.validate_population(analyzed_df)
    validator.print_validation_report(results)
    return results


def run_demographics_plots(analyzed_df, validation_results=None):
    """Generate extensive demographic plots and validation residuals."""
    section("3. GENERATING DEMOGRAPHICS DASHBOARD")
    outdir = "output_plots"
    os.makedirs(outdir, exist_ok=True)
    
    if analyzed_df is not None:
        print("Generating Radius vs Period (Fulton Gap)...")
        plotting.plot_radius_period(analyzed_df, save_path=os.path.join(outdir, "radius_period_gap.png"))
        
        print("Generating Population Summary Dashboard...")
        plotting.plot_population_summary(analyzed_df, save_path=os.path.join(outdir, "population_dashboard.png"))
        
        print("Generating HITE Distribution...")
        plotting.plot_hite_distribution(analyzed_df, save_path=os.path.join(outdir, "hite_distribution.png"))
        
        print("Generating Tidal Locking Map...")
        plotting.plot_tidal_locking_map(analyzed_df, save_path=os.path.join(outdir, "tidal_locking_map.png"))
        
    if validation_results is not None:
        print("Generating Validation Residual Plots...")
        plotting.plot_validation_residuals(validation_results, save_path=os.path.join(outdir, "validation_residuals.png"))
        
    plt.close('all')
    print(f"All demographic plots saved to ./{outdir}/")


def run_single_system_analysis():
    """Demonstrate a deep dive into a single system with error propagation."""
    section("2. SINGLE-SYSTEM DEEP DIVE (TRAPPIST-1 e)")
    
    print("Running comprehensive analysis on TRAPPIST-1 e...")
    print("Including Monte Carlo uncertainty propagation.\n")
    
    # analyze_system in v1.1.0 supports uncertainty propagation if errors are given
    results = analyze_system(
        T_eff=2566,         T_eff_err=26,
        L_star=0.000553,    
        M_star=0.0898,      M_star_err=0.0023,
        R_star=0.1192,      R_star_err=0.0013,
        orbital_period=6.101, P_err=0.00003,
        transit_depth=0.005,  transit_depth_err=0.0002, 
        system_age=7.6,
        eccentricity=0.005
    )
    
    # Display basic classification
    p_class = results['planet']['type']
    s_class = results['stellar']['spectral_type']['full_designation']
    hz_zone = results['planet']['hz_zone']
    hite = results['planet']['hite_index']
    tl = results['tidal_locking']
    
    print(f"  Star Class:       {s_class}")
    print(f"  Planet Class:     {p_class}")
    print(f"  Habitable Zone:   {hz_zone}")
    print(f"  Tidally Locked:   {'Yes' if tl['is_tidally_locked'] else 'No'} (tau_sync = {tl['tau_sync_Gyr']:.2e} Gyr)")
    print(f"  HITE Index:       {hite['hite_score']:.3f} -> {hite['interpretation']}")
    
    # Display derived parameters with uncertainties
    if 'uncertainties' in results:
        print("\n  Propagated Uncertainties (Derived from Transit):")
        unc = results['uncertainties']
        R_p = unc['planet_radius_Rearth']
        a_AU = unc['semi_major_axis_AU']
        T_eq = unc['equilibrium_temp_K']
        
        print(f"    Radius (R_Earth): {R_p['median']:.3f} (+{R_p['upper_1sigma']:.3f} / -{R_p['lower_1sigma']:.3f})")
        print(f"    Semi-Major (AU):  {a_AU['median']:.4f} (+{a_AU['upper_1sigma']:.4f} / -{a_AU['lower_1sigma']:.4f})")
        print(f"    Temp (K) albedo=0.3: {T_eq['median']:.1f} (+{T_eq['upper_1sigma']:.1f} / -{T_eq['lower_1sigma']:.1f})")

        print("\n  Generating Corner Plot for Posteriors...")
        outdir = "output_plots"
        os.makedirs(outdir, exist_ok=True)
        plotting.plot_corner_uncertainties(unc, save_path=os.path.join(outdir, "corner_posteriors.png"))
        print(f"  Saved to ./{outdir}/corner_posteriors.png")


def run_lightcurve_analysis(target):
    """Run direct transit fitting on a given target or file."""
    section("4. RAW LIGHTCURVE ANALYSIS")
    analyzer = LightCurveAnalyzer()
    
    try:
        if target.endswith('.fits') or target.endswith('.csv'):
            print(f"Loading local file: {target}")
            lc = analyzer.load_data(target)
            time = lc.time.value if hasattr(lc, 'time') else lc['time']
            flux = lc.flux.value if hasattr(lc, 'flux') else lc['flux']
        else:
            print(f"Querying TESS pipeline for {target}...")
            lc = analyzer.download_tess_data(target)
            time = lc.time.value
            flux = lc.flux.value
            
        print("Extracting empirical transit bounds (Depth, Duration, Period)...")
        params = analyzer.empirical_transit_parameters(time, flux)
        
        print("\nDerived Lightcurve Parameters:")
        print(f"  Period:       {params['derived_period_days']:.4f} days")
        print(f"  Transit Depth:{params['transit_depth']:.5f} ({params['transit_depth']*100:.2f}%)")
        print(f"  Duration:     {params['transit_duration_hours']:.2f} hours")
        print(f"  Reference T0: {params['t0_reference']:.2f}")
        
    except Exception as e:
        print(f"Failed to process lightcurve for {target}: {e}")

def run_mcmc_analysis(target):
    """Executes the full emcee MCMC transit solver and RM effect bounder."""
    section(f"5. MCMC TRANSIT SOLVER ({target})")
    analyzer = LightCurveAnalyzer()
    from term_project1.mcmc_fitter import MCMCFitter
    from term_project1.rm_solver import RMSolver
    
    try:
        # Load Data
        if target.endswith('.fits') or target.endswith('.csv'):
            print(f"Loading local file: {target}")
            lc = analyzer.load_data(target)
            time, flux = (lc.time.value, lc.flux.value) if hasattr(lc, 'time') else (lc['time'], lc['flux'])
        else:
            print(f"Querying TESS pipeline for {target}...")
            lc = analyzer.download_tess_data(target)
            time, flux = lc.time.value, lc.flux.value
            
        flux_err = np.full_like(flux, 0.001)  # Synthetic error if missing
        if hasattr(lc, 'flux_err'):
            flux_err = lc.flux_err.value
            
        # Get Empirical Priors
        print("\nGetting empirical priors to seed the MCMC Walkers...")
        priors = analyzer.empirical_transit_parameters(time, flux)
        
        # MCMC Setup
        fitter = MCMCFitter()
        guess_p = np.sqrt(priors['transit_depth'])
        guess_a = 15.0 # Rough starting guess for scaled distance
        guess_b = 0.5  # Mid-transit impact guess
        
        results, samples = fitter.run_mcmc(
            time, flux, flux_err,
            guess_p, guess_a, guess_b,
            t0=priors['t0_reference'], period=priors['derived_period_days']
        )
        
        print("\n=== MCMC POSTERIORS ===")
        print(f"  Planet Radius Ratio (Rp/R*): {results['p_ratio']['median']:.4f} "
              f"(+{results['p_ratio']['upper_err']:.4f} / -{results['p_ratio']['lower_err']:.4f})")
        print(f"  Orbital Distance (a/R*):     {results['a_ratio']['median']:.2f} "
              f"(+{results['a_ratio']['upper_err']:.2f} / -{results['a_ratio']['lower_err']:.2f})")
        print(f"  Impact Parameter (b):        {results['b']['median']:.3f} "
              f"(+{results['b']['upper_err']:.3f} / -{results['b']['lower_err']:.3f})")
        
        # RM Solver execution (Using simulated RV data for demonstration)
        print("\n=== ROSSITER-MCLAUGHLIN EFFECT (TIDAL SOLVER) ===")
        print("Simulating archival HARPS Radial Velocity data during transit bounds...")
        rm = RMSolver()
        v_sin_i = 3.5  # true synthetic velocity 3.5 km/s
        lam = np.radians(8.0) # true synthetic lam 8 degrees
        
        # Dynamically calculate exact duration bounds to prevent missing fast transits
        b_safe = min(np.abs(results['b']['median']), 0.999) 
        p_safe = max(results['p_ratio']['median'], 0.001)
        a_safe = results['a_ratio']['median']
        
        # Geometrical ingress/egress physical limits
        x_c_max = np.sqrt((1.0 + p_safe)**2 - b_safe**2)
        if a_safe <= x_c_max:
            a_safe = x_c_max * 1.5 # fallback guard
            
        phase_lim = np.arcsin(x_c_max / a_safe) / (2.0 * np.pi)
        t_limit = phase_lim * priors['derived_period_days']
        
        # Cast 100 high-res points tightly around the transit window (+20% padding)
        t_rv = np.linspace(priors['t0_reference'] - (t_limit * 1.2), priors['t0_reference'] + (t_limit * 1.2), 100)
        
        # Generate the signal using the exact MCMC bounds
        rv_sim = rm.ohta_rm_profile(t_rv, priors['t0_reference'], priors['derived_period_days'], 
                                    v_sin_i, lam, p_safe, a_safe, b_safe)
                                    
        # Scale spectroscopic noise dynamically so the signal isn't completely drowned out
        signal_amp = np.max(np.abs(rv_sim)) if np.max(np.abs(rv_sim)) > 0 else 0.005
        noise_level = signal_amp * 0.15  # 15% noise to force the visual
        
        rv_sim += np.random.normal(0, noise_level, len(t_rv)) # inject statistical noise
        rv_err = np.full_like(t_rv, noise_level)
        
        rm_fit = rm.fit_rm_effect(t_rv, rv_sim, rv_err, results, priors['t0_reference'], priors['derived_period_days'])
        
        if rm_fit:
            print(f"  Derived Stellar Rotation (v sin i): {rm_fit['v_sin_i_km_s']:.2f} ± {rm_fit['v_sin_i_err']:.2f} km/s")
            print(f"  Derived Spin-Orbit (lambda):        {rm_fit['lambda_deg']:.1f}° ± {rm_fit['lambda_err_deg']:.1f}°")
            print(f"  Theoretical Max RM Anomaly:         {rm_fit['theoretical_max_amplitude']:.3f} km/s")
            
            if rm_fit['lambda_deg'] > 20: 
                print("  [ALERT] High Misalignment Detected! Possible Super-Rotation Drag / Non-synchronized state.")
            else:
                print("  [OK] Aligned orbit. RM Profile confirms symmetric Tidal Synchronicity.")
                
            print("\n  Generating ROSSITER-MCLAUGHLIN Plot...")
            rv_fit_model = rm.ohta_rm_profile(
                t_rv, priors['t0_reference'], priors['derived_period_days'],
                rm_fit['v_sin_i_km_s'], rm_fit['lambda_rad'],
                results['p_ratio']['median'], results['a_ratio']['median'], results['b']['median']
            )
            outdir = "output_plots"
            os.makedirs(outdir, exist_ok=True)
            plotting.plot_rm_anomaly(
                t_rv, rv_sim, rv_err, rv_fit_model, rm_fit, 
                priors['t0_reference'], priors['derived_period_days'], 
                target, save_path=os.path.join(outdir, "tidal_locking_rm_plot.png")
            )
            print(f"  Saved to ./{outdir}/tidal_locking_rm_plot.png")
            
    except Exception as e:
        print(f"Failed to process MCMC for {target}: {e}")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ExoHabit Command Wrapper")
    parser.add_argument("--skip-nasa", action="store_true", help="Skip NASA API download")
    parser.add_argument("--run-validation", action="store_true", help="Run the NASA derivation validation module")
    parser.add_argument("--plot-demographics", action="store_true", help="Generate publication demographics dashboard")
    parser.add_argument("--analyse-lightcurve", type=str, metavar="TARGET", 
                        help="Analyze a specific FITS/CSV file or download TESS data (e.g. 'Kepler-186')")
    parser.add_argument("--run-single-system", action="store_true", help="Run deep dive uncertainty analysis on TRAPPIST-1e (generates Corner Plots)")
    parser.add_argument("--run-mcmc", type=str, metavar="TARGET", help="Run full MCMC parameter walk and RM Tidal extraction on target")
    
    args, unknown = parser.parse_known_args()
    
    # =========================================================================
    # JUPYTER NOTEBOOK CONFIGURATION OVERRIDES
    # =========================================================================
    # If you are running this in a Jupyter cell, you cannot pass CLI arguments.
    # Change these variables to True to manually trigger pipelines!
    JUPYTER_OVERRIDE_SKIP_NASA = True
    JUPYTER_OVERRIDE_RUN_VALIDATION = False
    JUPYTER_OVERRIDE_PLOT_DEMOGRAPHICS = False
    JUPYTER_OVERRIDE_RUN_SINGLE_SYSTEM = False
    JUPYTER_OVERRIDE_RUN_MCMC = "Kepler-186" # Set to None to skip, or string e.g. "Kepler-186"
    
    # Apply Overrides
    if JUPYTER_OVERRIDE_SKIP_NASA: args.skip_nasa = True
    if JUPYTER_OVERRIDE_RUN_VALIDATION: args.run_validation = True
    if JUPYTER_OVERRIDE_PLOT_DEMOGRAPHICS: args.plot_demographics = True
    if JUPYTER_OVERRIDE_RUN_SINGLE_SYSTEM: args.run_single_system = True
    if bool(JUPYTER_OVERRIDE_RUN_MCMC): args.run_mcmc = JUPYTER_OVERRIDE_RUN_MCMC
    # =========================================================================
    
    print("Starting ExoHabit Framework V2.0 Wrapper...")
    
    # If the user only specified --skip-nasa or nothing at all, we run the default "all" pipeline
    run_all = not any([args.run_validation, args.plot_demographics, args.analyse_lightcurve, args.run_single_system])
    
    analyzed_df = None
    if not args.skip_nasa:
        analyzed_df = run_nasa_archive_pipeline()
    else:
        print("\n[Skipping NASA Archive API download]\n")
        # Attempt to load local if exists so validation/plotting can still work
        csv_path = "analyzed_nasa_population.csv"
        if os.path.exists(csv_path):
            import pandas as pd
            raw_df = pd.read_csv(csv_path)
            print(f"Loaded existing dataset from {csv_path} for downstream tasks.")
            
            # If running all, process the local dataset to generate full reports
            if run_all:
                print("Running full batch Population Analysis on local dataset...")
                from term_project1 import PopulationAnalyzer
                analyzer = PopulationAnalyzer(use_mors=False)
                analyzed_df = analyzer.analyze_population(raw_df, progress=True)
                analyzer.diversity_report(analyzed_df)
            else:
                analyzed_df = raw_df
            
    val_results = None
    if args.run_validation or (run_all and analyzed_df is not None):
        val_results = run_validation_pipeline(analyzed_df)
        
    if args.plot_demographics or (run_all and analyzed_df is not None):
        run_demographics_plots(analyzed_df, val_results)
        
    if args.run_single_system or run_all:
        run_single_system_analysis()
        
    if args.analyse_lightcurve:
        run_lightcurve_analysis(args.analyse_lightcurve)
        
    if args.run_mcmc:
        run_mcmc_analysis(args.run_mcmc)
        
    section("WRAPPER COMPLETE")
