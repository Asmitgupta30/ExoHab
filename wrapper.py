"""
ExoHabit Framework v1.1.0 - Complete Wrapper
=============================================
This script provides a complete wrapper to easily interact with the Exoplanet
Framework. It demonstrates:
 1. Automatic data download from the NASA Exoplanet Archive API
 2. Batch processing of an entire planetary population
 3. Statistical diversity reports
 4. Single-system deep analysis (with Uncertanity Propagation)
 5. Automatic generation of Habitable Zone plots

Usage:
    python wrapper.py
"""

import sys
import os
import argparse
import matplotlib.pyplot as plt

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

def section(title):
    print(f"\n{'='*75}")
    print(f" {title}")
    print(f"{'='*75}\n")


def run_nasa_archive_pipeline():
    """Download data from NASA Archive, analyze it, and save the results."""
    section("1. NASA EXOPLANET ARCHIVE POPULATION PIPELINE")
    
    analyzer = PopulationAnalyzer(use_mors=True)
    
    print("Connecting to NASA Exoplanet Archive (TAP Service)...")
    print("Downloading the 'pscomppars' composite parameter table. This may take a minute...\n")
    
    # 1. Download data via API
    # Taking a smaller subset for demonstration speed. 
    # To run on the full 5000+ planets, just use download=True directly.
    df = analyzer.load_data(download=True)
    
    if df.empty:
        print("Failed to download data. Please check your internet connection.")
        return None
    
    # Optional: For a quick test, we can limit to 200 random planets
    # df = df.sample(200, random_state=42)
    # print(f"\nTaking a random sample of {len(df)} planets for this demonstration...")

    print("\nRunning the full ExoHabit Analysis Pipeline...")
    print("This computes HITE Index, Tidal Locking, HZ limits, and Stellar classifications.")
    
    # 2. Analyze the population
    analyzed_df = analyzer.analyze_population(df, progress=True)
    
    # 3. Print Diversity Report
    analyzer.diversity_report(analyzed_df)
    
    # 4. Save results to CSV so you can load them later without re-processing
    out_csv = "analyzed_nasa_population.csv"
    analyzer.save_results(analyzed_df, out_csv)
    
    return analyzed_df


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


def run_plot_generation():
    """Generates standard plots using the built-in plotting module."""
    section("3. GENERATING MASTER PLOTS")
    
    outdir = "output_plots"
    os.makedirs(outdir, exist_ok=True)
    
    print("Generating Habitable Zone vs T_eff overview plot...")
    plotting.plot_hz_vs_teff(save_path=os.path.join(outdir, "master_hz_plot.png"))
    
    print("Generating Solar System vs TRAPPIST-1 HZ comparison plot...")
    # Plot Solar System HZ
    plotting.plot_hz_diagram(
        T_eff=5780, L_star=1.0,
        planets=[
            {'name': 'Venus', 'a_AU': 0.723, 'R_earth': 0.95},
            {'name': 'Earth', 'a_AU': 1.0, 'R_earth': 1.0},
            {'name': 'Mars', 'a_AU': 1.524, 'R_earth': 0.53},
        ],
        title='Solar System HZ',
        save_path=os.path.join(outdir, "solar_system_hz.png")
    )
    plt.close('all')
    print(f"Plots successfully generated and saved to ./{outdir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ExoHabit Command Wrapper")
    parser.add_argument("--skip-nasa", action="store_true", help="Skip the lengthy NASA API download and population analysis")
    # Use parse_known_args() to prevent crashing in Jupyter Notebooks
    # (Jupyter passes a background `-f` argument to the script)
    args, unknown = parser.parse_known_args()
    
    print("Starting ExoHabit Framework Wrapper...")
    
    if not args.skip_nasa:
        run_nasa_archive_pipeline()
    else:
        print("\n[Skipping NASA Archive API download as requested]\n")
        
    run_single_system_analysis()
    run_plot_generation()
    
    section("WRAPPER COMPLETE")
    print("You can run this script directly to process everything at once.")
    print("Try running: python wrapper.py")
    print("To skip the long NASA download, run: python wrapper.py --skip-nasa")
