"""
Benchmark & Validation
=======================
Validates ExoHabit against known systems:
  1. Sun–Earth system (primary)
  2. Known exoplanet systems (HD 209458b, TRAPPIST-1e, Proxima Cen b, etc.)
  3. Transit parameter derivation pipeline
  4. Tidal locking sensitivity
  5. HITE index sanity checks
  6. Uncertainty propagation sanity
  7. Atmospheric wind signature detection

Run:
    python -m exohabit.benchmark
"""

import numpy as np
from .habitable_zone     import HabitableZoneCalculator
from .stellar_classifier  import StellarClassifier
from .planet_classifier   import PlanetClassifier
from .transit_utils       import TransitAnalyzer
from .tidal_locking       import TidalLockingEstimator
from .constants           import T_EFF_SUN, R_JUPITER_REARTH


# =============================================================================
# Known Systems Database
# =============================================================================

KNOWN_SYSTEMS = {
    'Sun-Earth': {
        'star': {
            'T_eff': 5780, 'L_star': 1.0, 'R_star': 1.0,
            'M_star': 1.0, 'Fe_H': 0.0, 'age_Gyr': 4.6,
        },
        'planet': {
            'name': 'Earth',
            'R_planet': 1.0, 'P_orbital': 365.25,
            'a_AU': 1.0, 'transit_depth': 8.4e-5,
        },
        'expected': {
            'spectral_type': 'G2V',
            'solar_class': 'solar-like',
            'in_conservative_hz': True,
            'in_optimistic_hz': True,
            'planet_type': 'Terran',
            'tidally_locked': False,
        }
    },
    'HD 209458 (b)': {
        'star': {
            'T_eff': 6065, 'L_star': 1.61, 'R_star': 1.155,
            'M_star': 1.148, 'Fe_H': 0.00, 'age_Gyr': 3.0,
        },
        'planet': {
            'name': 'HD 209458 b',
            'R_planet': 15.1, 'P_orbital': 3.5247, 'a_AU': 0.04707,
        },
        'expected': {
            'spectral_type_class': 'F',
            'solar_class': 'super-solar',
            'in_conservative_hz': False,
            'planet_type': 'Hot Jupiter',
            'tidally_locked': True,
        }
    },
    'TRAPPIST-1 (e)': {
        'star': {
            'T_eff': 2566, 'L_star': 0.000553, 'R_star': 0.1192,
            'M_star': 0.0898, 'Fe_H': 0.04, 'age_Gyr': 7.6,
        },
        'planet': {
            'name': 'TRAPPIST-1 e',
            'R_planet': 0.920, 'P_orbital': 6.101, 'a_AU': 0.02928,
        },
        'expected': {
            'spectral_type_class': 'M',
            'solar_class': 'sub-solar',
            'in_optimistic_hz': True,
            'planet_type': 'Terran',
            'tidally_locked': True,
        }
    },
    'Proxima Centauri (b)': {
        'star': {
            'T_eff': 3042, 'L_star': 0.001567, 'R_star': 0.1542,
            'M_star': 0.1221, 'Fe_H': 0.21, 'age_Gyr': 4.85,
        },
        'planet': {
            'name': 'Proxima Centauri b',
            'R_planet': 1.08, 'P_orbital': 11.186, 'a_AU': 0.04856,
        },
        'expected': {
            'spectral_type_class': 'M',
            'solar_class': 'sub-solar',
            'in_optimistic_hz': True,
            'planet_type': 'Terran',
            'tidally_locked': True,
        }
    },
    'Kepler-22 (b)': {
        'star': {
            'T_eff': 5518, 'L_star': 0.79, 'R_star': 0.979,
            'M_star': 0.970, 'Fe_H': -0.29, 'age_Gyr': 4.0,
        },
        'planet': {
            'name': 'Kepler-22 b',
            'R_planet': 2.38, 'P_orbital': 289.862, 'a_AU': 0.849,
        },
        'expected': {
            'spectral_type_class': 'G',
            'solar_class': 'sub-solar',
            'in_optimistic_hz': True,
            'planet_type': 'Sub-Neptune',
        }
    },
    '51 Pegasi (b)': {
        'star': {
            'T_eff': 5793, 'L_star': 1.36, 'R_star': 1.237,
            'M_star': 1.11, 'Fe_H': 0.20, 'age_Gyr': 6.1,
        },
        'planet': {
            'name': '51 Pegasi b',
            'R_planet': 12.7, 'P_orbital': 4.231, 'a_AU': 0.0527,
        },
        'expected': {
            'spectral_type_class': 'G',
            'solar_class': 'super-solar',
            'in_conservative_hz': False,
            'planet_type': 'Hot Jupiter',
            'tidally_locked': True,
        }
    },
    'GJ 1214 (b)': {
        'star': {
            'T_eff': 3026, 'L_star': 0.00433, 'R_star': 0.211,
            'M_star': 0.176, 'Fe_H': 0.29, 'age_Gyr': 6.0,
        },
        'planet': {
            'name': 'GJ 1214 b',
            'R_planet': 2.678, 'P_orbital': 1.580, 'a_AU': 0.01411,
        },
        'expected': {
            'spectral_type_class': 'M',
            'solar_class': 'sub-solar',
            'in_conservative_hz': False,
            'planet_type': 'Hot Sub-Neptune',
            'tidally_locked': True,
        }
    },
}


# =============================================================================
# Helpers
# =============================================================================

def _header(title):
    print(f"\n{'='*70}\n  {title}\n{'='*70}")


def _check(name, computed, expected, tolerance=None):
    if tolerance is not None:
        match = abs(computed - expected) <= tolerance
    elif isinstance(expected, bool):
        match = computed == expected
    elif isinstance(expected, str):
        match = expected.lower() in str(computed).lower()
    else:
        match = computed == expected
    sym = '+' if match else 'X'
    status = '[PASS]' if match else '[FAIL]'
    print(f"  {sym} {name:<38} computed={str(computed):<22} "
          f"expected={str(expected):<20} {status}")
    return match


# =============================================================================
# Benchmark suites
# =============================================================================

def run_sun_earth_benchmark():
    """Primary validation: Sun-Earth system."""
    _header("BENCHMARK 1: Sun–Earth System")
    sys = KNOWN_SYSTEMS['Sun-Earth']
    star, planet, exp = sys['star'], sys['planet'], sys['expected']
    n_pass = n_total = 0

    # HZ boundaries
    print("\n  --- Habitable Zone (Kopparapu et al. 2014) ---")
    hz = HabitableZoneCalculator()
    b  = hz.compute_boundaries(star['T_eff'], star['L_star'])

    expected_seff = {
        'recent_venus': 1.7763, 'runaway_greenhouse': 1.0385,
        'moist_greenhouse': 1.0146, 'maximum_greenhouse': 0.3507,
        'early_mars': 0.3207,
    }
    for bname, exp_s in expected_seff.items():
        exp_d = 1.0 / np.sqrt(exp_s)
        n_total += 1
        n_pass += _check(f"S_eff ({bname})",
                         round(b[bname]['S_eff'], 4), exp_s, tolerance=0.005)
        n_total += 1
        n_pass += _check(f"Distance ({bname})",
                         round(b[bname]['distance_AU'], 3), round(exp_d, 3), tolerance=0.005)

    orbit = hz.classify_orbit(star['T_eff'], star['L_star'], planet['a_AU'])
    n_total += 1; n_pass += _check("Earth in Conservative HZ", orbit['in_conservative_hz'], True)
    n_total += 1; n_pass += _check("Earth in Optimistic HZ",   orbit['in_optimistic_hz'],   True)
    n_total += 1; n_pass += _check("Earth insolation ~ 1.0",
                                    round(orbit['insolation_S_earth'], 2), 1.0, tolerance=0.05)

    # Stellar classification
    print("\n  --- Stellar Classification ---")
    sc = StellarClassifier()
    sres = sc.classify(star['T_eff'], star['L_star'], star['R_star'], star['M_star'], star['Fe_H'])
    n_total += 1; n_pass += _check("Spectral type",
                                    sres['spectral_type']['full_designation'], exp['spectral_type'])
    n_total += 1; n_pass += _check("Solar class",
                                    sres['solar_classification']['classification'], exp['solar_class'])

    # Planet classification
    print("\n  --- Planet Classification ---")
    pc = PlanetClassifier()
    pres = pc.classify(planet['R_planet'], planet['P_orbital'],
                       star['T_eff'], star['L_star'], planet['a_AU'])
    n_total += 1; n_pass += _check("Planet type",
                                    pres.get('type', pres['size_class']), exp['planet_type'])

    # HITE index (Earth should be reasonably habitable: HITE > 0.4)
    print("\n  --- HITE Index ---")
    n_total += 1
    hite_ok = pres.get('hite_index', {}).get('hite_score', 0) > 0.4
    n_pass += _check("Earth HITE > 0.4", hite_ok, True)

    # Transit utilities
    print("\n  --- Transit Utilities ---")
    ta = TransitAnalyzer()
    depth = ta.transit_depth_from_radius(planet['R_planet'], star['R_star'])
    n_total += 1; n_pass += _check("Transit depth (Earth-Sun) ~8.4e-5",
                                    round(depth * 1e5, 1), 8.4, tolerance=0.5)
    R_rec = ta.planet_radius_from_depth(depth, star['R_star'])
    n_total += 1; n_pass += _check("Recovered R_planet",
                                    round(R_rec, 3), planet['R_planet'], tolerance=0.01)
    a_kep = ta.semi_major_axis(planet['P_orbital'], star['M_star'])
    n_total += 1; n_pass += _check("Kepler 3rd law (a)",
                                    round(a_kep, 3), planet['a_AU'], tolerance=0.01)
    T_eq  = ta.equilibrium_temperature(star['T_eff'], star['R_star'],
                                        planet['a_AU'], albedo=0.306)
    n_total += 1; n_pass += _check("Equilibrium T_eq ~ 255 K",
                                    round(T_eq, 0), 255, tolerance=5)

    # Tidal locking
    print("\n  --- Tidal Locking ---")
    tl = TidalLockingEstimator()
    tidal = tl.estimate(planet['a_AU'], star['M_star'], planet['R_planet'],
                         system_age_gyr=star['age_Gyr'])
    n_total += 1; n_pass += _check("Earth NOT tidally locked",
                                    tidal['is_tidally_locked'], exp['tidally_locked'])

    # XUV flux
    print("\n  --- XUV Flux ---")
    sc2 = StellarClassifier()
    xuv = sc2.estimate_xuv_flux(star['T_eff'], star['L_star'], star['age_Gyr'], planet['a_AU'])
    n_total += 1
    # At 4.6 Gyr, Sun's XUV should be < 10× Earth's current
    n_pass += _check("Earth XUV flux < 10 Earth units",
                      xuv['flux_XUV_earth_units'] < 10, True)

    print(f"\n  {'-'*58}")
    pct = 100 * n_pass / n_total if n_total else 0
    status = "ALL PASSED" if n_pass == n_total else f"{n_total - n_pass} FAILURES"
    print(f"  Sun-Earth Benchmark: {n_pass}/{n_total} ({pct:.0f}%) — {status}")
    return n_pass, n_total


def run_known_systems_benchmark():
    """Validate against multiple known exoplanet systems."""
    _header("BENCHMARK 2: Known Exoplanet Systems")
    hz = HabitableZoneCalculator()
    sc = StellarClassifier()
    pc = PlanetClassifier(hz_calculator=hz)
    tl = TidalLockingEstimator()

    total_pass = total_tests = 0

    for sys_name, sys_data in KNOWN_SYSTEMS.items():
        if sys_name == 'Sun-Earth':
            continue
        print(f"\n  --- {sys_name} ---")
        star, planet, exp = sys_data['star'], sys_data['planet'], sys_data['expected']
        n_pass = n_tests = 0

        sres = sc.classify(star['T_eff'], star.get('L_star'),
                           star.get('R_star'), star.get('M_star'), star.get('Fe_H'))

        if 'spectral_type_class' in exp:
            n_tests += 1
            n_pass += _check("Spectral class",
                              sres['spectral_type']['spectral_class'],
                              exp['spectral_type_class'])

        if 'solar_class' in exp:
            n_tests += 1
            n_pass += _check("Solar class",
                              sres['solar_classification']['classification'],
                              exp['solar_class'])

        pres = pc.classify(planet['R_planet'], planet.get('P_orbital'),
                           star['T_eff'], star.get('L_star'), planet.get('a_AU'))

        if 'planet_type' in exp:
            n_tests += 1
            n_pass += _check("Planet type",
                              pres.get('type', pres['size_class']), exp['planet_type'])

        if 'in_conservative_hz' in exp and planet.get('a_AU') and star.get('L_star'):
            orb = hz.classify_orbit(star['T_eff'], star['L_star'], planet['a_AU'])
            n_tests += 1
            n_pass += _check("In conservative HZ",
                              orb['in_conservative_hz'], exp['in_conservative_hz'])

        if 'in_optimistic_hz' in exp and planet.get('a_AU') and star.get('L_star'):
            orb = hz.classify_orbit(star['T_eff'], star['L_star'], planet['a_AU'])
            n_tests += 1
            n_pass += _check("In optimistic HZ",
                              orb['in_optimistic_hz'], exp['in_optimistic_hz'])

        if 'tidally_locked' in exp and planet.get('a_AU'):
            tidal = tl.estimate(planet['a_AU'], star['M_star'],
                                planet['R_planet'], system_age_gyr=star.get('age_Gyr'))
            n_tests += 1
            n_pass += _check("Tidally locked",
                              tidal['is_tidally_locked'], exp['tidally_locked'])

        print(f"  Result: {n_pass}/{n_tests} passed")
        total_pass += n_pass; total_tests += n_tests

    print(f"\n  {'-'*58}")
    print(f"  Known Systems: {total_pass}/{total_tests} passed")
    return total_pass, total_tests


def run_transit_derivation_benchmark():
    """Test full transit parameter derivation pipeline."""
    _header("BENCHMARK 3: Transit Parameter Derivation")
    ta = TransitAnalyzer()
    n_pass = n_total = 0

    print("\n  --- HD 209458 b ---")
    p = ta.derive_planet_params(
        transit_depth=0.01467, P_orbital_days=3.5247,
        R_star_Rsun=1.155, M_star_Msun=1.148,
        T_eff_star=6065, L_star_Lsun=1.61, albedo=0.038
    )
    n_total += 1; n_pass += _check("Rp (R_Earth) ~ 15.1",
                                    round(p['planet_radius_Rearth'], 1), 15.1, tolerance=1.5)
    n_total += 1; n_pass += _check("a (AU) ~ 0.047",
                                    round(p['semi_major_axis_AU'], 3), 0.047, tolerance=0.005)
    n_total += 1; n_pass += _check("T_eq ~ 1450 K",
                                    round(p['equilibrium_temp_K'], 0), 1450, tolerance=100)
    n_total += 1; n_pass += _check("Insolation > 100 S_Earth",
                                    p['insolation_S_earth'] > 100, True)

    print(f"\n  Transit Derivation: {n_pass}/{n_total} passed")
    return n_pass, n_total


def run_uncertainty_benchmark():
    """Test Monte Carlo uncertainty propagation."""
    _header("BENCHMARK 4: Uncertainty Propagation")
    ta = TransitAnalyzer()
    n_pass = n_total = 0

    print("\n  --- HD 209458 b (with uncertainties) ---")
    unc = ta.propagate_uncertainties(
        transit_depth=0.01467, transit_depth_err=0.0003,
        R_star_Rsun=1.155,     R_star_err=0.016,
        P_orbital_days=3.5247, P_err=0.0002,
        M_star_Msun=1.148,     M_star_err=0.05,
        T_eff_star=6065,       T_eff_err=100,
        n_samples=5000
    )
    Rp_med  = unc['planet_radius_Rearth']['median']
    Rp_err  = unc['planet_radius_Rearth']['lower_1sigma']
    a_med   = unc['semi_major_axis_AU']['median']

    n_total += 1; n_pass += _check("MC Rp median ~ 15 R_Earth",
                                    round(Rp_med, 0), 15.0, tolerance=2.0)
    n_total += 1; n_pass += _check("MC a median ~ 0.047 AU",
                                    round(a_med, 3), 0.047, tolerance=0.005)
    n_total += 1; n_pass += _check("MC Rp 1σ error < 5%",
                                    unc['planet_radius_Rearth']['relative_err_pct'] < 5, True)

    print(f"\n  Uncertainty Propagation: {n_pass}/{n_total} passed")
    return n_pass, n_total


def run_tidal_sensitivity_benchmark():
    """Test tidal locking sensitivity analysis."""
    _header("BENCHMARK 5: Tidal Locking Sensitivity")
    tl = TidalLockingEstimator()
    n_pass = n_total = 0

    print("\n  --- Earth sensitivity ---")
    res_e = tl.sensitivity_analysis(1.0, 1.0, 1.0, 4.6)
    n_total += 1; n_pass += _check("Earth lock prob < 30%",
                                    res_e['lock_probability'] < 0.3, True)

    print("\n  --- Proxima Cen b sensitivity ---")
    res_p = tl.sensitivity_analysis(0.04856, 0.1221, 1.08, 4.85)
    n_total += 1; n_pass += _check("Proxima b lock prob > 70%",
                                    res_p['lock_probability'] > 0.7, True)

    print("\n  --- Tidal locking zone (Sun) ---")
    zone = tl.tidal_locking_zone(1.0, 4.6)
    n_total += 1; n_pass += _check("Sun lock zone < 0.6 AU",
                                    zone['a_lock_AU'] < 0.6, True)

    print(f"\n  Tidal Sensitivity: {n_pass}/{n_total} passed")
    return n_pass, n_total


def run_hite_benchmark():
    """HITE index sanity checks."""
    _header("BENCHMARK 6: HITE Index")
    pc = PlanetClassifier()
    n_pass = n_total = 0

    print("\n  --- Earth around Sun ---")
    hite_e = pc.compute_hite(1.0, 1.0, 5780, 1.0, 'G', 0.0)
    n_total += 1; n_pass += _check("Earth HITE > 0.5", hite_e['hite_score'] > 0.5, True)

    print("\n  --- Hot Jupiter (low HITE expected) ---")
    hite_hj = pc.compute_hite(12.0, 0.05, 6000, 1.5, 'F', 0.0)
    n_total += 1; n_pass += _check("Hot Jupiter HITE < 0.5", hite_hj['hite_score'] < 0.5, True)

    print("\n  --- TRAPPIST-1 e (should be moderately habitable) ---")
    hite_t1 = pc.compute_hite(0.92, 0.02928, 2566, 0.000553, 'M', 0.0)
    n_total += 1; n_pass += _check("TRAPPIST-1e HITE > 0.2", hite_t1['hite_score'] > 0.2, True)

    print(f"\n  HITE: {n_pass}/{n_total} passed")
    return n_pass, n_total


def run_wind_signature_benchmark():
    """Atmospheric wind detection tests."""
    _header("BENCHMARK 7: Atmospheric Wind Signatures")
    tl = TidalLockingEstimator()
    n_pass = n_total = 0

    print("\n  --- HD 209458b-like: strong prograde jet ---")
    wind = tl.atmospheric_wind_signature(-1.2, 1.0)
    n_total += 1; n_pass += _check("Locked indicator = True",
                                    wind['tidal_locked_indicator'], True)
    n_total += 1; n_pass += _check("Δv > 2 km/s",
                                    wind['delta_v_km_s'] > 2.0, True)

    print("\n  --- Symmetric: freely rotating ---")
    wind2 = tl.atmospheric_wind_signature(0.1, 0.1)
    n_total += 1; n_pass += _check("Locked indicator = False",
                                    wind2['tidal_locked_indicator'], False)

    print("\n  --- Net blueshift: day-to-night wind ---")
    wind3 = tl.atmospheric_wind_signature(-2.0, -1.5)
    n_total += 1; n_pass += _check("Net blueshift detected",
                                    wind3['mean_shift_km_s'] < -0.5, True)

    print(f"\n  Wind Signatures: {n_pass}/{n_total} passed")
    return n_pass, n_total


def run_all_benchmarks():
    """Run all validation suites and print summary."""
    _header("ExoHabit Framework — Full Benchmark Suite")

    suites = [
        ("Sun-Earth System",         run_sun_earth_benchmark),
        ("Known Exoplanets",         run_known_systems_benchmark),
        ("Transit Derivation",       run_transit_derivation_benchmark),
        ("Uncertainty Propagation",  run_uncertainty_benchmark),
        ("Tidal Locking Sensitivity",run_tidal_sensitivity_benchmark),
        ("HITE Index",               run_hite_benchmark),
        ("Wind Signatures",          run_wind_signature_benchmark),
    ]

    results = []
    for name, func in suites:
        try:
            p, t = func()
        except Exception as e:
            print(f"\n  [ERROR] {name}: {e}")
            p, t = 0, 1
        results.append((name, p, t))

    _header("BENCHMARK SUMMARY")
    total_pass = total_tests = 0
    for name, p, t in results:
        sym = '+' if p == t else 'X'
        print(f"  {sym} {name:<35} {p:>3}/{t:<3}")
        total_pass += p; total_tests += t

    print(f"\n  {'─'*52}")
    pct    = 100 * total_pass / total_tests if total_tests else 0
    status = "ALL PASSED ✓" if total_pass == total_tests else "SOME FAILURES"
    print(f"  TOTAL: {total_pass}/{total_tests} ({pct:.0f}%) — {status}")
    print(f"{'='*70}\n")
    return total_pass, total_tests


if __name__ == '__main__':
    run_all_benchmarks()
