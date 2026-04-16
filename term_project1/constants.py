"""
Physical constants, Kopparapu et al. (2013/2014) HZ coefficients,
planet classification boundaries, spectral type mappings,
tidal Q/k2 values, and HITE index parameters.

References:
  - Kopparapu et al. 2013, ApJ, 765, 131
  - Kopparapu et al. 2014, ApJ, 787, L29
  - Fulton et al. 2017, AJ, 154, 109
  - Chen & Kipping 2017, ApJ, 834, 17
  - Barnes et al. 2015, arXiv:1509.08922 (HITE)
  - Gladman et al. 1996, Icarus, 122, 166
  - Johnstone et al. 2021 (Mors / XUV)
"""

import numpy as np

# =============================================================================
# Physical Constants (SI + CGS + Astronomical)
# =============================================================================

G_CGS = 6.67430e-8          # Gravitational constant (cm^3 g^-1 s^-2)
G_SI  = 6.67430e-11         # Gravitational constant (m^3 kg^-1 s^-2)
C_SI  = 2.99792458e8        # Speed of light (m/s)
C_KM_S = 299792.458         # Speed of light (km/s)
K_B   = 1.380649e-23        # Boltzmann constant (J/K)
SIGMA_SB = 5.670374419e-8   # Stefan-Boltzmann (W m^-2 K^-4)
H_PLANCK = 6.62607015e-34   # Planck constant (J s)

# Solar reference values
T_EFF_SUN    = 5780.0       # K
L_SUN        = 3.828e33     # erg/s
L_SUN_SI     = 3.828e26     # W
R_SUN        = 6.9634e10    # cm
R_SUN_SI     = 6.9634e8     # m
R_SUN_AU     = 0.00465047   # AU
M_SUN        = 1.989e33     # g
M_SUN_SI     = 1.989e30     # kg
M_SUN_KG     = 1.989e30     # kg (alias)

# Earth reference values
R_EARTH      = 6.371e8      # cm
R_EARTH_SI   = 6.371e6      # m
R_EARTH_RJUP = 0.08921      # R_Jupiter
M_EARTH      = 5.972e27     # g
M_EARTH_SI   = 5.972e24     # kg
M_EARTH_KG   = 5.972e24     # kg (alias)

# Jupiter reference values
R_JUPITER       = 7.1492e9      # cm
R_JUPITER_SI    = 7.1492e7      # m
R_JUPITER_REARTH = 11.209       # R_Earth
M_JUPITER       = 1.898e30      # g
M_JUPITER_SI    = 1.898e27      # kg

# Unit conversions
AU_CM   = 1.496e13          # 1 AU in cm
AU_M    = 1.496e11          # 1 AU in m
YEAR_S  = 3.1557e7          # 1 year in seconds
DAY_S   = 86400.0           # 1 day in seconds
PC_CM   = 3.086e18          # 1 parsec in cm
GYR_S   = 3.1557e16         # 1 Gyr in seconds

# Earth orbital/physical parameters (benchmarking)
EARTH_SEMI_MAJOR_AXIS   = 1.0       # AU
EARTH_ORBITAL_PERIOD    = 365.25    # days
EARTH_INSOLATION        = 1.0       # S_Earth (by definition)
EARTH_ALBEDO            = 0.306
EARTH_EQUILIBRIUM_TEMP  = 255.0     # K (without greenhouse)
EARTH_SURFACE_TEMP      = 288.0     # K (with greenhouse)
EARTH_OMEGA             = 7.2921e-5 # rad/s (rotation angular velocity)
EARTH_ESCAPE_VEL        = 11186.0   # m/s

# =============================================================================
# Kopparapu et al. (2013/2014) HZ Boundary Coefficients
# =============================================================================
# Table 1 of Kopparapu et al. 2014 (arXiv:1404.5292v2)
# Formula: S_eff = S_eff_sun + a*T* + b*T*^2 + c*T*^3 + d*T*^4
# where T* = T_eff - 5780 K
# Valid for T_eff in [2600, 7200] K

KOPPARAPU_COEFFICIENTS = {
    'recent_venus': {
        'S_eff_sun': 1.7763,
        'a': 1.4335e-4, 'b': 3.3954e-9, 'c': -7.6364e-12, 'd': -1.5702e-15,
        'description': 'Optimistic inner edge (empirical Venus limit)'
    },
    'runaway_greenhouse': {
        'S_eff_sun': 1.0385,
        'a': 1.2456e-4, 'b': 1.4612e-8, 'c': -7.6345e-12, 'd': -1.7511e-15,
        'description': 'Conservative inner edge (runaway greenhouse)'
    },
    'moist_greenhouse': {
        'S_eff_sun': 1.0146,
        'a': 8.1884e-5, 'b': 1.9394e-9, 'c': -4.3618e-12, 'd': -6.8260e-16,
        'description': 'Water loss limit'
    },
    'maximum_greenhouse': {
        'S_eff_sun': 0.3507,
        'a': 5.9578e-5, 'b': 1.6707e-9, 'c': -3.0058e-12, 'd': -5.1925e-16,
        'description': 'Conservative outer edge (max CO2 greenhouse)'
    },
    'early_mars': {
        'S_eff_sun': 0.3207,
        'a': 5.4471e-5, 'b': 1.5275e-9, 'c': -2.1709e-12, 'd': -3.8282e-16,
        'description': 'Optimistic outer edge (empirical Mars limit)'
    }
}

# Mass-dependent coefficients (Kopparapu 2014, Table 1)
KOPPARAPU_MASS_DEPENDENT = {
    0.1: {
        'runaway_greenhouse': {
            'S_eff_sun': 1.0146, 'a': 8.1884e-5, 'b': 1.9394e-9,
            'c': -4.3618e-12, 'd': -6.8260e-16
        },
        'maximum_greenhouse': {
            'S_eff_sun': 0.3507, 'a': 5.9578e-5, 'b': 1.6707e-9,
            'c': -3.0058e-12, 'd': -5.1925e-16
        },
    },
    0.5: {
        'runaway_greenhouse': {
            'S_eff_sun': 1.0280, 'a': 1.0698e-4, 'b': 1.1308e-8,
            'c': -5.9715e-12, 'd': -1.3710e-15
        },
        'maximum_greenhouse': {
            'S_eff_sun': 0.3507, 'a': 5.9578e-5, 'b': 1.6707e-9,
            'c': -3.0058e-12, 'd': -5.1925e-16
        },
    },
    1.0: {
        'runaway_greenhouse': {
            'S_eff_sun': 1.0385, 'a': 1.2456e-4, 'b': 1.4612e-8,
            'c': -7.6345e-12, 'd': -1.7511e-15
        },
        'maximum_greenhouse': {
            'S_eff_sun': 0.3507, 'a': 5.9578e-5, 'b': 1.6707e-9,
            'c': -3.0058e-12, 'd': -5.1925e-16
        },
    },
    2.0: {
        'runaway_greenhouse': {
            'S_eff_sun': 1.0512, 'a': 1.4342e-4, 'b': 1.8075e-8,
            'c': -9.5241e-12, 'd': -2.1777e-15
        },
        'maximum_greenhouse': {
            'S_eff_sun': 0.3507, 'a': 5.9578e-5, 'b': 1.6707e-9,
            'c': -3.0058e-12, 'd': -5.1925e-16
        },
    },
    5.0: {
        'runaway_greenhouse': {
            'S_eff_sun': 1.0766, 'a': 1.7661e-4, 'b': 2.3451e-8,
            'c': -1.2612e-11, 'd': -2.8590e-15
        },
        'maximum_greenhouse': {
            'S_eff_sun': 0.3507, 'a': 5.9578e-5, 'b': 1.6707e-9,
            'c': -3.0058e-12, 'd': -5.1925e-16
        },
    }
}

# =============================================================================
# Planet Classification Boundaries (Fulton et al. 2017 + Petigura et al. 2018)
# =============================================================================

PLANET_RADIUS_BOUNDARIES = {
    # (min_R_earth, max_R_earth)
    'sub_earth':    (0.0, 0.5),
    'terran':       (0.5, 1.25),
    'super_earth':  (1.25, 2.0),
    'sub_neptune':  (2.0, 4.0),
    'neptune_like': (4.0, 6.0),
    'sub_saturn':   (6.0, 10.0),
    'gas_giant':    (10.0, np.inf),
}

# Radius Valley (Fulton Gap): deficit of planets in this range
RADIUS_VALLEY = (1.5, 2.0)   # R_Earth

# Period-based sub-classifications (days)
PERIOD_BOUNDARIES = {
    'ultra_short_period': (0.0, 1.0),
    'hot':                (0.0, 10.0),
    'warm':               (10.0, 200.0),
    'temperate':          (200.0, 500.0),
    'cold':               (500.0, np.inf),
}

# =============================================================================
# Spectral Type Classification (Morgan-Keenan)
# =============================================================================

SPECTRAL_TYPES = {
    'O': (30000, np.inf),
    'B': (10000, 30000),
    'A': (7500, 10000),
    'F': (6000, 7500),
    'G': (5200, 6000),
    'K': (3700, 5200),
    'M': (2400, 3700),
    'L': (1300, 2400),
    'T': (550,  1300),
    'Y': (0,    550),
}

# =============================================================================
# Tidal Locking Parameters
# =============================================================================

TIDAL_Q = {
    'rocky_earth_like': 100,
    'rocky_dry':        500,
    'icy':              50,
    'gas_giant':        1e5,
    'ice_giant':        1e4,
}

LOVE_NUMBER_K2 = {
    'rocky_earth_like': 0.299,
    'rocky_dry':        0.17,
    'icy':              0.30,
    'gas_giant':        0.51,
    'ice_giant':        0.41,
}

# =============================================================================
# Insolation Flux Zones (relative to Earth's insolation)
# =============================================================================

INSOLATION_ZONES = {
    'extreme_hot':        (100.0, np.inf),
    'very_hot':           (10.0, 100.0),
    'hot':                (2.0, 10.0),
    'optimistic_inner':   (1.78, 2.0),
    'conservative_inner': (1.04, 1.78),
    'hz_earth_like':      (0.35, 1.04),
    'conservative_outer': (0.32, 0.35),
    'optimistic_outer':   (0.2, 0.32),
    'cold':               (0.0, 0.2),
}

# =============================================================================
# Mass-Radius Empirical Relations (Chen & Kipping 2017)
# =============================================================================

MASS_RADIUS_RELATIONS = {
    'terran': {
        'C': 1.008, 'gamma': 0.279,
        'M_range': (0.0, 2.04),
    },
    'neptunian': {
        'C': 0.808, 'gamma': 0.589,
        'M_range': (2.04, 131.6),
    },
    'jovian': {
        'C': 17.739, 'gamma': -0.044,
        'M_range': (131.6, 26000.0),
    },
}

# =============================================================================
# XUV / Stellar Activity Proxies (Johnstone et al. 2021 / Ribas et al. 2005)
# =============================================================================
# XUV luminosity as a function of stellar age (approximate power laws)
# L_XUV / L_bol ~ (t/t_sat)^{-alpha}  for t > t_sat
# During saturation: L_XUV / L_bol ~ f_sat

XUV_PARAMETERS = {
    'G': {'f_sat': 1e-3, 't_sat_Gyr': 0.1, 'alpha': 1.23},
    'K': {'f_sat': 1e-3, 't_sat_Gyr': 0.3, 'alpha': 1.23},
    'M': {'f_sat': 1e-3, 't_sat_Gyr': 1.0, 'alpha': 1.23},
    'F': {'f_sat': 5e-4, 't_sat_Gyr': 0.05, 'alpha': 1.23},
}

# =============================================================================
# HITE Index Parameters (Barnes et al. 2015)
# =============================================================================
# HITE = Habitability Index for Transiting Exoplanets
# Combines: HZ location, eccentricity, tidal heating, stellar flux

HITE_WEIGHTS = {
    'hz_flux':      0.40,   # Fraction of stellar flux in HZ range
    'tidal_factor': 0.20,   # Penalty for extreme tidal heating
    'stellar_type': 0.20,   # Suitability of host star type
    'radius_factor': 0.20,  # Planet size suitability (rocky preferred)
}

# Optimal stellar types for habitability (Barnes et al. 2015)
STELLAR_HABITABILITY_SCORES = {
    'G': 1.0,   # Best: stable, long-lived, UV manageable
    'K': 0.9,   # Very good: quiet, long-lived
    'F': 0.6,   # OK: UV-intense, shorter lifetime
    'M': 0.5,   # Mixed: long-lived but flares, tidal locking
    'A': 0.2,   # Poor: too luminous, short-lived
    'B': 0.05,  # Very poor
    'O': 0.01,  # Essentially uninhabitable
}
