"""
Publication-Quality Plotting
==============================
Visualization tools for ExoHabit framework outputs.

Plots:
  - HZ diagrams (single star + T_eff range)
  - Radius-Period scatter
  - Insolation-Radius
  - Population summary (4-panel)
  - Tidal locking map
  - HITE distribution
  - XUV flux evolution
  - Planet type × stellar class breakdown

All plots use a dark, publication-quality matplotlib aesthetic.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from .constants import (
    PLANET_RADIUS_BOUNDARIES, RADIUS_VALLEY,
    T_EFF_SUN, R_JUPITER_REARTH
)
from .habitable_zone import HabitableZoneCalculator


# =============================================================================
# Style
# =============================================================================

def set_style():
    """Standard Academic Publication-quality matplotlib style."""
    plt.rcParams.update({
        'figure.facecolor':  'white',
        'axes.facecolor':    'white',
        'axes.edgecolor':    'black',
        'axes.labelcolor':   'black',
        'axes.titlesize':    14,
        'axes.labelsize':    12,
        'text.color':        'black',
        'xtick.color':       'black',
        'ytick.color':       'black',
        'xtick.labelsize':   10,
        'ytick.labelsize':   10,
        'xtick.direction':   'in',
        'ytick.direction':   'in',
        'legend.facecolor':  'white',
        'legend.edgecolor':  'black',
        'legend.fontsize':   10,
        'grid.color':        'gray',
        'grid.alpha':        0.2,
        'grid.linestyle':    '--',
        'font.family':       'serif',
        'font.serif':        ['Times New Roman', 'Times', 'serif'],
        'figure.dpi':        150,
        'savefig.dpi':       300,
        'savefig.facecolor': 'white',
        'savefig.bbox':      'tight',
    })


COLORS = {
    'hz_conservative': '#2ca02c',  # standard green
    'hz_optimistic':   '#98df8a',
    'hot_zone':        '#d62728',  # standard red
    'cold_zone':       '#1f77b4',  # standard blue
    'venus_like':      '#ff7f0e',  # standard orange
    'mars_like':       '#8c564b',  # standard brown
    'terran':          '#2ca02c',
    'super_earth':     '#17becf',
    'sub_neptune':     '#9467bd',
    'neptune_like':    '#1f77b4',
    'sub_saturn':      '#e377c2',
    'gas_giant':       '#d62728',
    'super_solar':     '#ff7f0e',
    'sub_solar':       '#1f77b4',
    'solar_like':      '#2ca02c',
    'accent':          '#000000',
    'muted':           '#7f7f7f',
    'highlight':       '#000000',
}

PLANET_TYPE_COLORS = {
    'Hot Jupiter':     '#d62728', 'Warm Jupiter': '#ff7f0e',
    'Cold Jupiter':    '#8c564b', 'Hot Sub-Saturn': '#ff9896',
    'Sub-Saturn':      '#c5b0d5', 'Hot Neptune':  '#f7b6d2',
    'Warm Neptune':    '#c49c94', 'Cold Neptune': '#9edae5',
    'Hot Sub-Neptune': '#dbdb8d', 'Sub-Neptune':  '#9467bd',
    'Ultra-Short Period Super-Earth': '#ffbb78',
    'Hot Super-Earth': '#8c564b', 'Super-Earth':  '#17becf',
    'Ultra-Short Period Terran': '#e377c2',
    'Terran':          '#2ca02c', 'Sub-Earth':    '#98df8a',
}


# =============================================================================
# HZ Diagrams
# =============================================================================

def plot_hz_diagram(T_eff, L_star, planets=None, title=None,
                    show_earth=True, ax=None, save_path=None):
    """
    Single-star habitable zone diagram.

    Parameters
    ----------
    T_eff : float       Stellar effective temperature (K)
    L_star : float      Stellar luminosity (L_sun)
    planets : list      [{'name': str, 'a_AU': float, 'R_earth': float}, ...]
    show_earth : bool   Overlay Earth for reference (near solar T_eff)
    ax : Axes, opt
    save_path : str, opt
    """
    set_style()
    hz = HabitableZoneCalculator()
    b  = hz.compute_boundaries(T_eff, L_star)

    if ax is None:
        fig, ax = plt.subplots(figsize=(14, 4))
    else:
        fig = ax.get_figure()

    rv_d  = b['recent_venus']['distance_AU']
    rg_d  = b['runaway_greenhouse']['distance_AU']
    mg_d  = b['moist_greenhouse']['distance_AU']
    mxg_d = b['maximum_greenhouse']['distance_AU']
    em_d  = b['early_mars']['distance_AU']
    min_d = rv_d * 0.3
    max_d = em_d * 1.5

    ax.axvspan(min_d, rv_d,  alpha=0.25, color=COLORS['hot_zone'],     label='Too Hot')
    ax.axvspan(rv_d,  rg_d,  alpha=0.35, color=COLORS['venus_like'],   label='Optimistic HZ (inner)')
    ax.axvspan(rg_d,  mxg_d, alpha=0.45, color=COLORS['hz_conservative'], label='Conservative HZ')
    ax.axvspan(mxg_d, em_d,  alpha=0.35, color=COLORS['mars_like'],    label='Optimistic HZ (outer)')
    ax.axvspan(em_d,  max_d, alpha=0.25, color=COLORS['cold_zone'],    label='Too Cold')

    for bname in hz.BOUNDARY_NAMES:
        d = b[bname]['distance_AU']
        ax.axvline(d, color='white', alpha=0.4, linestyle='--', linewidth=0.8)
        ax.text(d, 0.93, f' {bname.replace("_"," ").title()}\n {d:.3f} AU',
                transform=ax.get_xaxis_transform(),
                fontsize=6.5, color='white', alpha=0.7, va='top', rotation=90)

    ax.plot(0, 0.5, '*', color='#fbbf24', markersize=18, zorder=10,
            transform=ax.get_yaxis_transform(), clip_on=False)

    if planets:
        for p in planets:
            ms = 8 + p.get('R_earth', 1) * 3
            ax.plot(p['a_AU'], 0.5, 'o', color='#58a6ff',
                    markersize=ms, zorder=10, markeredgecolor='white', markeredgewidth=1.5)
            ax.annotate(p.get('name', ''), (p['a_AU'], 0.62),
                        fontsize=9, color='white', ha='center', fontweight='bold')

    if show_earth and abs(T_eff - T_EFF_SUN) < 600:
        ax.plot(1.0, 0.5, 'o', color=COLORS['terran'],
                markersize=10, zorder=10, markeredgecolor='white', markeredgewidth=1.5)
        ax.annotate('Earth', (1.0, 0.35), fontsize=9,
                    color=COLORS['terran'], ha='center', fontweight='bold')

    ax.set_xlim(min_d, max_d)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xlabel('Distance from Star (AU)')
    title = title or f'Habitable Zone — T_eff={T_eff:.0f} K, L={L_star:.3f} L☉'
    ax.set_title(title, fontweight='bold', pad=14)
    ax.legend(loc='lower right', fontsize=8, ncol=2)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path)
    return fig, ax


def plot_hz_vs_teff(T_eff_range=None, save_path=None):
    """HZ boundaries as a function of stellar T_eff."""
    set_style()
    hz   = HabitableZoneCalculator()
    data = hz.compute_hz_for_teff_range(T_eff_range)
    T    = data['T_eff']

    fig, ax = plt.subplots(figsize=(12, 8))

    rv  = data['recent_venus']['distance_AU']
    rg  = data['runaway_greenhouse']['distance_AU']
    mg  = data['maximum_greenhouse']['distance_AU']
    em  = data['early_mars']['distance_AU']

    ax.fill_betweenx(T, rv, rg, alpha=0.3, color=COLORS['venus_like'], label='Optimistic Inner HZ')
    ax.fill_betweenx(T, rg, mg, alpha=0.4, color=COLORS['hz_conservative'], label='Conservative HZ')
    ax.fill_betweenx(T, mg, em, alpha=0.3, color=COLORS['mars_like'], label='Optimistic Outer HZ')

    names  = ['recent_venus', 'runaway_greenhouse', 'moist_greenhouse', 'maximum_greenhouse', 'early_mars']
    colors = ['#f59e0b', '#ef4444', '#fb923c', '#22c55e', '#3b82f6']
    labels = ['Recent Venus', 'Runaway GH', 'Moist GH', 'Maximum GH', 'Early Mars']
    for nm, cl, lb in zip(names, colors, labels):
        ax.plot(data[nm]['distance_AU'], T, color=cl, linewidth=2, label=lb)

    ax.plot(1.0, T_EFF_SUN, '*', color='#fbbf24', markersize=18, zorder=10,
            markeredgecolor='white', markeredgewidth=1)
    ax.annotate('Sun–Earth', (1.05, T_EFF_SUN), fontsize=10,
                color='#fbbf24', fontweight='bold', va='center')

    ax.set_xlabel('Distance (AU)')
    ax.set_ylabel('Stellar T_eff (K)')
    ax.set_title('Habitable Zone vs Stellar Temperature\n(Kopparapu et al. 2013/2014)',
                 fontweight='bold')
    ax.set_xscale('log')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path)
    return fig, ax


# =============================================================================
# Population Plots
# =============================================================================

def plot_radius_period(df, color_by='planet_type', save_path=None):
    """Radius vs Period scatter."""
    set_style()
    fig, ax = plt.subplots(figsize=(14, 9))
    mask    = df['pl_rade'].notna() & df['pl_orbper'].notna()
    pdf     = df[mask].copy()

    if color_by == 'planet_type' and 'planet_type' in pdf.columns:
        for ptype in pdf['planet_type'].unique():
            sub = pdf[pdf['planet_type'] == ptype]
            ax.scatter(sub['pl_orbper'], sub['pl_rade'], s=15, alpha=0.6,
                       color=PLANET_TYPE_COLORS.get(ptype, COLORS['muted']),
                       label=ptype, edgecolors='none')
    else:
        ax.scatter(pdf['pl_orbper'], pdf['pl_rade'], s=15, alpha=0.5,
                   color=COLORS['accent'], edgecolors='none')

    ax.axhspan(*RADIUS_VALLEY, alpha=0.12, color='white',
               label=f'Radius Valley ({RADIUS_VALLEY[0]}–{RADIUS_VALLEY[1]} R⊕)')
    ax.axhline(1.0, color=COLORS['terran'],    alpha=0.4, linestyle=':', linewidth=1)
    ax.axhline(R_JUPITER_REARTH, color=COLORS['gas_giant'], alpha=0.4, linestyle=':', linewidth=1)

    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('Orbital Period (days)'); ax.set_ylabel('Planet Radius (R⊕)')
    ax.set_title('Exoplanet Radius vs Orbital Period', fontweight='bold')
    ax.legend(loc='upper left', fontsize=7, ncol=2, markerscale=2)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path)
    return fig, ax


def plot_insolation_radius(df, save_path=None):
    """Insolation vs planet radius with HZ shading."""
    set_style()
    fig, ax = plt.subplots(figsize=(14, 9))

    insol_col = ('insolation_computed' if 'insolation_computed' in df.columns
                 else 'pl_insol' if 'pl_insol' in df.columns else None)
    if insol_col is None:
        print("No insolation data available.")
        return None, None

    mask = df['pl_rade'].notna() & df[insol_col].notna() & (df[insol_col] > 0)
    pdf  = df[mask]

    if 'in_conservative_hz' in pdf.columns:
        colors = [COLORS['hz_conservative'] if row.get('in_conservative_hz')
                  else COLORS['hz_optimistic'] if row.get('in_optimistic_hz')
                  else COLORS['muted']
                  for _, row in pdf.iterrows()]
        ax.scatter(pdf[insol_col], pdf['pl_rade'], s=15, alpha=0.6,
                   c=colors, edgecolors='none')
    else:
        ax.scatter(pdf[insol_col], pdf['pl_rade'], s=15, alpha=0.5,
                   color=COLORS['accent'], edgecolors='none')

    ax.axvspan(0.35, 1.04, alpha=0.2, color=COLORS['hz_conservative'], label='Conservative HZ (Sun)')
    ax.axvspan(0.32, 1.78, alpha=0.1, color=COLORS['hz_optimistic'],   label='Optimistic HZ (Sun)')
    ax.plot(1.0, 1.0, '*', color=COLORS['terran'], markersize=15, zorder=10,
            markeredgecolor='white', markeredgewidth=1, label='Earth')

    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('Insolation Flux (S⊕)'); ax.set_ylabel('Planet Radius (R⊕)')
    ax.set_title('Insolation Flux vs Planet Radius', fontweight='bold')
    ax.invert_xaxis()
    ax.legend(loc='upper left', fontsize=9)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path)
    return fig, ax


def plot_population_summary(df, save_path=None):
    """4-panel population summary."""
    set_style()
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Panel 1: Planet size distribution
    ax = axes[0, 0]
    col = 'planet_size_class' if 'planet_size_class' in df.columns else None
    if col:
        counts = df[col].value_counts()
        clrs   = [COLORS.get(k, COLORS['muted']) for k in counts.index]
        wedges, texts, autotexts = ax.pie(
            counts.values, labels=counts.index, colors=clrs,
            autopct='%1.1f%%', startangle=140, pctdistance=0.85,
            textprops={'color': '#c9d1d9', 'fontsize': 8}
        )
        for at in autotexts:
            at.set_fontsize(7)
        cc = plt.Circle((0, 0), 0.70, fc=ax.get_facecolor())
        ax.add_artist(cc)
    ax.set_title('Planet Size Distribution', fontweight='bold')

    # Panel 2: Stellar class bar
    ax = axes[0, 1]
    if 'solar_class' in df.columns:
        sc_counts = df['solar_class'].value_counts()
        bcolors   = [COLORS.get(k.replace('-', '_'), COLORS['muted']) for k in sc_counts.index]
        bars = ax.barh(range(len(sc_counts)), sc_counts.values, color=bcolors, alpha=0.85)
        ax.set_yticks(range(len(sc_counts))); ax.set_yticklabels(sc_counts.index)
        ax.set_xlabel('Count')
        for bar, val in zip(bars, sc_counts.values):
            ax.text(bar.get_width() + 5, bar.get_y() + bar.get_height()/2,
                    str(val), va='center', color='#c9d1d9', fontsize=10)
    ax.set_title('Host Star Classification', fontweight='bold')

    # Panel 3: HZ distribution
    ax = axes[1, 0]
    if 'in_conservative_hz' in df.columns:
        n_c = df['in_conservative_hz'].sum()
        n_o = (df['in_optimistic_hz'].sum() - n_c) if 'in_optimistic_hz' in df.columns else 0
        n_x = len(df) - n_c - max(0, n_o)
        labels = ['Conservative HZ', 'Optimistic Only', 'Outside HZ']
        vals   = [n_c, max(0, n_o), n_x]
        clrs   = [COLORS['hz_conservative'], COLORS['hz_optimistic'], COLORS['muted']]
        bars   = ax.bar(labels, vals, color=clrs, alpha=0.85)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                    str(int(val)), ha='center', color='#c9d1d9')
        ax.set_ylabel('Number of Planets')
    ax.set_title('Habitable Zone Distribution', fontweight='bold')

    # Panel 4: Tidal locking / HITE
    ax = axes[1, 1]
    if 'hite_score' in df.columns:
        hs = df['hite_score'].dropna()
        ax.hist(hs, bins=30, color=COLORS['hz_conservative'], alpha=0.8, edgecolor='none')
        ax.axvline(hs.mean(), color='white', linestyle='--', linewidth=1.5,
                   label=f'Mean = {hs.mean():.3f}')
        ax.set_xlabel('HITE Score')
        ax.set_ylabel('Count')
        ax.legend()
        ax.set_title('HITE Index Distribution', fontweight='bold')
    elif 'tidally_locked' in df.columns:
        locked = df['tidally_locked'].dropna()
        n_l = locked.sum(); n_nl = len(locked) - n_l
        ax.pie([n_l, n_nl],
               labels=[f'Tidally Locked\n({int(n_l)})', f'Not Locked\n({int(n_nl)})'],
               colors=[COLORS['hot_zone'], COLORS['cold_zone']],
               autopct='%1.1f%%', startangle=140,
               textprops={'color': '#c9d1d9', 'fontsize': 9})
        ax.set_title('Tidal Locking Status', fontweight='bold')

    fig.suptitle('ExoHabit — Population Analysis Summary',
                 fontsize=18, fontweight='bold', y=1.01, color='#f0f6fc')
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path)
    return fig, axes


def plot_hite_distribution(df, save_path=None):
    """HITE index histogram with habitability thresholds."""
    set_style()
    if 'hite_score' not in df.columns:
        print("No HITE scores in DataFrame.")
        return None, None

    fig, ax = plt.subplots(figsize=(10, 6))
    hs = df['hite_score'].dropna()

    ax.hist(hs, bins=40, color=COLORS['hz_conservative'], alpha=0.8, edgecolor='none')
    for thresh, label, color in [(0.7, 'High habitability', '#fbbf24'),
                                  (0.4, 'Marginal', '#f97316'),
                                  (0.2, 'Low', COLORS['muted'])]:
        ax.axvline(thresh, linestyle='--', color=color, linewidth=1.5, label=label)

    ax.set_xlabel('HITE Score (Barnes et al. 2015)', fontsize=13)
    ax.set_ylabel('Number of Planets', fontsize=13)
    ax.set_title('HITE Index Distribution', fontsize=15, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path)
    return fig, ax


def plot_tidal_locking_map(df, save_path=None):
    """Tidal locking status: period vs stellar mass scatter."""
    set_style()
    mask = df['pl_orbper'].notna() & df['st_mass'].notna() & df['tidally_locked'].notna()
    pdf  = df[mask]
    if len(pdf) == 0:
        print("No tidal locking data available.")
        return None, None

    fig, ax = plt.subplots(figsize=(12, 8))
    locked  = pdf[pdf['tidally_locked'] == True]
    unlocked = pdf[pdf['tidally_locked'] == False]

    ax.scatter(locked['pl_orbper'],   locked['st_mass'],   s=12, alpha=0.5,
               color=COLORS['hot_zone'],  label='Tidally Locked', edgecolors='none')
    ax.scatter(unlocked['pl_orbper'], unlocked['st_mass'], s=12, alpha=0.5,
               color=COLORS['cold_zone'], label='Not Locked',      edgecolors='none')

    ax.set_xscale('log')
    ax.set_xlabel('Orbital Period (days)'); ax.set_ylabel('Stellar Mass (M☉)')
    ax.set_title('Tidal Locking Map', fontweight='bold')
    ax.legend(fontsize=10); ax.grid(True, alpha=0.2)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path)
    return fig, ax


def plot_planet_type_by_stellar_class(df, save_path=None):
    """Grouped bar chart: planet types per stellar class."""
    set_style()
    if 'planet_size_class' not in df.columns or 'solar_class' not in df.columns:
        print("Missing classification columns.")
        return None, None

    fig, ax = plt.subplots(figsize=(12, 7))
    solar_classes = ['sub-solar', 'solar-like', 'super-solar']
    size_classes  = ['terran', 'super_earth', 'sub_neptune',
                     'neptune_like', 'sub_saturn', 'gas_giant']

    data = np.array([
        [(df[df['solar_class'] == sc]['planet_size_class'] == sz).sum()
         for sz in size_classes]
        for sc in solar_classes
    ])

    x = np.arange(len(solar_classes))
    w = 0.12
    for i, sz in enumerate(size_classes):
        offset = (i - len(size_classes)/2 + 0.5) * w
        ax.bar(x + offset, data[:, i], w,
               color=COLORS.get(sz, COLORS['muted']), alpha=0.85,
               label=sz.replace('_', ' ').title())

    ax.set_xticks(x)
    ax.set_xticklabels([s.title() for s in solar_classes])
    ax.set_xlabel('Stellar Classification'); ax.set_ylabel('Number of Planets')
    ax.set_title('Planet Types by Stellar Class', fontweight='bold')
    ax.legend(fontsize=9, loc='upper right'); ax.grid(True, alpha=0.2, axis='y')
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path)
    return fig, ax


def plot_xuv_evolution(T_eff, L_star, age_Gyr_range=None, a_AU=1.0, save_path=None):
    """
    XUV flux evolution at a given orbital distance.

    Parameters
    ----------
    T_eff : float   Stellar T_eff (K)
    L_star : float  Stellar luminosity (L_sun)
    a_AU : float    Orbital distance (AU)
    """
    from .stellar_classifier import StellarClassifier
    set_style()
    sc = StellarClassifier()

    if age_Gyr_range is None:
        age_Gyr_range = np.logspace(-2, 1, 200)  # 0.01 to 10 Gyr

    fluxes = [sc.estimate_xuv_flux(T_eff, L_star, age, a_AU)['flux_XUV_earth_units']
              for age in age_Gyr_range]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.loglog(age_Gyr_range, fluxes, color=COLORS['accent'], linewidth=2)
    ax.axhline(1.0, color=COLORS['terran'], linestyle='--', linewidth=1,
               label='Earth XUV level')
    ax.set_xlabel('Stellar Age (Gyr)'); ax.set_ylabel('XUV Flux (Earth units)')
    ax.set_title(f'XUV Flux Evolution at {a_AU} AU\n'
                 f'(T_eff={T_eff} K, L={L_star} L☉)', fontweight='bold')
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path)
    return fig, ax

def plot_validation_residuals(validation_results, save_path=None):
    """
    Plots the validation residuals for ExoHabit predictions vs NASA data.
    """
    if not validation_results:
        print("No validation results to plot.")
        return None, None
        
    set_style()
    num_metrics = len(validation_results)
    fig, axes = plt.subplots(num_metrics, 1, figsize=(10, 4 * num_metrics))
    if num_metrics == 1:
        axes = [axes]
        
    for ax, (key, res) in zip(axes, validation_results.items()):
        nasa = res['raw_nasa']
        exo = res['raw_exo']
        residuals = res['residuals']
        
        ax.scatter(nasa, residuals, s=15, alpha=0.5, color=COLORS['accent'], edgecolors='none')
        ax.axhline(0, color='white', linestyle='--', linewidth=1.5, alpha=0.7)
        ax.set_xlabel(f"NASA Catalog Value ({res['metric']})")
        ax.set_ylabel("ExoHabit Residual (Predicted - NASA)")
        
        title = f"{res['metric']} Validation\nRMS Error: {res['rms_error']:.3g} | Scatter: N={res['count']}"
        ax.set_title(title, fontweight='bold')
        ax.grid(True, alpha=0.2)
        
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path)
    return fig, axes

def plot_corner_uncertainties(uncertainties_dict, save_path=None):
    """
    Generates a corner plot demonstrating the covariance between Monte Carlo 
    samples of derived planet parameters.
    """
    try:
        import corner
    except ImportError:
        print("Install 'corner' to generate uncertainty corner plots (pip install corner)")
        return None
        
    # We only want to plot the key derived metrics
    keys = ['planet_radius_Rearth', 'semi_major_axis_AU', 'equilibrium_temp_K']
    labels = [r'$R_p \ (R_\oplus)$', r'$a \ (AU)$', r'$T_{eq} \ (K)$']
    
    # Collect samples
    samples_list = []
    for k in keys:
        if k in uncertainties_dict and 'samples' in uncertainties_dict[k]:
            samples_list.append(uncertainties_dict[k]['samples'])
        else:
            print(f"Missing samples for {k}. Cannot generate corner plot.")
            return None
            
    # Stack into shape (N_samples, N_dimensions)
    import numpy as np
    data = np.column_stack(samples_list)
    
    # Generate the corner plot
    fig = corner.corner(
        data, 
        labels=labels, 
        show_titles=True, 
        title_kwargs={"fontsize": 12}, 
        color="black", 
        hist_kwargs={"color": "black", "linewidth": 1.5},
        quantiles=[0.16, 0.5, 0.84],
        plot_contours=True,
        contour_kwargs={"colors": "black", "linewidths": 1.2}
    )
    
    fig.suptitle("Monte Carlo Posterior Distributions", fontsize=14, fontname='Times New Roman', y=1.02)
    
    if save_path:
        fig.savefig(save_path, bbox_inches='tight', facecolor='white')
        
    return fig

def plot_rm_anomaly(t_rv, rv_data, rv_err, rv_sim_model, rm_fit_results, t0, period, target_name, save_path=None):
    """
    Plots the Rossiter-McLaughlin Radial Velocity Anomaly during transit.
    Visually represents the stellar rotation and spin-orbit misalignment 
    (Tidal Locking metrics).
    """
    set_style()
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Plot the raw "archival" RV data during the transit window
    ax.errorbar(t_rv, rv_data, yerr=rv_err, fmt='o', color='k', label='Archival RV Data', alpha=0.6, markersize=5)
    
    # Plot the fitted OTS analytic model
    # Sort for a clean line
    sort_idx = np.argsort(t_rv)
    t_sorted = t_rv[sort_idx]
    rv_sorted = rv_sim_model[sort_idx]
    
    ax.plot(t_sorted, rv_sorted, color='red', linewidth=2.5, label='RM Analytic Fit (OTS)')
    
    # Mark the mid-transit t0
    ax.axvline(x=t0, color='gray', linestyle='--', alpha=0.7, label='Mid-Transit Epoch')
    
    # Annotations for derived physics
    v_sin_i = rm_fit_results['v_sin_i_km_s']
    lam = rm_fit_results['lambda_deg']
    
    status = "Tidally Locked (Aligned)" if lam < 20 else "Super-Rotation/Drag (Misaligned)"
    
    textstr = '\n'.join((
        f"$v \sin i$: {v_sin_i:.2f} km/s",
        f"Spin-Orbit $\lambda$: {lam:.1f}$^\circ$",
        f"Status: {status}"
    ))
    
    props = dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='black')
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=11, fontname='Times New Roman',
            verticalalignment='top', bbox=props)
            
    ax.set_title(f"Rossiter-McLaughlin Effect: {target_name}", fontsize=14, fontname='Times New Roman', fontweight='bold', pad=15)
    ax.set_xlabel("Time (BJD)", fontsize=12, fontname='Times New Roman')
    ax.set_ylabel("Radial Velocity Anomaly (km/s)", fontsize=12, fontname='Times New Roman')
    
    ax.legend(loc='lower right', frameon=True, edgecolor='black', facecolor='white')
    
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        
    return fig
