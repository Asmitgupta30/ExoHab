import numpy as np
import emcee
import scipy.optimize as op

class MCMCFitter:
    """
    Handles Marco Chain Monte Carlo (MCMC) fitting for raw transit light curves.
    Extracts physically robust derivations for R_p/R_*, a/R_*, and Impact Parameter (b).
    """
    
    def __init__(self):
        self.nwalkers = 32
        self.iterations = 2000
    
    @staticmethod
    def geometric_transit_model(t, p_ratio, a_ratio, b, t0, period):
        """
        Pure Python uniform disk transit model. 
        Calculates flux drop based on circle-circle intersection geometry
        to avoid requiring C-bound libraries like `batman` on Windows.
        
        Parameters:
        p_ratio : float - Planet/Star radius ratio (R_p / R_*)
        a_ratio : float - Scaled semi-major axis (a / R_*)
        b       : float - Impact parameter
        t0      : float - Reference epoch of mid-transit
        period  : float - Orbital period (days)
        """
        # Calculate true anomaly / phase angle
        phase = (t - t0) / period
        phase = phase - np.floor(phase + 0.5) # clamp between -0.5 and 0.5
        
        # Calculate projected distance (z) between star center and planet center
        # Assuming circular orbit: z = sqrt( b^2 + (a_ratio * sin(2*pi*phase))^2 )
        angular_position = 2.0 * np.pi * phase
        z = np.sqrt(b**2 + (a_ratio * np.sin(angular_position))**2)
        
        flux = np.ones_like(t)
        
        p = p_ratio
        
        # Condition 1: Planet is completely outside the star disk
        out_mask = z >= (1.0 + p)
        # Condition 2: Planet is completely inside the star disk
        in_mask = z <= (1.0 - p)
        # Condition 3: Ingress/Egress (Partial overlap)
        edge_mask = ~(out_mask | in_mask)
        
        # Calculate flux for completely inside
        flux[in_mask] = 1.0 - p**2
        
        # Calculate flux for partial overlap using geometric intersection of two circles
        if np.any(edge_mask):
            z_edge = z[edge_mask]
            
            # Avoid division by zero warnings
            z_safe = np.where(z_edge == 0, 1e-10, z_edge)
            
            d1 = (1.0 - p**2 + z_safe**2) / (2.0 * z_safe)
            d2 = (p**2 - 1.0 + z_safe**2) / (2.0 * z_safe)
            
            # Ensure valid arccos domain
            d1 = np.clip(d1, -1.0, 1.0)
            d2_clip = np.clip(d2/p, -1.0, 1.0)
            
            term1 = np.arccos(d1) - d1 * np.sqrt(1.0 - d1**2)
            term2 = (p**2) * np.arccos(d2_clip) - d2 * np.sqrt(p**2 - d2**2)
            
            area = (term1 + term2) / np.pi
            flux[edge_mask] = 1.0 - area
            
        return flux

    def log_likelihood(self, theta, t, flux, flux_err, fixed_params):
        """Log-likelihood comparing the geometric model to raw data."""
        p_ratio, a_ratio, b = theta
        t0, period = fixed_params
        
        model = self.geometric_transit_model(t, p_ratio, a_ratio, b, t0, period)
        sigma2 = flux_err**2
        return -0.5 * np.sum((flux - model)**2 / sigma2 + np.log(sigma2))

    def log_prior(self, theta):
        """Priors to prevent walkers from guessing physically impossible geometries."""
        p_ratio, a_ratio, b = theta
        
        # Ensure positive physical ratios and physically bounded impact
        # a/R_* must be > 1 (planet is outside the star)
        # p_ratio is usually between 0.001 and 0.5
        # b must be < 1.0 + p_ratio to transit at all
        if 0.0 < p_ratio < 0.5 and 1.0 < a_ratio < 200.0 and 0.0 <= b < (1.0 + p_ratio):
            return 0.0
        return -np.inf

    def log_probability(self, theta, t, flux, flux_err, fixed_params):
        """Total probability."""
        lp = self.log_prior(theta)
        if not np.isfinite(lp):
            return -np.inf
        return lp + self.log_likelihood(theta, t, flux, flux_err, fixed_params)

    def run_mcmc(self, time, flux, flux_err, guess_p, guess_a, guess_b, t0, period):
        """
        Deploy emcee to fit the transit data.
        Returns the samples and the best fit values.
        """
        print(f"\n[MCMC Fitter] Initializing {self.nwalkers} Walkers...")
        
        # Setup initial scattered guesses around the prior estimates
        initial = np.array([guess_p, guess_a, guess_b])
        pos = initial + 1e-4 * np.random.randn(self.nwalkers, 3)
        
        nwalkers, ndim = pos.shape
        fixed_params = (t0, period)
        
        sampler = emcee.EnsembleSampler(
            nwalkers, ndim, self.log_probability, 
            args=(time, flux, flux_err, fixed_params)
        )
        
        print(f"[MCMC Fitter] Running {self.iterations} iterations to find posteriors. Please wait...")
        sampler.run_mcmc(pos, self.iterations, progress=True)
        
        # Discard the first 500 steps as 'burn-in' (the time it takes walkers to find the valley)
        flat_samples = sampler.get_chain(discard=500, thin=15, flat=True)
        
        # Calculate 16th, 50th (median), and 84th percentiles for all params
        results = {}
        labels = ['p_ratio', 'a_ratio', 'b']
        for i, name in enumerate(labels):
            mcmc_res = np.percentile(flat_samples[:, i], [16, 50, 84])
            q_m = mcmc_res[1] - mcmc_res[0]
            q_p = mcmc_res[2] - mcmc_res[1]
            results[name] = {
                'median': mcmc_res[1],
                'lower_err': q_m,
                'upper_err': q_p,
                'samples': flat_samples[:, i]
            }
            
        print("[MCMC Fitter] Convergence Reached.")
        return results, flat_samples
