import numpy as np

class RMSolver:
    """
    Rossiter-McLaughlin (RM) Effect Solver.
    Uses analytical models to measure stellar rotation and spin-orbit 
    obliquity (Tidal Locking indicators) from bounded Radial Velocity anomalies.
    """
    
    @staticmethod
    def theoretical_rm_amplitude(v_sin_i, p_ratio, b):
        """
        Calculates the approximate maximum semi-amplitude of the RM anomaly.
        Based on the analytical framework from Cristo et al. (2024).
        """
        # Delta V ≈ v_sin_i * (R_p/R_*)^2 * sqrt(1 - b^2)
        return v_sin_i * (p_ratio**2) * np.sqrt(1.0 - b**2)
        
    @staticmethod
    def ohta_rm_profile(t, t0, period, v_sin_i, lam, p_ratio, a_ratio, b):
        """
        Generates the time-series Radial Velocity anomaly profile 
        using a simplified Ohta-Taruya-Suto (OTS) analytical model.
        
        Parameters:
        lam : float - Spin-orbit angle (obliquity) in radians.
                      0 = aligned, pi = retrograde.
        """
        # Phase of transit
        phase = (t - t0) / period
        phase = phase - np.floor(phase + 0.5)
        
        angular_position = 2.0 * np.pi * phase
        
        # Position of planet on the stellar disk (x, y)
        # x is measured along the projected equator
        # y is measured along the rotation axis
        x_c = a_ratio * np.sin(angular_position)
        y_c = b
        
        # Rotate by spin-orbit angle to get coordinates relative to stellar spin
        x_rot = x_c * np.cos(lam) - y_c * np.sin(lam)
        
        # Determine blocked fraction based on simple boundary limits
        z = np.sqrt(x_c**2 + y_c**2)
        
        # If outside transit, zero anomaly
        anomaly = np.zeros_like(t)
        
        # In-transit mask
        in_transit = z < (1.0 + p_ratio)
        
        if np.any(in_transit):
            # In purely geometric limits (no limb darkening), the RV shift 
            # is scaling directly with the x_rot coordinate.
            # v_anom = v_sin_i * x_rot * (blocked_area / total_area)
            # This is a first-order approximation ideal for fast MCMC fitting
            
            # Use max area approximation for the interior 
            blocked_area_fraction = p_ratio**2
            
            # Simple fade-out for ingress/egress
            edge_damp = np.clip((1.0 + p_ratio - z[in_transit]) / (2.0 * p_ratio), 0.0, 1.0)
            
            anomaly[in_transit] = v_sin_i * x_rot[in_transit] * blocked_area_fraction * edge_damp
            
        return anomaly
        
    def fit_rm_effect(self, t_rv, rv_data, rv_err, mcmc_transit_results, fixed_t0, fixed_period):
        """
        Given RV data during transit and transit parameters from Photometric MCMC,
        optimizes for v_sin_i and lambda using Scipy curve_fit.
        """
        from scipy.optimize import curve_fit
        
        p = mcmc_transit_results['p_ratio']['median']
        a = mcmc_transit_results['a_ratio']['median']
        b = mcmc_transit_results['b']['median']
        
        def objective(t, v_sin_i, lam):
            return self.ohta_rm_profile(t, fixed_t0, fixed_period, v_sin_i, lam, p, a, b)
            
        # Initial guess: 5 km/s rotation, aligned orbit (0 rad)
        p0 = [5.0, 0.0]
        # Bounds: v_sin_i > 0, lambda between -pi and pi
        bounds = ([0.0, -np.pi], [100.0, np.pi])
        
        try:
            popt, pcov = curve_fit(objective, t_rv, rv_data, p0=p0, sigma=rv_err, bounds=bounds)
            errs = np.sqrt(np.diag(pcov))
            
            # Evaluate super-rotation / drag asymmetry
            # If orbit is highly inclined/misaligned or the amplitude doesn't match predictions,
            # atmospheric drag is interfering with the kinematic measurement.
            theoretical_max = self.theoretical_rm_amplitude(popt[0], p, b)
            
            results = {
                'v_sin_i_km_s': popt[0],
                'v_sin_i_err': errs[0],
                'lambda_rad': popt[1],
                'lambda_deg': np.degrees(popt[1]),
                'lambda_err_deg': np.degrees(errs[1]),
                'theoretical_max_amplitude': theoretical_max
            }
            return results
        except Exception as e:
            print(f"Failed to fit RM effect: {e}")
            return None
