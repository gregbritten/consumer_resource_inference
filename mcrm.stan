functions {
  // 1. The ODE system: [1:n_sp] are Species, [n_sp+1:n_sp+n_res] are Resources
  vector mcrm_system(real t, vector y, vector theta, 
                     data int n_sp, data int n_res,
                     data matrix C, data vector m, 
                     data vector S_res, data real rho,
                     data vector amp, data vector phase) {
    
    vector[n_sp] N = y[1:n_sp];
    vector[n_res] R = y[n_sp + 1 : n_sp + n_res];
    
    // Unpack parameters to estimate (V and K)
    matrix[n_res, n_sp] V = to_matrix(theta[1 : n_res*n_sp], n_res, n_sp);
    matrix[n_res, n_sp] K = to_matrix(theta[n_res*n_sp + 1 : 2*n_res*n_sp], n_res, n_sp);
    
    // Cyclic Supply
    vector[n_res] S_t;
    for (i in 1:n_res) {
      S_t[i] = S_res[i] * (1 + amp[i] * sin((2 * pi() / 365) * t + phase[i]));
    }
    
    // Michaelis-Menten Uptake
    matrix[n_res, n_sp] uptake;
    for (i in 1:n_res) {
      for (j in 1:n_sp) {
        uptake[i, j] = (V[i, j] * R[i]) / (K[i, j] + R[i]);
      }
    }
    
    // Dynamics
    vector[n_sp] dN;
    for (j in 1:n_sp) {
      dN[j] = N[j] * (dot_product(uptake[, j], C[, j]) - m[j]);
    }
    
    vector[n_res] dR;
    for (i in 1:n_res) {
      dR[i] = rho * (S_t[i] - R[i]) - dot_product(N, uptake[i, ] .* C[i, ]);
    }
    
    return append_row(dN, dR);
  }
}

data {
  int<lower=1> T;             // Number of time points
  int<lower=1> n_sp;          // Number of species
  int<lower=1> n_res;         // Number of resources
  real t0;                    // Initial time
  vector[n_sp + n_res] y0;    // Initial state
  real ts[T];                 // Time points for observations
  vector[n_sp + n_res] y_obs[T]; // Observed Species and Resources
  
  // Known fixed parameters
  matrix[n_res, n_sp] C;      
  vector[n_sp] m;
  vector[n_res] S_res;
  real rho;
  vector[n_res] amp;
  vector[n_res] phase;
}

parameters {
  // Traits to estimate
  vector<lower=0>[n_res * n_sp] V_flat;
  vector<lower=0>[n_res * n_sp] K_flat;
  real<lower=0> sigma;        // Observation error
}

transformed parameters {
  vector[2 * n_res * n_sp] theta = append_row(V_flat, K_flat);
  // Integrate ODE
  vector[n_sp + n_res] y_hat[T] = ode_rk45(mcrm_system, y0, t0, ts, theta, 
                                           n_sp, n_res, C, m, S_res, rho, amp, phase);
}

model {
  // Priors
  V_flat ~ normal(1.5, 0.5);
  K_flat ~ normal(2.0, 1.0);
  sigma ~ cauchy(0, 1);
  
  // Likelihood (assuming log-normal observation error)
  for (t in 1:T) {
    y_obs[t] ~ lognormal(log(y_hat[t]), sigma);
  }
}
