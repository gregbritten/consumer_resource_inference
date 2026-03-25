library(MASS) # Required for multivariate normal sampling

# 1. Forward Model: Consumer-Resource (Lotka-Volterra)
# theta[1] = Resource growth rate
# theta[2] = Consumer attack/consumption rate
forward_model <- function(theta) {
  # Initial states: R (Resource), C (Consumer)
  R <- 10.0; C <- 5.0
  dt <- 0.05
  steps <- 40 # Time steps to simulate
  
  for(i in 1:steps) {
    # dR/dt = gR - cRC
    # dC/dt = e*cRC - dC (using fixed efficiency 0.1 and death rate 0.2)
    dR <- (theta[1] * R - theta[2] * R * C) * dt
    dC <- (0.1 * theta[2] * R * C - 0.2 * C) * dt
    R <- R + dR
    C <- C + dC
  }
  return(c(R, C)) # Returns final abundances as "observations"
}

# 2. Simulate "True" Data
set.seed(123)
true_theta <- c(1.1, 0.15)
y_obs      <- forward_model(true_theta) + rnorm(2, mean = 0, sd = 0.05)
Gamma      <- diag(0.01, 2) # Observation noise covariance

# 3. EKI Setup
J       <- 40  # Ensemble size
N_iter  <- 10  # Number of EKI iterations
# Initial prior ensemble
ensemble      <- array(NA,dim=c(J,2,N_iter+1))
ensemble[,,1] <- mvrnorm(J, mu = c(1.0, 0.1), Sigma = diag(0.05, 2))

# 4. EKI Iteration Loop
for (n in 1:(N_iter)) {
  # Run forward model for each ensemble member
  G <- t(apply(ensemble[,,n], 1, forward_model))
  
  # Calculate Means
  theta_bar <- colMeans(ensemble[,,n])
  G_bar     <- colMeans(G)
  
  # Calculate Empirical Covariances
  C_theta_G <- matrix(0, 2, 2)
  C_G_G     <- matrix(0, 2, 2)
  
  for (j in 1:J) {
    diff_theta <- ensemble[j,,n] - theta_bar
    diff_G     <- G[j, ] - G_bar
    C_theta_G  <- C_theta_G + outer(diff_theta, diff_G)
    C_G_G      <- C_G_G + outer(diff_G, diff_G)
  }
  C_theta_G <- C_theta_G / (J - 1)
  C_G_G     <- C_G_G / (J - 1)
  
  # Calculate Kalman Gain
  gain <- C_theta_G %*% solve(C_G_G + Gamma)
  
  # Update Ensemble members
  for (j in 1:J) {
    # Standard EKI update formula
    ensemble[j,,n+1] <- ensemble[j,,n] + as.vector(gain %*% (y_obs - G[j, ]))
  }
}

# 5. Output Results
cat("True Parameters: ", true_theta, "\n")
cat("Estimated Parameters (Ensemble Mean): ", colMeans(ensemble), "\n")
cat("\nPosterior Parameter Covariance:\n")
print(cov(ensemble))
