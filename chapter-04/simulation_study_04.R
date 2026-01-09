library(tidyverse)
library(bayesplot)
library(MASS)
library(posterior)
library(cmdstanr)
options(mc.cores = parallel::detectCores())

select <- dplyr::select

######################## 1. Data generating process ########################

set.seed(2025)
N <- 5000  # sample size
rho <- 0.8 # correlation

intercept <- rep(1, N)
age       <- rnorm(N, 0, 1)
gender    <- rbinom(N, 1, 0.48) # Male ~ 48%
ethnicity <- rbinom(N, 1, 0.15) # Malay ~ 15%
education <- rbinom(N, 1, 0.40) # Tertiary ~ 40%
income    <- rbinom(N, 1, 0.35) # High Income ~ 35%

X <- cbind(intercept, age, gender, ethnicity, education, income)
P1 <- 6
P2 <- 6

# Beta1: Smoking (True)
# Age+, Gender+, Malay+, Edu-, Income-
beta1 <- c(-1,  0.2,  0.5,  0.6, -0.3, -0.2) 

# Beta2: Ever Vaping (Latent/True)
# Age-, Gender+, Malay+, Edu-, Income-
beta2 <- c(-1.5, -0.5,  0.6,  0.5, -0.2, -0.1)

# Gamma2: Current Vaping (Conditional on Ever)
# Age-, Gender+, Malay+, Edu-, Income-
gamma2 <- c(-0.4, -0.3,  0.4,  0.4, -0.3, -0.2)

# Reporting Rates - Misclassification
p_ever_true <- 0.60 
p_curr_true <- 0.35

# Latent Variables
# Bivariate Normal Errors for Smoking (Y1) and Ever Vaping (Y2)
Sigma <- matrix(c(1, rho, rho, 1), 2, 2)
errors <- mvrnorm(N, mu = c(0, 0), Sigma = Sigma)

# Linear Predictors
U1 <- X %*% beta1 + errors[, 1]
U2 <- X %*% beta2 + errors[, 2]

# True Status (Binary)
Y1_true <- as.integer(U1 > 0) 
Y2_true <- as.integer(U2 > 0)

# True Current Vaping (D2)
prob_curr <- pnorm(X %*% gamma2)
D2_true <- rep(0, N)
for(i in 1:N) {
  if(Y2_true[i] == 1) {
    D2_true[i] <- rbinom(1, 1, prob_curr[i])
  }
}

# Reported Data
Y1_rep <- Y1_true

Y2_rep <- rep(0, N)
C2_rep <- rep(0, N)

for(i in 1:N) {
  # Ever Vaping Reporting
  if(Y2_true[i] == 1) {
    Y2_rep[i] <- rbinom(1, 1, p_ever_true)
  } else {
    Y2_rep[i] <- 0
  }
  
  # Current Vaping Reporting
  if(Y2_rep[i] == 1) {
    if(D2_true[i] == 1) {
      C2_rep[i] <- rbinom(1, 1, p_curr_true)
    } else {
      C2_rep[i] <- 0
    }
  } else {
    C2_rep[i] <- 0
  }
}

# N_friends (Beta-Binomial)
params_friends <- list(
  never   = c(alpha = 0.1, beta = 2.5), 
  former  = c(alpha = 0.4, beta = 2.0), 
  current = c(alpha = 0.8, beta = 0.8)  
)

N_friends <- rep(0, N)
for(i in 1:N) {
  if(Y2_true[i] == 0) {
    pars <- params_friends$never
  } else if(Y2_true[i] == 1 && D2_true[i] == 0) {
    pars <- params_friends$former
  } else {
    pars <- params_friends$current
  }
  
  p_val <- rbeta(1, pars["alpha"], pars["beta"])
  N_friends[i] <- rbinom(1, 5, p_val)
}

# Stan Input
stan_data <- list(
  N = N,
  P1 = 6,
  P2 = 6,
  Y = cbind(Y1_rep, Y2_rep),
  C2 = as.array(C2_rep),
  X1 = X, # Smoking Covariates
  X2 = X, # Vaping Covariates
  N_friends = as.array(N_friends)
)

# --- check ---
cat("Correlation set to:", rho, "\n")
cat("Parameters P1 =", P1, ", P2 =", P2, "\n\n")

cat("True Smoking Prevalence:", mean(Y1_true), "\n")

cat("True Ever Vaping Prev:  ", mean(Y2_true), "\n")
cat("Reported Ever Vaping Prev:  ", mean(Y2_rep), "\n")

cat("True Current Vaping Prev:", mean(D2_true), "\n")

cat("\nReported Current Vaping:", mean(C2_rep), 
    "(Expect much lower due to", p_curr_true, "reporting rate)\n")

cat("\nSample Data (First 5 rows of X):\n")
print(head(X, 5))


######################## 2. full model ########################

mod_full <- cmdstan_model("./chapter-04/model_friend_full.stan")

fit <- mod_full$sample(
  data = stan_data,
  seed = 11,
  chains = 8,
  parallel_chains = 8,
  iter_warmup = 3000,
  iter_sampling = 2000,
  refresh = 10,
  init = 0.1
)

print(fit, max_rows = 20, digits = 3)


######################## 3. baseline model ########################

mod_baseline <- cmdstan_model("./chapter-04/model_friend_baseline.stan")

fit <- mod_baseline$sample(
  data = stan_data,
  seed = 11,
  chains = 8,
  parallel_chains = 8,
  iter_warmup = 3000,
  iter_sampling = 2000,
  refresh = 10,
  init = 0.1
)

print(fit, max_rows = 20, digits = 3)
