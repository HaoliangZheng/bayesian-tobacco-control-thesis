library(MASS)
library(tidyverse)
library(TruncatedNormal)
library(truncnorm)
library(mvtnorm)
library(extraDistr)
library(cmdstanr)
options(mc.cores = parallel::detectCores())

select <- dplyr::select

source("./chapter-03/model_gibbs_sampler.R")

###################### 1. helper functions ######################

prob_30 <- rep(NA, 30)
for(i in 1:30){
  prob_30[i] <- phyper(0, i, 30 - i, 4, lower.tail = FALSE)
}

prob_31 <- rep(NA, 31)
for(i in 1:31){
  prob_31[i] <- phyper(0, i-1, 31 - i, 4, lower.tail = FALSE)
}

###################### 2. simulated data ######################

set.seed(1)

n.obs <- 3500
p1 <- 5
p2 <- 5
J <- 2
k <- 12

p1.truth1 <- 0.6
p1.truth2 <- 0.4

beta1 <- c(-2, rnorm(p1))
beta2 <- c(-3, rnorm(p2))
b_true <- c(beta1, beta2)

x1 <- cbind(1, matrix(rnorm(n.obs * p1, 0, 2), n.obs, p1))
x2 <- cbind(1, matrix(rnorm(n.obs * p2, 0, 2), n.obs, p2))

z <- cbind(x1 %*% beta1, x2 %*% beta2) + mvrnorm(n.obs, mu = c(0,0),
                                                 Sigma = matrix(c(1, 0.8, 0.8, 1), ncol = 2)
)
z1 <- z[,1]
z2 <- z[,2]
y1 <- as.numeric(z1 > 0)
y2 <- as.numeric(z2 > 0)
y <- cbind(y1, y2)

y1.obs <- y1
y1.obs[y1.obs == 1] <- rbinom(sum(y1), 1, p1.truth1)

y2.obs <- y2
y2.obs[y2.obs == 1] <- rbinom(sum(y2), 1, p1.truth2)

# D
p2.truth1 <- 0.85
p2.truth2 <- 0.7

## get D1

d1 <- rep(NA, n.obs)
d1[y1 == 1] <- rbbinom(n = sum(y1), size = 30, alpha = 0.3, beta = 0.5)

d1.obs <- d1
truth_ind_1 <- rbinom(length(which(d1 != 0)), size = 1, p2.truth1)
d1.obs[which(d1 != 0)[truth_ind_1 == 0]] <- 0
d1.obs[y1.obs == 0] <- NA

## get D2

d2 <- rep(NA, n.obs)
d2[y2 == 1] <- rbbinom(n = sum(y2), size = 30, alpha = 0.15, beta = 0.25)

d2.obs <- d2
truth_ind_2 <- rbinom(length(which(d2 != 0)), size = 1, p2.truth2)
d2.obs[which(d2 != 0)[truth_ind_2 == 0]] <- 0
d2.obs[y2.obs == 0] <- NA

## get Cotinine

Cotinine <- rep(NA, n.obs)

p_sens1 <- 0.93
p_sens2 <- 0.88
p_spec <- 0.95

d1_noNA <- d1
d1_noNA[is.na(d1_noNA)] <- 0

d2_noNA <- d2
d2_noNA[is.na(d2_noNA)] <- 0

C_t1 <- (d1_noNA == 0) & (d2_noNA == 0)
C_t2 <- (d1_noNA > 0) & (d2_noNA == 0)
C_t3 <- (d1_noNA == 0) & (d2_noNA > 0)
C_t4 <- (d1_noNA > 0) & (d2_noNA > 0)

prob_30_t2 <- prob_30[d1_noNA[C_t2]] * p_sens1 + (1 - prob_30[d1_noNA[C_t2]]) * (1 - p_spec)
prob_30_t3 <- prob_30[d2_noNA[C_t3]] * p_sens2 + (1 - prob_30[d2_noNA[C_t3]]) * (1 - p_spec)

prob_30_t4_1 <- prob_30[d1_noNA[C_t4]] * prob_30[d2_noNA[C_t4]]
prob_30_t4_2 <- prob_30[d1_noNA[C_t4]] - prob_30_t4_1
prob_30_t4_3 <- prob_30[d2_noNA[C_t4]] - prob_30_t4_1
prob_30_t4_4 <- (1-prob_30[d1_noNA[C_t4]]) * (1-prob_30[d2_noNA[C_t4]])

prob_30_t4 <- prob_30_t4_1 * max(p_sens1, p_sens2) + prob_30_t4_2 * p_sens1 +
  prob_30_t4_3 * p_sens2 + prob_30_t4_4 * (1 - p_spec)

Cotinine[C_t1] <- rbinom(sum(C_t1), 1, 1 - p_spec)
Cotinine[C_t2] <- rbinom(sum(C_t2), 1, prob_30_t2)
Cotinine[C_t3] <- rbinom(sum(C_t3), 1, prob_30_t3)
Cotinine[C_t4] <- rbinom(sum(C_t4), 1, prob_30_t4)

## missing Cotinine

Cotinine.obs <- Cotinine

Cotinine.obs[(x1[,5] < 0) & (x2[,5] < 0)] <- NA

## all data

y.obs <- cbind(y1.obs, y2.obs, d1.obs, d2.obs, Cotinine.obs)

d1.obs_nona <- d1.obs
d1.obs_nona[is.na(d1.obs_nona)] <- 0

d2.obs_nona <- d2.obs
d2.obs_nona[is.na(d2.obs_nona)] <- 0

Cotinine.obs_nona <- Cotinine.obs
Cotinine.obs_nona[is.na(Cotinine.obs_nona)] <- 0


#############################################################################
############################# Models & Samplers #############################
#############################################################################

###################### 3. Gibbs sampler ######################

sim_Gibbs <- mod_Gibbs_sampler(y.obs = y.obs, x1 = x1, x2 = x2, rho = 0.5, nsamp = 15000)


###################### 4. Stan ######################

mod <- cmdstan_model("./chapter-03/model_stan_sampler.stan")

stan_data <- list(
  N = n.obs,
  P1 = p1+1,
  P2 = p2+1,
  X1 = x1,
  X2 = x2,
  Y = cbind(y1.obs, y2.obs),
  D = cbind(d1.obs_nona, d2.obs_nona),
  C_ind = as.numeric(!is.na(Cotinine.obs)),
  Cotinine = Cotinine.obs_nona,
  prob_31 = prob_31
)

sim_stan <- mod$sample(
  data = stan_data,
  seed = 123,
  chains = 10,
  parallel_chains = 10,
  iter_warmup = 3000,
  iter_sampling = 2000,
  refresh = 10,
  output_dir = "real_cmdstanr"
)


#
print(fit, max_rows = 50)


###################### 5. Univariate Probit ######################

#
probit_m1 <- glm(
  formula = y1.obs ~ . -1,
  family = binomial(link = "probit"),
  data = as.data.frame(cbind(y1.obs, x1))
)

pm1_sum <- summary(probit_m1)

#
probit_m2 <- glm(
  formula = y2.obs ~ . -1,
  family = binomial(link = "probit"),
  data = as.data.frame(cbind(y2.obs, x2))
)

pm2_sum <- summary(probit_m2)
