################################# load packages #################################

library(MASS)
library(tidyverse)
select <- dplyr::select
library(TruncatedNormal)
library(truncnorm)
library(mvtnorm)
library(extraDistr)

##################################### model #####################################

mod_Gibbs_sampler <- function(y.obs, x1, x2, b = NULL, rho = 0,
                              p1.truth = c(0.5, 0.5), p2.truth = c(0.5, 0.5),
                              shapes1 = c(1, 1), shapes2 = c(1, 1),
                              MH_rho_sd = 0.01, MH_bp_sd = 0.23, MH_pc_sd = 0.013,
                              nsamp=5000, thin=1, burn=0, print.process = TRUE){
  
  J <- 2
  n <- dim(y.obs)[1]
  k1 <- ncol(x1)
  k2 <- ncol(x2)
  k <- k1 + k2
  x_design <- array(dim = c(J, k, n))
  for(i in 1:n){
    x_design[,,i] <- rbind(c(x1[i,], rep(0, k2)),
                           c(rep(0, k1), x2[i,]))
  }
  
  y1.obs <- y.obs[,1]
  y2.obs <- y.obs[,2]
  d1.obs <- y.obs[,3]
  d2.obs <- y.obs[,4]
  Cotinine.obs <- y.obs[,5]
  
  Cotinine_mis_ind <- which(is.na(Cotinine.obs))
  Cotinine <- Cotinine.obs
  Cotinine[Cotinine_mis_ind] <- 0
  
  d1.obs_0_ind <- which(d1.obs == 0)
  d1.obs_na_ind <- which(is.na(d1.obs))
  d1 <- d1.obs
  d1[d1.obs_na_ind] <- 0
  
  d2.obs_0_ind <- which(d2.obs == 0)
  d2.obs_na_ind <- which(is.na(d2.obs))
  d2 <- d2.obs
  d2[d2.obs_na_ind] <- 0
  
  p1.truth1 <- p1.truth[1]
  p1.truth2 <- p1.truth[2]
  p2.truth1 <- p2.truth[1]
  p2.truth2 <- p2.truth[2]
  
  p_sens1 <- 0.9
  p_sens2 <- 0.9
  p_spec <- 0.9
  
  shapes1_log <- log(shapes1)
  shapes2_log <- log(shapes2)
  
  Sigma <- matrix(c(1, rho, rho, 1), nrow = 2)
  if(is.null(b)) b <- rep(0, k)
  
  z <- matrix(nrow = n, ncol = 2)
  
  B_0 <- diag(rep(1, k))
  
  ## FIX: correct indexing for pb1 / pb2 initialisation
  pb1 <- dbbinom(0:30, 30, alpha = shapes1[1], beta = shapes1[2])
  pb2 <- dbbinom(0:30, 30, alpha = shapes2[1], beta = shapes2[2])
  
  prob_31 <- rep(NA, 31)
  for(i in 1:31){
    prob_31[i] <- phyper(0, i-1, 31 - i, 4, lower.tail = FALSE)
  }
  
  y.store <- array(NA, dim=c(n, 2, nsamp))
  b.store <- matrix(NA, k, nsamp)
  rho.store <- rep(NA, nsamp)
  p1.truth.store <- matrix(NA, 2, nsamp)
  p2.truth.store <- matrix(NA, 2, nsamp)
  acpt.store <- matrix(NA, 4, nsamp)
  d1.store <- matrix(NA, n, nsamp)
  d2.store <- matrix(NA, n, nsamp)
  shapes1.store <- matrix(NA, 2, nsamp)
  shapes2.store <- matrix(NA, 2, nsamp)
  prob_c.store <- matrix(NA, 3, nsamp)
  Cotinine.store <- matrix(NA, n, nsamp)
  count.store <- 0
  
  ######################## Gibbs ##############################
  
  time.stamp.0 <- proc.time()
  for(iter in -(burn-1):(nsamp*thin)){
    
    # 1. Pre-computations (Expectations over Prior for Collapsed Logic)
    E_h1_prior     <- sum(prob_31 * pb1)
    E_not_h1_prior <- sum((1 - prob_31) * pb1)
    E_h2_prior     <- sum(prob_31 * pb2)
    E_not_h2_prior <- sum((1 - prob_31) * pb2)
    E_h_0     <- 0
    E_not_h_0 <- 1
    
    # 2. Pre-compute Likelihood Matrix (31x31) for update D
    h_grid <- prob_31 
    not_h_grid <- 1 - prob_31
    mat_h1 <- matrix(h_grid, nrow=31, ncol=31) 
    mat_not_h1 <- matrix(not_h_grid, nrow=31, ncol=31)
    mat_h2 <- t(mat_h1)
    mat_not_h2 <- t(mat_not_h1)
    
    L_mat_pos <- (mat_not_h1 * mat_not_h2 * (1 - p_spec)) +
      (mat_h1     * mat_not_h2 * p_sens1) +
      (mat_not_h1 * mat_h2     * p_sens2) +
      (mat_h1     * mat_h2     * max(p_sens1, p_sens2))
    
    ## update z
    z_mean <- t(apply(x_design, 3, function(x) x %*% b))
    
    for(i in 1:n){
      
      # Assign Expectations: Fixed (Observed) or Prior (Collapsed)
      # For D1 (Smoking)
      if(!is.na(d1.obs[i]) && d1.obs[i] > 0){
        E_h1_i     <- prob_31[d1.obs[i] + 1]
        E_not_h1_i <- 1 - E_h1_i
      } else {
        E_h1_i     <- E_h1_prior
        E_not_h1_i <- E_not_h1_prior
      }
      
      # For D2 (Vaping)
      if(!is.na(d2.obs[i]) && d2.obs[i] > 0){
        E_h2_i     <- prob_31[d2.obs[i] + 1]
        E_not_h2_i <- 1 - E_h2_i
      } else {
        E_h2_i     <- E_h2_prior
        E_not_h2_i <- E_not_h2_prior
      }
      
      if(y1.obs[i] == 1 & y2.obs[i] == 1){
        z[i,] <- rtmvnorm(1, mu = z_mean[i,], sigma = Sigma, lb = c(0,0))
      } else {
        
        prob_a12 <- pnorm(0, mean = z_mean[i,2], sd = 1, lower.tail = FALSE)
        prob_a14 <- pnorm(0, mean = z_mean[i,1], sd = 1, lower.tail = FALSE)
        prob_a23 <- pnorm(0, mean = z_mean[i,1], sd = 1, lower.tail = TRUE)
        prob_a34 <- pnorm(0, mean = z_mean[i,2], sd = 1, lower.tail = TRUE)
        
        if( (prob_a12 != 1) & (prob_a14 != 1) ){
          prob_a1 <- mvtnorm::pmvnorm(lower = c(0,0), mean = z_mean[i,], sigma = Sigma, keepAttr = FALSE)
          prob_a4 <- prob_a14 - prob_a1
          prob_a2 <- prob_a12 - prob_a1
          prob_a3 <- 1 - prob_a1 - prob_a2 - prob_a4
        } else if( (prob_a23 != 1) & (prob_a34 != 1) ){
          prob_a3 <- mvtnorm::pmvnorm(upper = c(0,0), mean = z_mean[i,], sigma = Sigma, keepAttr = FALSE)
          prob_a4 <- prob_a34 - prob_a3
          prob_a2 <- prob_a23 - prob_a3
          prob_a1 <- 1 - prob_a2 - prob_a3 - prob_a4
        } else if( (prob_a12 != 1) & (prob_a23 != 1) ){
          prob_a2 <- mvtnorm::pmvnorm(lower = c(-Inf,0), upper = c(0, Inf), mean = z_mean[i,], sigma = Sigma, keepAttr = FALSE)
          prob_a1 <- prob_a12 - prob_a2
          prob_a3 <- prob_a23 - prob_a2
          prob_a4 <- 1 - prob_a1 - prob_a2 - prob_a3
        } else {
          prob_a4 <- mvtnorm::pmvnorm(lower = c(0, -Inf), upper = c(Inf, 0), mean = z_mean[i,], sigma = Sigma, keepAttr = FALSE)
          prob_a1 <- prob_a14 - prob_a4
          prob_a3 <- prob_a34 - prob_a4
          prob_a2 <- 1 - prob_a1 - prob_a3 - prob_a4
        }
        
        # Clamp probs to 0
        prob_a1 <- max(0, prob_a1); prob_a2 <- max(0, prob_a2)
        prob_a3 <- max(0, prob_a3); prob_a4 <- max(0, prob_a4)
        
        if(y1.obs[i] == 1 & y2.obs[i] == 0){
          prob_C_pos_below0 <- E_not_h1_i * E_not_h_0 * (1 - p_spec) + E_h1_i * E_not_h_0 * p_sens1
          prob_C_pos_above0 <- E_not_h1_i * E_not_h2_i * (1 - p_spec) + E_h1_i * E_not_h2_i * p_sens1 +
            E_not_h1_i * E_h2_i * p_sens2 + E_h1_i * E_h2_i * max(p_sens1, p_sens2)
          
          prob_C_below0 <- (Cotinine[i] == 1) * prob_C_pos_below0 + (Cotinine[i] == 0) * (1 - prob_C_pos_below0)
          prob_C_above0 <- (Cotinine[i] == 1) * prob_C_pos_above0 + (Cotinine[i] == 0) * (1 - prob_C_pos_above0)
          
          prob_below0 <- prob_a4 * prob_C_below0
          prob_above0 <- (1 - p1.truth2) * prob_a1 * prob_C_above0
          
          ## SAFETY: guard against zero denominator
          denom <- prob_above0 + prob_below0
          if(denom <= 0){
            prob_mix <- 0.5
          } else {
            prob_mix <- prob_above0 / denom
          }
          prob_mix <- min(max(prob_mix, 0), 1)
          
          selet_a <- rbinom(1, 1, prob_mix)
          if(selet_a == 1){
            z[i,] <- rtmvnorm(1, mu = z_mean[i,], sigma = Sigma, lb = c(0,0))
          } else {
            z[i,] <- rtmvnorm(1, mu = z_mean[i,], sigma = Sigma, lb = c(0,-Inf), ub = c(Inf, 0))
          }
        }
        
        if(y1.obs[i] == 0 & y2.obs[i] == 1){
          prob_C_pos_below0 <- E_not_h_0 * E_not_h2_i * (1 - p_spec) + E_not_h_0 * E_h2_i * p_sens2
          prob_C_pos_above0 <- E_not_h1_i * E_not_h2_i * (1 - p_spec) + E_h1_i * E_not_h2_i * p_sens1 +
            E_not_h1_i * E_h2_i * p_sens2 + E_h1_i * E_h2_i * max(p_sens1, p_sens2)
          
          prob_C_below0 <- (Cotinine[i] == 1) * prob_C_pos_below0 + (Cotinine[i] == 0) * (1 - prob_C_pos_below0)
          prob_C_above0 <- (Cotinine[i] == 1) * prob_C_pos_above0 + (Cotinine[i] == 0) * (1 - prob_C_pos_above0)
          
          prob_below0 <- prob_a2 * prob_C_below0
          prob_above0 <- (1 - p1.truth1) * prob_a1 * prob_C_above0
          
          ## SAFETY: guard against zero denominator
          denom <- prob_above0 + prob_below0
          if(denom <= 0){
            prob_mix <- 0.5
          } else {
            prob_mix <- prob_above0 / denom
          }
          prob_mix <- min(max(prob_mix, 0), 1)
          
          selet_a <- rbinom(1, 1, prob_mix)
          if(selet_a == 1){
            z[i,] <- rtmvnorm(1, mu = z_mean[i,], sigma = Sigma, lb = c(0,0))
          } else {
            z[i,] <- rtmvnorm(1, mu = z_mean[i,], sigma = Sigma, lb = c(-Inf, 0), ub = c(0, Inf))
          }
        }
        
        if(y1.obs[i] == 0 & y2.obs[i] == 0){
          prob_C_pos_1 <- 1 - p_spec
          prob_C_pos_2 <- E_h1_i * E_not_h_0 * p_sens1 + E_not_h1_i * E_not_h_0 * (1 - p_spec)
          prob_C_pos_3 <- E_not_h_0 * E_h2_i * p_sens2 + E_not_h_0 * E_not_h2_i * (1 - p_spec)
          prob_C_pos_4 <- E_not_h1_i * E_not_h2_i * (1 - p_spec) + E_h1_i * E_not_h2_i * p_sens1 +
            E_not_h1_i * E_h2_i * p_sens2 + E_h1_i * E_h2_i * max(p_sens1, p_sens2)
          
          prob3_1 <- (Cotinine[i] == 1) * prob_C_pos_1 + (Cotinine[i] == 0) * (1 - prob_C_pos_1)
          prob3_2 <- (Cotinine[i] == 1) * prob_C_pos_2 + (Cotinine[i] == 0) * (1 - prob_C_pos_2)
          prob3_3 <- (Cotinine[i] == 1) * prob_C_pos_3 + (Cotinine[i] == 0) * (1 - prob_C_pos_3)
          prob3_4 <- (Cotinine[i] == 1) * prob_C_pos_4 + (Cotinine[i] == 0) * (1 - prob_C_pos_4)
          
          prob_1 <- prob_a3 * prob3_1
          prob_2 <- (1 - p1.truth1) * prob_a4 * prob3_2
          prob_3 <- (1 - p1.truth2) * prob_a2 * prob3_3
          prob_4 <- (1 - p1.truth1) * (1 - p1.truth2) * prob_a1 * prob3_4
          
          ## SAFETY: normalise and guard against all-zero vector
          prob_vec <- c(prob_1, prob_2, prob_3, prob_4)
          sum_prob <- sum(prob_vec)
          if(sum_prob <= 0){
            prob_vec <- rep(0.25, 4)
          } else {
            prob_vec <- prob_vec / sum_prob
          }
          
          select_a <- rmultinom(1, 1, prob_vec)
          if(select_a[1,1] == 1) z[i,] <- rtmvnorm(1, mu = z_mean[i,], sigma = Sigma, ub = c(0,0))
          if(select_a[2,1] == 1) z[i,] <- rtmvnorm(1, mu = z_mean[i,], sigma = Sigma, lb = c(0,-Inf), ub = c(Inf, 0))
          if(select_a[3,1] == 1) z[i,] <- rtmvnorm(1, mu = z_mean[i,], sigma = Sigma, lb = c(-Inf, 0), ub = c(0, Inf))
          if(select_a[4,1] == 1) z[i,] <- rtmvnorm(1, mu = z_mean[i,], sigma = Sigma, lb = c(0,0))
        }
      }
    }
    
    ## update y
    z1 <- z[,1]; z2 <- z[,2]
    y1 <- as.numeric(z1 > 0); y2 <- as.numeric(z2 > 0)
    y <- cbind(y1, y2)
    
    ## update b
    B <- B_0; XSZ <- rep(0, k)
    Sigma_inv <- solve(Sigma)
    
    for(i in 1:n){
      B <- B + t(x_design[,,i]) %*% Sigma_inv %*% x_design[,,i]
      XSZ <- XSZ + t(x_design[,,i]) %*% Sigma_inv %*% z[i,]
    }
    S_b <- solve(B)
    beta_hat <- S_b %*% XSZ
    b <- mvrnorm(n = 1, mu = beta_hat, Sigma = S_b)
    
    ## update Sigma / rho
    acpt.rho <- 0
    rho_new <- rho + rnorm(1, mean = 0, sd = MH_rho_sd)
    
    if(rho_new > -1 & rho_new < 1){
      Sigma_new <- matrix(c(1, rho_new, rho_new, 1), nrow = 2)
      z_mean <- t(apply(x_design, 3, function(x) x %*% b))
      
      # OPTIMIZATION: Trace Trick to avoid N*N matrix
      # sum(diag(A S^-1 A')) = Trace(S^-1 A' A)
      z_diff <- z - z_mean
      crossprod_z <- crossprod(z_diff) # 2x2 matrix
      
      log_p_old <- -n/2*log(det(Sigma)) - sum(diag(solve(Sigma) %*% crossprod_z))/2
      log_p_new <- -n/2*log(det(Sigma_new)) - sum(diag(solve(Sigma_new) %*% crossprod_z))/2
      
      log.hastings.ratio <- log_p_new - log_p_old
      if(log(runif(1)) < log.hastings.ratio){
        rho <- rho_new
        Sigma <- Sigma_new
        acpt.rho <- 1
      }
    }
    
    # update p1.truth
    truth1 <- sum(y1.obs[y1 == 1] == 1, na.rm = TRUE)
    lie1   <- sum(y1.obs[y1 == 1] == 0, na.rm = TRUE)
    truth2 <- sum(y2.obs[y2 == 1] == 1, na.rm = TRUE)
    lie2   <- sum(y2.obs[y2 == 1] == 0, na.rm = TRUE)
    p1.truth1 <- rbeta(1, truth1 + 1, lie1 + 1)
    p1.truth2 <- rbeta(1, truth2 + 1, lie2 + 1)
    p1.truth <- c(p1.truth1, p1.truth2)
    
    # update D (Matrix Lookup)
    d1 <- d1.obs; d1[d1.obs_na_ind] <- 0
    
    # d'1 == 0
    for(l in d1.obs_0_ind){
      prob_C_pos <- L_mat_pos[, d2[l]+1]
      prob_C <- (Cotinine[l] == 1) * prob_C_pos + (Cotinine[l] == 0) * (1 - prob_C_pos)
      prob_multin <- prob_C * pb1
      prob_multin[2:31] <- prob_multin[2:31] * (1 - p2.truth1)
      d1[l] <- which(rmultinom(1, 1, prob_multin) == 1) - 1
    }
    
    # no d'1 but y1 == 1
    for(l in intersect(which(y1 == 1), d1.obs_na_ind)){
      prob_C_pos <- L_mat_pos[, d2[l]+1]
      prob_C <- (Cotinine[l] == 1) * prob_C_pos + (Cotinine[l] == 0) * (1 - prob_C_pos)
      prob_multin <- prob_C * pb1
      d1[l] <- which(rmultinom(1, 1, prob_multin) == 1) - 1
    }
    
    # D2
    d2 <- d2.obs; d2[d2.obs_na_ind] <- 0
    
    # d'2 == 0
    for(l in d2.obs_0_ind){
      prob_C_pos <- L_mat_pos[d1[l]+1, ]
      prob_C <- (Cotinine[l] == 1) * prob_C_pos + (Cotinine[l] == 0) * (1 - prob_C_pos)
      prob_multin <- prob_C * pb2
      prob_multin[2:31] <- prob_multin[2:31] * (1 - p2.truth2)
      d2[l] <- which(rmultinom(1, 1, prob_multin) == 1) - 1
    }
    
    # no d'2 but y2 == 1
    for(l in intersect(which(y2 == 1), d2.obs_na_ind)){
      prob_C_pos <- L_mat_pos[d1[l]+1, ]
      prob_C <- (Cotinine[l] == 1) * prob_C_pos + (Cotinine[l] == 0) * (1 - prob_C_pos)
      prob_multin <- prob_C * pb2
      d2[l] <- which(rmultinom(1, 1, prob_multin) == 1) - 1
    }
    
    # update p2.truth
    t1_ind <- intersect(which(y1.obs == 1), which(d1 > 0))
    truth1_2 <- sum(d1[t1_ind] == d1.obs[t1_ind], na.rm = TRUE)
    lie1_2   <- sum(d1[t1_ind] != d1.obs[t1_ind], na.rm = TRUE)
    p2.truth1 <- rbeta(1, truth1_2 + 1, lie1_2 + 1)
    
    t2_ind <- intersect(which(y2.obs == 1), which(d2 > 0))
    truth2_2 <- sum(d2[t2_ind] == d2.obs[t2_ind], na.rm = TRUE)
    lie2_2   <- sum(d2[t2_ind] != d2.obs[t2_ind], na.rm = TRUE)
    p2.truth2 <- rbeta(1, truth2_2 + 1, lie2_2 + 1)
    p2.truth <- c(p2.truth1, p2.truth2)
    
    # update shapes
    acpt.bp1 <- 0
    shapes1_log_new <- shapes1_log + rnorm(2, sd = MH_bp_sd); shapes1_new <- exp(shapes1_log_new)
    d1_beta <- d1[y1 == 1]

    pb1_new <- dbbinom(0:30, 30, alpha = shapes1_new[1], beta = shapes1_new[2])
    
    t_ind <- as.numeric(names(table(d1_beta))) + 1
    ll.diff <- sum(table(d1_beta) * (log(pb1_new[t_ind]) - log(pb1[t_ind])))
    log.hastings <- ll.diff + sum(log(shapes1_new)) - sum(log(shapes1))
    if(log(runif(1)) < log.hastings){
      shapes1 <- shapes1_new; shapes1_log <- shapes1_log_new; pb1 <- pb1_new; acpt.bp1 <- 1
    }
    
    acpt.bp2 <- 0
    shapes2_log_new <- shapes2_log + rnorm(2, sd = MH_bp_sd); shapes2_new <- exp(shapes2_log_new)
    d2_beta <- d2[y2 == 1]
    
    pb2_new <- dbbinom(0:30, 30, alpha = shapes2_new[1], beta = shapes2_new[2])
    
    t_ind <- as.numeric(names(table(d2_beta))) + 1
    ll.diff <- sum(table(d2_beta) * (log(pb2_new[t_ind]) - log(pb2[t_ind])))
    log.hastings <- ll.diff + sum(log(shapes2_new)) - sum(log(shapes2))
    if(log(runif(1)) < log.hastings){
      shapes2 <- shapes2_new; shapes2_log <- shapes2_log_new; pb2 <- pb2_new; acpt.bp2 <- 1
    }
    
    # update p_spec, p_sens1, p_sens2 (Vectorized)
    acpt.pc <- 0
    p_spec_new <- p_spec + rnorm(1, sd = MH_pc_sd)
    p_sens1_new <- p_sens1 + rnorm(1, sd = MH_pc_sd)
    p_sens2_new <- p_sens2 + rnorm(1, sd = MH_pc_sd)
    
    if(all(c(p_spec_new, p_sens1_new, p_sens2_new) > 0 & c(p_spec_new, p_sens1_new, p_sens2_new) < 1)){
      h1_vec <- prob_31[d1 + 1]; h2_vec <- prob_31[d2 + 1]
      p_C_pos_old <- (1 - h1_vec)*(1 - h2_vec)*(1 - p_spec) + h1_vec*(1 - h2_vec)*p_sens1 + (1 - h1_vec)*h2_vec*p_sens2 + h1_vec*h2_vec*max(p_sens1, p_sens2)
      p_C_pos_new <- (1 - h1_vec)*(1 - h2_vec)*(1 - p_spec_new) + h1_vec*(1 - h2_vec)*p_sens1_new + (1 - h1_vec)*h2_vec*p_sens2_new + h1_vec*h2_vec*max(p_sens1_new, p_sens2_new)
      
      lik_old <- (Cotinine == 1) * p_C_pos_old + (Cotinine == 0) * (1 - p_C_pos_old)
      lik_new <- (Cotinine == 1) * p_C_pos_new + (Cotinine == 0) * (1 - p_C_pos_new)
      
      ## SAFETY: avoid log(0)
      eps <- 1e-12
      lik_old <- pmax(lik_old, eps)
      lik_new <- pmax(lik_new, eps)
      
      log.hastings <- sum(log(lik_new)) - sum(log(lik_old)) + 
        (dnorm(p_spec_new, 0.95, 0.02, log = TRUE) - dnorm(p_spec, 0.95, 0.02, log = TRUE)) +
        (dnorm(p_sens1_new, 0.93, 0.02, log = TRUE) - dnorm(p_sens1, 0.93, 0.02, log = TRUE)) +
        (dnorm(p_sens2_new, 0.93, 0.02, log = TRUE) - dnorm(p_sens2, 0.93, 0.02, log = TRUE))
      
      if(log(runif(1)) < log.hastings){
        p_spec <- p_spec_new; p_sens1 <- p_sens1_new; p_sens2 <- p_sens2_new; acpt.pc <- 1
      }
    }
    
    # Impute Cotinine (Vectorized)
    if(length(Cotinine_mis_ind) > 0){
      h1_mis <- prob_31[d1[Cotinine_mis_ind] + 1]
      h2_mis <- prob_31[d2[Cotinine_mis_ind] + 1]
      prob_C_mis <- (1 - h1_mis)*(1 - h2_mis)*(1 - p_spec) + h1_mis*(1 - h2_mis)*p_sens1 + (1 - h1_mis)*h2_mis*p_sens2 + h1_mis*h2_mis*max(p_sens1, p_sens2)
      Cotinine[Cotinine_mis_ind] <- rbinom(length(Cotinine_mis_ind), 1, prob_C_mis)
    }
    
    if(print.process) print(iter)
    
    if(iter > 0 & (iter %% thin == 0)){
      count.store <- count.store + 1
      b.store[,count.store] <- b
      rho.store[count.store] <- rho
      p1.truth.store[,count.store] <- p1.truth; p2.truth.store[,count.store] <- p2.truth
      d1.store[,count.store] <- d1; d2.store[,count.store] <- d2
      shapes1.store[,count.store] <- shapes1; shapes2.store[,count.store] <- shapes2
      prob_c.store[,count.store] <- c(p_spec, p_sens1, p_sens2)
      acpt.store[,count.store] <- c(acpt.rho, acpt.bp1, acpt.bp2, acpt.pc)
    }
  }
  run.time <- proc.time() - time.stamp.0
  return(list(b = b.store, rho = rho.store, p1.truth = p1.truth.store, p2.truth = p2.truth.store,
              d1 = d1.store, d2 = d2.store, shapes1 = shapes1.store, shapes2 = shapes2.store,
              prob_c = prob_c.store, acpt = acpt.store, runtime = run.time))
}
