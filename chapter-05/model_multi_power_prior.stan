functions {
  // Bivariate normal CDF via Owen's T identity (with a small floor)
  real binormal_cd(real z1, real z2, real rho) {
    if (z1 != 0 || z2 != 0) {
      real denom = (abs(rho) < 1.0) ? sqrt((1 + rho) * (1 - rho)) : not_a_number();
      real a1 = (z2 / z1 - rho) / denom;
      real a2 = (z1 / z2 - rho) / denom;
      real product = z1 * z2;
      real delta = product < 0 || (product == 0 && (z1 + z2) < 0);
      real val = 0.5 * (Phi(z1) + Phi(z2) - delta) - owens_t(z1, a1) - owens_t(z2, a2);
      return fmax(val, 0.0);
    }
    return 0.25 + asin(rho) / (2 * pi());
  }

  // Joint cell probability for (Y1,Y2) using the sign-flip trick
  real biprobit_pdf(row_vector Y, real mu1, real mu2, real rho) {
    real q1 = 2 * Y[1] - 1.0;
    real q2 = 2 * Y[2] - 1.0;
    real w1 = q1 * mu1;
    real w2 = q2 * mu2;
    real rho1 = q1 * q2 * rho;
    return binormal_cd(w1, w2, rho1);
  }

  real biprobit_lpdf(row_vector Y, real mu1, real mu2, real rho) {
    real q1 = 2 * Y[1] - 1.0;
    real q2 = 2 * Y[2] - 1.0;
    real w1 = q1 * mu1;
    real w2 = q2 * mu2;
    real rho1 = q1 * q2 * rho;
    return log(binormal_cd(w1, w2, rho1));
  }
  
  // NEW: Discrete Beta-binomial over {0,...,n_max}
  vector discrete_beta_dist(int n_max, real a, real b) {
    vector[n_max+1] logp;
    for (n in 0:n_max) {
      logp[n+1] = beta_binomial_lpmf(n | n_max, a, b);
    }
    
    return softmax(logp);
  }
  
  // Cotinine probability given day-bins (indexes are 1..31)
  real C_prob(int D1, int D2, data vector prob_31, real p_spec, real p_sens1, real p_sens2) {
    real p_C;
    p_C = (1 - prob_31[D1]) * (1 - prob_31[D2]) * (1 - p_spec)
        +  prob_31[D1] * (1 - prob_31[D2]) * p_sens1
        +  prob_31[D2] * (1 - prob_31[D1]) * p_sens2
        +  prob_31[D1] *  prob_31[D2]      * fmax(p_sens1, p_sens2);
    return p_C;
  }
}

data {
  int N;
  int P1;
  int P2;
  int N_year;

  matrix[N, P1] X1;               // first column is a column of ones
  matrix[N, P2] X2;

  matrix[N, 2] Y;                 // outcomes, ever
  array[N, 2] int<lower=0, upper=30> D;  // outcomes, number of days

  array[N] int<lower=0, upper=1> C_ind;
  array[N] int<lower=0, upper=1> Cotinine;

  array[N] int<lower=0, upper=1> ind_friends;
  array[N] int<lower=0, upper=5> N_friends;

  array[N] int<lower=1, upper=N_year> year_ind;

  vector<lower=0, upper=1>[31] prob_31;  // constrained to [0,1]
  
  vector<lower=0, upper=1>[N] data_weight;  // constrained to [0,1]
}

transformed data {
  row_vector[2] Y11 = [1, 1];
  row_vector[2] Y10 = [1, 0];
  row_vector[2] Y01 = [0, 1];
  row_vector[2] Y00 = [0, 0];

  array[N] int<lower=1, upper=31> D1_ind;
  array[N] int<lower=1, upper=31> D2_ind;
  array[N] int<lower=1, upper=6> N_friends_ind;

  for (i in 1:N) {
    D1_ind[i] = D[i, 1] + 1;
    D2_ind[i] = D[i, 2] + 1;
    N_friends_ind[i] = N_friends[i] + 1;
  }
}

parameters {
  vector[P1] beta1;
  vector[P2] beta2;
  real<lower = -0.9999, upper = 0.9999> rho;

  vector<lower=0, upper=1>[N_year] p_ever1;
  vector<lower=0, upper=1>[N_year] p_ever2;

  vector<lower=0, upper=1>[N_year] p_curr1;
  vector<lower=0, upper=1>[N_year] p_curr2;

  // year-specific mean-precision parameters for day-count distributions
  vector<lower=0, upper=1>[N_year] mu_smoke;
  vector<lower=0, upper=1>[N_year] mu_vape;
  
  real<lower=0> phi_smoke;
  real<lower=0> phi_vape;
  
  // THREE friend distributions (global, not year-specific)
  real<lower=0> a_never;    real<lower=0> b_never;
  real<lower=0> a_former;   real<lower=0> b_former;
  real<lower=0> a_current;  real<lower=0> b_current;

  real<lower = 0, upper = 1> p_spec;
  real<lower = 0, upper = 1> p_sens1;
  real<lower = 0, upper = 1> p_sens2;
}

transformed parameters {
  // Convert mean/precision to a/b
  vector<lower=0>[N_year] a1 = mu_smoke * phi_smoke;
  vector<lower=0>[N_year] b1 = (1 - mu_smoke) * phi_smoke;
  
  vector<lower=0>[N_year] a2 = mu_vape * phi_vape;
  vector<lower=0>[N_year] b2 = (1 - mu_vape) * phi_vape;
}

model {
  // --- Priors ---
  beta1 ~ normal(0, 2.5);
  beta2 ~ normal(0, 2.5);

  p_spec  ~ normal(0.95, 0.02);
  p_sens1 ~ normal(0.93, 0.02);
  p_sens2 ~ normal(0.93, 0.02);
  
  // reporting rates
  p_ever1 ~ beta(2,2);
  p_ever2 ~ beta(2,2);
  p_curr1 ~ beta(2,2);
  p_curr2 ~ beta(2,2);
  
  // priors for mean–precision parameters
  mu_smoke ~ beta(2, 2);
  mu_vape  ~ beta(2, 2);

  // choose one family for phi
  phi_smoke ~ lognormal(0, 1);
  phi_vape  ~ lognormal(0, 1);

  // friends shapes (three groups)
  a_never   ~ lognormal(-0.5, 1);
  b_never   ~ lognormal(-0.5, 1);
  a_former  ~ lognormal(-0.5, 1);
  b_former  ~ lognormal(-0.5, 1);
  a_current ~ lognormal(-0.5, 1);
  b_current ~ lognormal(-0.5, 1);

  // --- Linear predictors for bivariate probit ---
  vector[N] mu1 = X1 * beta1;
  vector[N] mu2 = X2 * beta2;

  // --- Day-count distributions by year (bins 0..30 -> length 31) ---
  array[N_year] vector[31] dbeta_prob1_year;
  array[N_year] vector[31] dbeta_prob2_year;
  array[N_year] vector[31] dbeta_lp1_year;
  array[N_year] vector[31] dbeta_lp2_year;

  for (yy in 1:N_year) {
    dbeta_prob1_year[yy] = discrete_beta_dist(30, a1[yy], b1[yy]);
    dbeta_prob2_year[yy] = discrete_beta_dist(30, a2[yy], b2[yy]);
    for (k in 1:31) {
      dbeta_lp1_year[yy][k] = log(dbeta_prob1_year[yy][k]);
      dbeta_lp2_year[yy][k] = log(dbeta_prob2_year[yy][k]);
    }
  }

  // --- Friend distributions (bins 0..5 -> length 6), both probabilities and logs ---
  vector[6] dbeta_N_never   = discrete_beta_dist(5, a_never,   b_never);
  vector[6] dbeta_N_former  = discrete_beta_dist(5, a_former,  b_former);
  vector[6] dbeta_N_current = discrete_beta_dist(5, a_current, b_current);

  vector[6] dbeta_lN_never;
  vector[6] dbeta_lN_former;
  vector[6] dbeta_lN_current;
  for (k in 1:6) {
    dbeta_lN_never[k]   = log(dbeta_N_never[k]);
    dbeta_lN_former[k]  = log(dbeta_N_former[k]);
    dbeta_lN_current[k] = log(dbeta_N_current[k]);
  }

  // --- Build F = f_k1_k2 and precompute vectors/constants (O(31^2)) ---
  matrix[31, 31] F;
  for (k1 in 1:31)
    for (k2 in 1:31)
      F[k1, k2] = C_prob(k1, k2, prob_31, p_spec, p_sens1, p_sens2);

  // first row/col and a few global constants (independent of p_curr*)
  vector[31] col1 = col(F, 1);
  row_vector[31] row1 = row(F, 1);
  real F11 = F[1, 1];

  // matrix-vector products with dbetas: now per year
  array[N_year] vector[31] F_db2_year;   // F * dbeta_prob2_year
  array[N_year] vector[31] Ft_db1_year;  // F' * dbeta_prob1_year

  // --- Year-specific weights, mixtures, and reused constants ---
  array[N_year] vector[31] v1_year;
  array[N_year] vector[31] v2_year;
  array[N_year] vector[31] b1w_year;
  array[N_year] vector[31] b2w_year;

  array[N_year] vector[31] F_b2w_year;
  array[N_year] vector[31] Ft_b1w_year;

  array[N_year] real Prob_D10_year;
  array[N_year] real Prob_D20_year;
  array[N_year] real L1_year;
  array[N_year] real L2_year;

  array[N_year] real const11_w_year;
  array[N_year] real const10_w_year;
  array[N_year] real const01_w_year;

  array[N_year] real const11_db_year;
  array[N_year] real const10_db1_year;
  array[N_year] real const01_db2_year;

  array[N_year] real p_C_1100_year;

  for (yy in 1:N_year) {
    // per-bin downweights for D unknown
    v1_year[yy][1] = 1;
    v2_year[yy][1] = 1;
    for (k in 2:31) {
      v1_year[yy][k] = 1 - p_curr1[yy];
      v2_year[yy][k] = 1 - p_curr2[yy];
    }

    // elementwise downweighted masses
    b1w_year[yy] = dbeta_prob1_year[yy] .* v1_year[yy];
    b2w_year[yy] = dbeta_prob2_year[yy] .* v2_year[yy];

    // denominators and LSE terms used many times
    Prob_D10_year[yy] = dbeta_prob1_year[yy][1] + (1 - p_curr1[yy]) * (1 - dbeta_prob1_year[yy][1]);
    Prob_D20_year[yy] = dbeta_prob2_year[yy][1] + (1 - p_curr2[yy]) * (1 - dbeta_prob2_year[yy][1]);

    L1_year[yy] = log_sum_exp(dbeta_lp1_year[yy][1],
                              log1m(dbeta_prob1_year[yy][1]) + log1m(p_curr1[yy]));
    L2_year[yy] = log_sum_exp(dbeta_lp2_year[yy][1],
                              log1m(dbeta_prob2_year[yy][1]) + log1m(p_curr2[yy]));

    // matrix–vector products (by-year)
    F_db2_year[yy]  = F * dbeta_prob2_year[yy];
    Ft_db1_year[yy] = F' * dbeta_prob1_year[yy];
    F_b2w_year[yy]  = F * b2w_year[yy];
    Ft_b1w_year[yy] = F' * b1w_year[yy];

    // constants for fully-unknown cases (with and without v-weights)
    const11_w_year[yy]  = dot_product(b1w_year[yy], F_b2w_year[yy]); // sum_{k1,k2} F * b1w * b2w
    const10_w_year[yy]  = dot_product(b1w_year[yy], col1);           // sum_{k1} F[k1,1]*b1w[k1]
    const01_w_year[yy]  = row1 * b2w_year[yy];                       // sum_{k2} F[1,k2]*b2w[k2]

    const11_db_year[yy]  = dot_product(dbeta_prob1_year[yy], F_db2_year[yy]); // sum F * db1 * db2
    const10_db1_year[yy] = dot_product(dbeta_prob1_year[yy], col1);           // sum F[k1,1]*db1[k1]
    const01_db2_year[yy] = row1 * dbeta_prob2_year[yy];                       // sum F[1,k2]*db2[k2]

    // p_C when both D1 and D2 are unknown in Y1=Y2=1 branch
    p_C_1100_year[yy] = const11_w_year[yy] /
                        fmax(Prob_D10_year[yy] * Prob_D20_year[yy], 1e-12);
  }

  // --- Likelihood over respondents ---
  for (i in 1:N) {
    int year_i = year_ind[i];
    int n_idx  = N_friends_ind[i];

    if ((Y[i, 1] == 1) && (Y[i, 2] == 1)) {
      // Y1 = 1, Y2 = 1 (true)
      target += data_weight[i] * (log(p_ever1[year_i]) + log(p_ever2[year_i])
                + biprobit_lpdf(Y11 | mu1[i], mu2[i], rho));

      if ((D[i,1] > 0) && (D[i,2] > 0)) {
        // D1 > 0, D2 > 0
        target += data_weight[i] * (log(p_curr1[year_i]) + dbeta_lp1_year[year_i][D1_ind[i]]
               +  log(p_curr2[year_i]) + dbeta_lp2_year[year_i][D2_ind[i]]
               +  ((ind_friends[i] == 1) ? dbeta_lN_current[n_idx] : 0));

        if (C_ind[i] == 1) {
          real p_C = F[D1_ind[i], D2_ind[i]];
          target += data_weight[i] * (bernoulli_lpmf(Cotinine[i] | p_C));
        }

      } else if ((D[i,1] > 0) && (D[i,2] == 0)) {
        // D1 > 0, D2 unknown
        target += data_weight[i] * (log(p_curr1[year_i]) + dbeta_lp1_year[year_i][D1_ind[i]]);
        target += data_weight[i] * (L2_year[year_i]);

        // Friends: mixture over former vs current given D2=0
        if (ind_friends[i] == 1) {
          target += data_weight[i] * (log_sum_exp(
                      dbeta_lp2_year[year_i][1] + dbeta_lN_former[n_idx],
                      log1m(dbeta_prob2_year[year_i][1]) + log1m(p_curr2[year_i]) + dbeta_lN_current[n_idx]
                    ) - log(fmax(Prob_D20_year[year_i], 1e-12)));
        }

        if (C_ind[i] == 1) {
          real num   = F_b2w_year[year_i][D1_ind[i]];
          real denom = fmax(Prob_D20_year[year_i], 1e-12);
          real p_C   = num / denom;
          target += data_weight[i] * (bernoulli_lpmf(Cotinine[i] | p_C));
        }

      } else if ((D[i,1] == 0) && (D[i,2] > 0)) {
        // D1 unknown, D2 > 0
        target += data_weight[i] * (L1_year[year_i]);
        target += data_weight[i] * (log(p_curr2[year_i]) + dbeta_lp2_year[year_i][D2_ind[i]]
               +  ((ind_friends[i] == 1) ? dbeta_lN_current[n_idx] : 0));

        if (C_ind[i] == 1) {
          real num   = Ft_b1w_year[year_i][D2_ind[i]];
          real denom = fmax(Prob_D10_year[year_i], 1e-12);
          real p_C   = num / denom;
          target += data_weight[i] * (bernoulli_lpmf(Cotinine[i] | p_C));
        }

      } else {
        // D1 unknown, D2 unknown
        target += data_weight[i] * (L1_year[year_i] + L2_year[year_i]);

        // Friends: mixture over former vs current given D2=0
        if (ind_friends[i] == 1) {
          target += data_weight[i] * (log_sum_exp(
                      dbeta_lp2_year[year_i][1] + dbeta_lN_former[n_idx],
                      log1m(dbeta_prob2_year[year_i][1]) + log1m(p_curr2[year_i]) + dbeta_lN_current[n_idx]
                    ) - log(fmax(Prob_D20_year[year_i], 1e-12)));
        }

        if (C_ind[i] == 1) {
          real p_C = p_C_1100_year[year_i];
          target += data_weight[i] * (bernoulli_lpmf(Cotinine[i] | p_C));
        }
      }

    } else if ((Y[i, 1] == 1) && (Y[i, 2] == 0)) {
      // Y1 = 1, Y2 = 0 (mixture over true Y2)
      // For the Y2=1 component, friends = mixture of former/current by TRUE day-count mass (no reporting enters)
      real pN_ever = (ind_friends[i] == 1)
        ? ( dbeta_prob2_year[year_i][1] * dbeta_N_former[n_idx]
          + (1 - dbeta_prob2_year[year_i][1]) * dbeta_N_current[n_idx] )
        : 1;
      real pN_never = (ind_friends[i] == 1) ? dbeta_N_never[n_idx] : 1;

      real P11_partial = (1 - p_ever2[year_i]) * biprobit_pdf(Y11, mu1[i], mu2[i], rho) * pN_ever;
      real P10_partial =                               biprobit_pdf(Y10, mu1[i], mu2[i], rho) * pN_never;
      real P10_sum     = P11_partial + P10_partial;

      target += data_weight[i] * (log(p_ever1[year_i]) + log(P10_sum));

      if (D[i,1] > 0) {
        // D1 > 0, no D2
        target += data_weight[i] * (log(p_curr1[year_i]) + dbeta_lp1_year[year_i][D1_ind[i]]);

        if (C_ind[i] == 1) {
          real num   = P11_partial * F_db2_year[year_i][D1_ind[i]] + P10_partial * F[D1_ind[i], 1];
          real denom = fmax(P10_sum, 1e-12);
          real p_C   = num / denom;
          target += data_weight[i] * (bernoulli_lpmf(Cotinine[i] | p_C));
        }

      } else {
        // D1 = 0, no D2
        target += data_weight[i] * (L1_year[year_i]);

        if (C_ind[i] == 1) {
          real num   = P11_partial * dot_product(b1w_year[year_i], F_db2_year[year_i])
                     + P10_partial * const10_w_year[year_i];
          real denom = fmax(Prob_D10_year[year_i] * P10_sum, 1e-12);
          real p_C   = num / denom;
          target += data_weight[i] * (bernoulli_lpmf(Cotinine[i] | p_C));
        }
      }

    } else if ((Y[i, 1] == 0) && (Y[i, 2] == 1)) {
      // Y1 = 0, Y2 = 1 (mixture over true Y1; Y2 known = 1)
      real P11_partial = (1 - p_ever1[year_i]) * biprobit_pdf(Y11, mu1[i], mu2[i], rho);
      real P01_partial =                               biprobit_pdf(Y01, mu1[i], mu2[i], rho);
      real P01_sum     = P11_partial + P01_partial;

      target += data_weight[i] * (log(p_ever2[year_i]) + log(P01_sum));

      if (D[i,2] > 0) {
        // D2 > 0, no D1  -> current
        target += data_weight[i] * (log(p_curr2[year_i]) + dbeta_lp2_year[year_i][D2_ind[i]]
               +  ((ind_friends[i] == 1) ? dbeta_lN_current[n_idx] : 0));

        if (C_ind[i] == 1) {
          real num   = P11_partial * Ft_db1_year[year_i][D2_ind[i]] + P01_partial * F[1, D2_ind[i]];
          real denom = fmax(P01_sum, 1e-12);
          real p_C   = num / denom;
          target += data_weight[i] * (bernoulli_lpmf(Cotinine[i] | p_C));
        }

      } else {
        // D2 = 0, no D1  -> mixture of former/current given D2=0
        target += data_weight[i] * (L2_year[year_i]);

        if (ind_friends[i] == 1) {
          target += data_weight[i] * (log_sum_exp(
                      dbeta_lp2_year[year_i][1] + dbeta_lN_former[n_idx],
                      log1m(dbeta_prob2_year[year_i][1]) + log1m(p_curr2[year_i]) + dbeta_lN_current[n_idx]
                    ) - log(fmax(Prob_D20_year[year_i], 1e-12)));
        }

        if (C_ind[i] == 1) {
          real num   = P11_partial * dot_product(dbeta_prob1_year[year_i], F_b2w_year[year_i])
                     + P01_partial * const01_w_year[year_i];
          real denom = fmax(Prob_D20_year[year_i] * P01_sum, 1e-12);
          real p_C   = num / denom;
          target += data_weight[i] * (bernoulli_lpmf(Cotinine[i] | p_C));
        }
      }

    } else {
      // Y1 = 0, Y2 = 0  (both latent; four-way mixture; no D1, no D2)
      // For Y2=1 components, friends = mixture of former/current by TRUE day-count mass
      real pN_ever  = (ind_friends[i] == 1)
        ? ( dbeta_prob2_year[year_i][1] * dbeta_N_former[n_idx]
          + (1 - dbeta_prob2_year[year_i][1]) * dbeta_N_current[n_idx] )
        : 1;
      real pN_never = (ind_friends[i] == 1) ? dbeta_N_never[n_idx] : 1;

      real P11 = (1 - p_ever1[year_i]) * (1 - p_ever2[year_i]) * biprobit_pdf(Y11, mu1[i], mu2[i], rho) * pN_ever;
      real P01 = (1 - p_ever2[year_i]) *                      biprobit_pdf(Y01, mu1[i], mu2[i], rho) * pN_ever;
      real P10 = (1 - p_ever1[year_i]) *                      biprobit_pdf(Y10, mu1[i], mu2[i], rho) * pN_never;
      real P00 =                                              biprobit_pdf(Y00, mu1[i], mu2[i], rho) * pN_never;
      real P_all = P11 + P01 + P10 + P00;

      target += data_weight[i] * (log(P_all));

      if (C_ind[i] == 1) {
        real num   = P11 * const11_db_year[year_i]
                   + P10 * const10_db1_year[year_i]
                   + P01 * const01_db2_year[year_i]
                   + P00 * F11;
        real denom = fmax(P_all, 1e-12);
        real p_C   = num / denom;
        target += data_weight[i] * (bernoulli_lpmf(Cotinine[i] | p_C));
      }
    }
  }
}
