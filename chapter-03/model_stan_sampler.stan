
functions {
  // Bivariate normal CDF via Owen's T identity (your original)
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

  // Joint cell probability for (Y1,Y2) using the sign-flip trick (your original)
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

  // NEW: Discrete Beta *binomial* over {0,...,30}
  // Uses Beta-Binomial(M=30, a, b) to get a pmf on 31 support points.
  vector discrete_beta_dist(real a, real b) {
    vector[31] out;
    for (n in 0:30) {
      // beta_binomial_lpmf(k | M, alpha, beta) with M = 30
      out[n + 1] = exp(beta_binomial_lpmf(n | 30, a, b));
    }
    // Optional normalisation for numerical robustness
    out = out / fmax(sum(out), 1e-12);
    return out;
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

  matrix[N, P1] X1;               // first column is a column of ones
  matrix[N, P2] X2;

  matrix[N, 2] Y;                 // outcomes, ever
  array[N, 2] int<lower=0, upper=30> D;  // outcomes, number of days

  array[N] int<lower=0, upper=1> C_ind;
  array[N] int<lower=0, upper=1> Cotinine;

  vector<lower=0, upper=1>[31] prob_31;  // constrained to [0,1]
}

transformed data {
  row_vector[2] Y11 = [1, 1];
  row_vector[2] Y10 = [1, 0];
  row_vector[2] Y01 = [0, 1];
  row_vector[2] Y00 = [0, 0];

  array[N] int<lower=1, upper=31> D1_ind;
  array[N] int<lower=1, upper=31> D2_ind;

  for (i in 1:N) {
    D1_ind[i] = D[i, 1] + 1;
    D2_ind[i] = D[i, 2] + 1;
  }
}

parameters {
  vector[P1] beta1;
  vector[P2] beta2;
  real<lower = -0.9999, upper = 0.9999> rho;

  real<lower = 0, upper = 1> p_ever1;
  real<lower = 0, upper = 1> p_ever2;

  real<lower = 0, upper = 1> p_curr1;
  real<lower = 0, upper = 1> p_curr2;

  real<lower=0> a1;
  real<lower=0> b1;

  real<lower=0> a2;
  real<lower=0> b2;

  real<lower = 0, upper = 1> p_spec;
  real<lower = 0, upper = 1> p_sens1;
  real<lower = 0, upper = 1> p_sens2;
}

model {
  // --- Priors (kept your choices; add mild priors for a*, b* to avoid ~0) ---
  beta1 ~ normal(0, 1);
  beta2 ~ normal(0, 1);

  p_spec  ~ normal(0.95, 0.02);
  p_sens1 ~ normal(0.93, 0.02);
  p_sens2 ~ normal(0.93, 0.02);

  a1 ~ lognormal(0, 1);
  b1 ~ lognormal(0, 1);
  a2 ~ lognormal(0, 1);
  b2 ~ lognormal(0, 1);

  // --- Transformed quantities used throughout (computed here to avoid saving) ---
  vector[N] mu1 = X1 * beta1;
  vector[N] mu2 = X2 * beta2;

  // discretized Beta for D1,D2
  vector[31] dbeta_prob1 = discrete_beta_dist(a1, b1);
  vector[31] dbeta_prob2 = discrete_beta_dist(a2, b2);
  
  vector[31] dbeta_lp1;
  vector[31] dbeta_lp2;
  
  for (k in 1:31) {
    dbeta_lp1[k] = log(dbeta_prob1[k]);
    dbeta_lp2[k] = log(dbeta_prob2[k]);
  }

  // mixture denominators for D=0 (reused many times)
  real Prob_D10 = dbeta_prob1[1] + (1 - p_curr1) * (1 - dbeta_prob1[1]);
  real Prob_D20 = dbeta_prob2[1] + (1 - p_curr2) * (1 - dbeta_prob2[1]);

  // log-sum-exp constants reused across i
  real L1 = log_sum_exp(dbeta_lp1[1], log1m(dbeta_prob1[1]) + log1m(p_curr1));
  real L2 = log_sum_exp(dbeta_lp2[1], log1m(dbeta_prob2[1]) + log1m(p_curr2));

  // --- Build F = f_k1_k2 and precompute vectors/constants (O(31^2)) ---
  matrix[31, 31] F;
  for (k1 in 1:31)
    for (k2 in 1:31)
      F[k1, k2] = C_prob(k1, k2, prob_31, p_spec, p_sens1, p_sens2);

  // first row/col
  vector[31] col1 = col(F, 1);
  row_vector[31] row1 = row(F, 1);
  real F11 = F[1, 1];

  // per-bin downweights for D unknown
  vector[31] v1; v1[1] = 1; for (k in 2:31) v1[k] = 1 - p_curr1;
  vector[31] v2; v2[1] = 1; for (k in 2:31) v2[k] = 1 - p_curr2;

  // elementwise downweighted beta masses
  vector[31] b1w = dbeta_prob1 .* v1;  // dbeta1 with D1-unknown weights
  vector[31] b2w = dbeta_prob2 .* v2;  // dbeta2 with D2-unknown weights

  // matrix-vector products used repeatedly
  vector[31] F_db2  = F * dbeta_prob2;     // sum over k2 without v2
  vector[31] F_b2w  = F * b2w;             // sum over k2 with v2
  vector[31] Ft_db1 = F' * dbeta_prob1;    // sum over k1 without v1
  vector[31] Ft_b1w = F' * b1w;            // sum over k1 with v1

  // scalar constants for the fully-unknown cases
  real const11_w = dot_product(b1w, F_b2w);     // sum_{k1,k2} F * b1w * b2w
  real const10_w = dot_product(b1w, col1);      // sum_{k1} F[k1,1] * b1w[k1]
  real const01_w = row1 * b2w;                  // sum_{k2} F[1,k2] * b2w[k2]

  // constants without v-weights (used when only one side is unknown)
  real const11_db = dot_product(dbeta_prob1, F_db2); // sum F * db1 * db2
  real const10_db1 = dot_product(dbeta_prob1, col1); // sum F[k1,1] * db1[k1]
  real const01_db2 = row1 * dbeta_prob2;             // sum F[1,k2] * db2[k2]

  // p_C when both D1 and D2 are unknown in Y1=Y2=1 branch
  real p_C_1100 = const11_w / fmax(Prob_D10 * Prob_D20, 1e-12);

  // --- Likelihood over respondents ---
  for (i in 1:N) {

    if ((Y[i, 1] == 1) && (Y[i, 2] == 1)) {
      // Y1 = 1, Y2 = 1
      target += log(p_ever1) + log(p_ever2) + biprobit_lpdf(Y11 | mu1[i], mu2[i], rho);

      if ((D[i,1] > 0) && (D[i,2] > 0)) {
        // D1 > 0, D2 > 0: direct lookup
        target += log(p_curr1) + dbeta_lp1[D1_ind[i]] + log(p_curr2) + dbeta_lp2[D2_ind[i]];
        
        if (C_ind[i] == 1) {
          real p_C = F[D1_ind[i], D2_ind[i]];

          target += bernoulli_lpmf(Cotinine[i] | p_C);
        }

      } else if ((D[i,1] > 0) && (D[i,2] == 0)) {
        // D1 > 0, D2 unknown
        target += log(p_curr1) + dbeta_lp1[D1_ind[i]];
        target += L2;

        if (C_ind[i] == 1) {
          real num   = F_b2w[D1_ind[i]];
          real denom = fmax(Prob_D20, 1e-12);
          real p_C   = num / denom;

          target += bernoulli_lpmf(Cotinine[i] | p_C);
        }

      } else if ((D[i,1] == 0) && (D[i,2] > 0)) {
        // D1 unknown, D2 > 0
        target += L1;
        target += log(p_curr2) + dbeta_lp2[D2_ind[i]];

        if (C_ind[i] == 1) {
          real num   = Ft_b1w[D2_ind[i]];
          real denom = fmax(Prob_D10, 1e-12);
          real p_C   = num / denom;

          target += bernoulli_lpmf(Cotinine[i] | p_C);
        }

      } else {
        // D1 unknown, D2 unknown
        target += L1 + L2;

        if (C_ind[i] == 1) {
          real p_C = p_C_1100;

          target += bernoulli_lpmf(Cotinine[i] | p_C);
        }
      }

    } else if ((Y[i, 1] == 1) && (Y[i, 2] == 0)) {
      // Y1 = 1, Y2 = 0
      real P11_partial = (1 - p_ever2) * biprobit_pdf(Y11, mu1[i], mu2[i], rho);
      real P10_partial = biprobit_pdf(Y10, mu1[i], mu2[i], rho);
      real P10_sum     = P11_partial + P10_partial;

      target += log(p_ever1) + log(P10_sum);

      if (D[i,1] > 0) {
        // D1 > 0, no D2
        target += log(p_curr1) + dbeta_lp1[D1_ind[i]];

        if (C_ind[i] == 1) {
          real num   = P11_partial * F_db2[D1_ind[i]] + P10_partial * F[D1_ind[i], 1];
          real denom = fmax(P10_sum, 1e-12);
          real p_C   = num / denom;

          target += bernoulli_lpmf(Cotinine[i] | p_C);
        }

      } else {
        // D1 = 0, no D2
        target += L1;

        if (C_ind[i] == 1) {
          real num   = P11_partial * dot_product(b1w, F_db2)
                     + P10_partial * dot_product(b1w, col1);
          real denom = fmax(Prob_D10 * P10_sum, 1e-12);
          real p_C   = num / denom;

          target += bernoulli_lpmf(Cotinine[i] | p_C);
        }
      }

    } else if ((Y[i, 1] == 0) && (Y[i, 2] == 1)) {
      // Y1 = 0, Y2 = 1
      real P11_partial = (1 - p_ever1) * biprobit_pdf(Y11, mu1[i], mu2[i], rho);
      real P01_partial = biprobit_pdf(Y01, mu1[i], mu2[i], rho);
      real P01_sum     = P11_partial + P01_partial;

      target += log(p_ever2) + log(P01_sum);

      if (D[i,2] > 0) {
        // D2 > 0, no D1
        target += log(p_curr2) + dbeta_lp2[D2_ind[i]];

        if (C_ind[i] == 1) {
          real num   = P11_partial * Ft_db1[D2_ind[i]] + P01_partial * F[1, D2_ind[i]];
          real denom = fmax(P01_sum, 1e-12);
          real p_C   = num / denom;

          target += bernoulli_lpmf(Cotinine[i] | p_C);
        }

      } else {
        // D2 = 0, no D1
        target += L2;

        if (C_ind[i] == 1) {
          real num   = P11_partial * dot_product(dbeta_prob1, F_b2w)
                     + P01_partial * (row1 * b2w);
          real denom = fmax(Prob_D20 * P01_sum, 1e-12);
          real p_C   = num / denom;

          target += bernoulli_lpmf(Cotinine[i] | p_C);
        }
      }

    } else {
      // Y1 = 0, Y2 = 0  (no D1, no D2)
      real P11 = (1 - p_ever1) * (1 - p_ever2) * biprobit_pdf(Y11, mu1[i], mu2[i], rho);
      real P10 = (1 - p_ever1) * biprobit_pdf(Y10, mu1[i], mu2[i], rho);
      real P01 = (1 - p_ever2) * biprobit_pdf(Y01, mu1[i], mu2[i], rho);
      real P00 = biprobit_pdf(Y00, mu1[i], mu2[i], rho);
      real P_all = P11 + P10 + P01 + P00;

      target += log(P_all);

      if (C_ind[i] == 1) {
        real num   = P11 * const11_db + P10 * const10_db1 + P01 * const01_db2 + P00 * F11;
        real denom = fmax(P_all, 1e-12);
        real p_C   = num / denom;

        target += bernoulli_lpmf(Cotinine[i] | p_C);
      }
    }
  }
}
