
data {
  int<lower=1> N;
  int<lower=2> K;
  int<lower=1> P;
  int<lower=1> Pm;
  int<lower=1> Q1;
  int<lower=1> Q2;

  int<lower=1, upper=K> y1[N];
  int<lower=1, upper=K> y2[N];

  int<lower=0, upper=1> R1[N];
  int<lower=0, upper=1> R2[N];

  matrix[N, P] X0;
  matrix[N, P] X1;
  matrix[N, Pm] X0m;
  matrix[N, Pm] X1m;

  matrix[N, Q1] prev_y0;
  matrix[N, Q2] prev_y1;
  
  int<lower=1> N1m;
  int<lower=1, upper=N> idx_mis1[N1m];
  int<lower=1> total_len;
}

parameters {
  vector[P] beta;
  vector[Q1] phi1;
  vector[Q2] phi2;
  ordered[K - 1] c;
  matrix[Q1, K-2] tau1;
  matrix[Q2, K-2] tau2;

  vector[Pm] gamma1;
  vector[Q1] psi1;
  vector[Pm] gamma2;
  vector[Q2] psi2;
}

model {
  beta ~ normal(0, 2);
  phi1 ~ normal(0, 2);
  phi2 ~ normal(0, 2);
  to_vector(tau1) ~ normal(0, 2);
  to_vector(tau2) ~ normal(0, 2);
  c ~ normal(0, 5);

  gamma1 ~ normal(0, 2);
  gamma2 ~ normal(0, 2);
  psi1 ~ normal(0, 2);
  psi2 ~ normal(0, 2);

  for (i in 1:N) {
    // Outcome model
    if (R1[i] == 1) {
      real eta1 = X0[i] * beta + prev_y0[i] * phi1; // base linear predictor for observation n
    // Compute cumulative logits c_j for the category that y[n] falls in:
      if (y1[i] == 1) {
        // If outcome is in lowest category:
        target += log_inv_logit(-(eta1 - c[1]));  
        // P(Y=1) = 1 - logit^{-1}(alpha1 + eta) = logit^{-1}(-(alpha1 + eta))
      } else if (y1[i] == 2) {
        // If outcome is in second category:
        real c1 = eta1 - c[1];                      // logit for P(Y >= 2)
        real c2 = eta1 + prev_y0[i] * tau1[,1] - c[2];  // logit for P(Y >= 3) if k>=3
        // P(Y=2) = logit^{-1}(c1) - logit^{-1}(c2)
        target += log_diff_exp(-log1p_exp(-c1), -log1p_exp(-c2)); // stable computation
      } else if (y1[i] == 3) {
        // If outcome is in third category:
        real c2 = eta1 + prev_y0[i] * tau1[,1] - c[2];   // logit for P(Y >= j)
        real c3 = eta1 + prev_y0[i] * tau1[,2] - c[3];   // logit for P(Y >= j+1)
        // P(Y=j) = logit^{-1}(c_j) - logit^{-1}(c_{j+1})
        target += log_diff_exp(-log1p_exp(-c2), -log1p_exp(-c3));
      } else {
        // If outcome is in top category (j = k):
        real c3 = eta1 + prev_y0[i] * tau1[,2] - c[3];   // logit for P(Y >= k)
        // P(Y=k) = logit^{-1}(c_last)
        target += log_inv_logit(c3);
      }
    }
    
    if (R1[i] == 1 && R2[i] == 1) {
      real eta2 = X1[i] * beta + prev_y1[i] * phi2;
      if (y2[i] == 1) {
        // If outcome is in lowest category:
        target += log_inv_logit(-(eta2 - c[1]));  
        // P(Y=1) = 1 - logit^{-1}(alpha1 + eta) = logit^{-1}(-(alpha1 + eta))
      } else if (y2[i] == 2) {
        // If outcome is in second category:
        real c1 = eta2 - c[1];                      // logit for P(Y >= 2)
        real c2 = eta2 + prev_y1[i] * tau2[,1] - c[2];  // logit for P(Y >= 3) if k>=3
        // P(Y=2) = logit^{-1}(c1) - logit^{-1}(c2)
        target += log_diff_exp(-log1p_exp(-c1), -log1p_exp(-c2)); // stable computation
      } else if (y2[i] == 3) {
        // If outcome is in third category:
        real c2 = eta2 + prev_y1[i] * tau2[,1] - c[2];   // logit for P(Y >= j)
        real c3 = eta2 + prev_y1[i] * tau2[,2] - c[3];   // logit for P(Y >= j+1)
        // P(Y=j) = logit^{-1}(c_j) - logit^{-1}(c_{j+1})
        target += log_diff_exp(-log1p_exp(-c2), -log1p_exp(-c3));
      } else {
        // If outcome is in top category (j = k):
        real c3 = eta2 + prev_y1[i] * tau2[,2] - c[3];   // logit for P(Y >= k)
        // P(Y=k) = logit^{-1}(c_last)
        target += log_inv_logit(c3);
      }
    }

    // Dropout model using Xm and prev_y
    real logit_h1 = X0m[i] * gamma1 + prev_y0[i] * psi1;
    if (R1[i] == 1)
      target += bernoulli_logit_lpmf(0 | logit_h1);
    else
      target += bernoulli_logit_lpmf(1 | logit_h1);

    if (R1[i] == 1) {
      real logit_h2 = X1m[i] * gamma2 + prev_y1[i] * psi2;
      if (R2[i] == 1)
        target += bernoulli_logit_lpmf(0 | logit_h2);
      else
        target += bernoulli_logit_lpmf(1 | logit_h2);
    }
  }
}

generated quantities {
  int y1_impute[N1m];
  vector[total_len] log_lik;
  int idx = 1;
  
  for (i in 1:N) {
    if (R1[i] == 1) {
      real eta1 = X0[i] * beta + prev_y0[i] * phi1;
      real c1 = eta1 - c[1];
      real c2 = eta1 + prev_y0[i] * tau1[,1] - c[2];
      real c3 = eta1 + prev_y0[i] * tau1[,2] - c[3];
      
      vector[K] p1;  // category probabilities
      p1[1] = 1 - inv_logit(c1);
      p1[2] = inv_logit(c1) - inv_logit(c2);
      p1[3] = inv_logit(c2) - inv_logit(c3);
      p1[4] = inv_logit(c3);
      
      log_lik[idx] = categorical_lpmf(y1[i] | p1);
      idx += 1;
    }
    
    if (R1[i] == 1 && R2[i] == 1) {
      real eta2 = X1[i] * beta + prev_y1[i] * phi2;
      real c1 = eta2 - c[1];
      real c2 = eta2 + prev_y1[i] * tau2[,1] - c[2];
      real c3 = eta2 + prev_y1[i] * tau2[,2] - c[3];
        
      vector[K] p2;  // category probabilities
      p2[1] = 1 - inv_logit(c1);
      p2[2] = inv_logit(c1) - inv_logit(c2);
      p2[3] = inv_logit(c2) - inv_logit(c3);
      p2[4] = inv_logit(c3);
        
      log_lik[idx] = categorical_lpmf(y2[i] | p2);
      idx += 1;
    }
  }
  
  for (j in 1:N1m) {
    int i = idx_mis1[j];
    real eta1 = X0[i] * beta + prev_y0[i] * phi1;
    real c1 = eta1 - c[1];
    real c2 = eta1 + prev_y0[i] * tau1[,1] - c[2];
    real c3 = eta1 + prev_y0[i] * tau1[,2] - c[3];
    
    vector[K] p;  // category probabilities
    p[1] = 1 - inv_logit(c1);
    p[2] = inv_logit(c1) - inv_logit(c2);
    p[3] = inv_logit(c2) - inv_logit(c3);
    p[4] = inv_logit(c3);
    
    y1_impute[j] = categorical_rng(p);
  }
}
