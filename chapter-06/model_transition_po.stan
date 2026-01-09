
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
  ordered[K - 1] cutpoints;
  vector[P] beta;
  vector[Q1] phi1;
  vector[Q2] phi2;

  vector[Pm] gamma1;
  vector[Pm] gamma2;
  vector[Q1] psi1;
  vector[Q2] psi2;
}

model {
  beta ~ normal(0, 2);
  phi1 ~ normal(0, 2);
  phi2 ~ normal(0, 2);
  cutpoints ~ normal(0, 5);

  gamma1 ~ normal(0, 2);
  gamma2 ~ normal(0, 2);
  psi1 ~ normal(0, 2);
  psi2 ~ normal(0, 2);

  for (i in 1:N) {
    // Outcome model
    if (R1[i] == 1) {
      real eta1 = X0[i] * beta + prev_y0[i] * phi1;
      target += ordered_logistic_lpmf(y1[i] | eta1, cutpoints);
    }
    
    if (R1[i] == 1 && R2[i] == 1) {
      real eta2 = X1[i] * beta + prev_y1[i] * phi2;
      target += ordered_logistic_lpmf(y2[i] | eta2, cutpoints);
    }

    // Dropout model using Xm and prev_y
    real logit_h1 = X0m[i] * gamma1 + prev_y0[i] * psi1;
    if (R1[i] == 1)
      target += bernoulli_lpmf(1 | inv_logit(-logit_h1));
    else
      target += bernoulli_lpmf(1 | inv_logit(logit_h1));

    if (R1[i] == 1) {
      real logit_h2 = X1m[i] * gamma2 + prev_y1[i] * psi2;
      if (R2[i] == 1)
        target += bernoulli_lpmf(1 | inv_logit(-logit_h2));
      else
        target += bernoulli_lpmf(1 | inv_logit(logit_h2));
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
      
      log_lik[idx] = ordered_logistic_lpmf(y1[i] | eta1, cutpoints);
      idx += 1;
    }
    
    if (R1[i] == 1 && R2[i] == 1) {
      real eta2 = X1[i] * beta + prev_y1[i] * phi2;
      
      log_lik[idx] = ordered_logistic_lpmf(y2[i] | eta2, cutpoints);
      idx += 1;
    }
  }
  
  for (j in 1:N1m) {
    int i = idx_mis1[j];

    real eta1 = X0[i] * beta + prev_y0[i] * phi1;
    y1_impute[j] = ordered_logistic_rng(eta1, cutpoints);
  }
}
