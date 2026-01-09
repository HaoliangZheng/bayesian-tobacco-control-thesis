
data {
  int<lower=1> N;
  int<lower=2> K;
  int<lower=1> P;
  int<lower=1> Pm;
  int<lower=1> Q1;
  int<lower=1> Q2;
  
  int<lower=1, upper=K-1> y0[N];
  int<lower=1, upper=K> y1[N];
  int<lower=1, upper=K> y2[N];

  int<lower=0, upper=1> R1[N];
  int<lower=0, upper=1> R2[N];
  
  matrix[N, Q1] prev_y0;
  matrix[N, Q2] prev_y1;
  
  matrix[N, P] X0;
  matrix[N, P] X1;
  matrix[N, Pm] X0m;
  matrix[N, Pm] X1m;
  
  int<lower=1> N1m;
  int<lower=1, upper=N> idx_mis1[N1m];
  int<lower=1> total_len;
}

parameters {
  vector<lower=0, upper=1>[K] delta;
  vector[P] beta;
  vector[Q1] phi1;
  vector[Q2] phi2;
  ordered[K - 1] cutpoints;

  vector[Pm] gamma1;
  vector[Q1] psi1;
  vector[Pm] gamma2;
  vector[Q2] psi2;
}

model {
  delta ~ beta(1, 1);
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
      real log_ol_p1 = ordered_logistic_lpmf(y1[i] | eta1, cutpoints);
      real log_p1 = (y1[i] == y0[i])
        ? log_sum_exp(log(delta[y0[i]]), log1m(delta[y0[i]]) + log_ol_p1)
        : log1m(delta[y0[i]]) + log_ol_p1;
      target += log_p1;
    }
    
    if (R1[i] == 1 && R2[i] == 1) {
      real eta2 = X1[i] * beta + prev_y1[i] * phi2;
      real log_ol_p2 = ordered_logistic_lpmf(y2[i] | eta2, cutpoints);
      real log_p2 = (y2[i] == y1[i])
        ? log_sum_exp(log(delta[y1[i]]), log1m(delta[y1[i]]) + log_ol_p2)
        : log1m(delta[y1[i]]) + log_ol_p2;
      target += log_p2;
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
      real log_ol_p1 = ordered_logistic_lpmf(y1[i] | eta1, cutpoints);
      real log_p1 = (y1[i] == y0[i])
        ? log_sum_exp(log(delta[y0[i]]), log1m(delta[y0[i]]) + log_ol_p1)
        : log1m(delta[y0[i]]) + log_ol_p1;
      
      log_lik[idx] = log_p1;
      idx += 1;
    }
    
    if (R1[i] == 1 && R2[i] == 1) {
      real eta2 = X1[i] * beta + prev_y1[i] * phi2;
      real log_ol_p2 = ordered_logistic_lpmf(y2[i] | eta2, cutpoints);
      real log_p2 = (y2[i] == y1[i])
        ? log_sum_exp(log(delta[y1[i]]), log1m(delta[y1[i]]) + log_ol_p2)
        : log1m(delta[y1[i]]) + log_ol_p2;
      
      log_lik[idx] = log_p2;
      idx += 1;
    }
  }
  
  for (j in 1:N1m) {
    int i = idx_mis1[j];
    if (bernoulli_rng(delta[y0[i]]) == 1) {
      y1_impute[j] = y0[i];
    } else {
      real eta1 = X0[i] * beta + prev_y0[i] * phi1;
      y1_impute[j] = ordered_logistic_rng(eta1, cutpoints);
    }
  }
}
