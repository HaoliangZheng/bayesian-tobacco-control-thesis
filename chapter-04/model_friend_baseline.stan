
functions {
    real binormal_cd(real z1, real z2, real rho) {
    if (z1 != 0 || z2 != 0) {
      real denom = abs(rho) < 1.0 ? sqrt((1 + rho) * (1 - rho)) : not_a_number();
      real a1 = (z2 / z1 - rho) / denom;
      real a2 = (z1 / z2 - rho) / denom;
      real product = z1 * z2;
      real delta = product < 0 || (product == 0 && (z1 + z2) < 0);
      return 0.5 * (Phi(z1) + Phi(z2) - delta) - owens_t(z1, a1) - owens_t(z2, a2);
    }
    return 0.25 + asin(rho) / (2 * pi());
  }
  
  real biprobit_lpdf(row_vector Y, real mu1, real mu2, real rho) {
    real q1;
    real q2;
    real w1;
    real w2;
    real rho1;
    
    q1 = 2*Y[1] - 1.0;
    q2 = 2*Y[2] - 1.0;
    
    w1 = q1*mu1;
    w2 = q2*mu2;
    
    rho1 = q1*q2*rho;
    return log(binormal_cd(w1, w2, rho1));
  }
}

data {
  int N;
  int P1;
  int P2;
  matrix[N,2] Y;                   // reported: [ever-smoking, ever-vaping]
  array[N] int<lower=0, upper=1> C2; // reported: current vaping (0/1). If Y[i,2]==0, this is ignored.
  matrix[N, P1] X1;
  matrix[N, P2] X2;
}

transformed data {
  matrix[N,2] Y20;
  matrix[N,2] Y21;
  for (i in 1:N){
    Y20[i] = [Y[i,1], 0];         // candidate: true ever-vape=0
    Y21[i] = [Y[i,1], 1];         // candidate: true ever-vape=1
  }
}

parameters {
  vector[P1] beta1;
  vector[P2] beta2;
  vector[P2] gamma2;             // probit coefficients for current vaping
  
  real<lower=-0.9999, upper=0.9999> rho;

  real<lower=0, upper=1> p_ever;  // ever-vaping reporting rate
  real<lower=0, upper=1> p_curr;  // current-vaping reporting rate (asked only if Y'_ever=1)
}

model {
  // ---- Priors ----
  beta1   ~ normal(0, 1);
  beta2   ~ normal(0, 1);
  gamma2  ~ normal(0, 1);

  p_ever  ~ beta(1, 1);
  p_curr  ~ beta(1, 1);

  // ---- Linear predictors ----
  vector[N] mu1 = X1 * beta1;      // ever smoking (truthful)
  vector[N] mu2 = X2 * beta2;      // ever vaping (latent)
  vector[N] etaC = X2 * gamma2;    // NEW: current vaping among true ever-vapers
  vector[N] prob_C  = Phi(etaC);      // NEW: probit to probability

  // ---- Likelihood ----
  for (i in 1:N) {
    // joint probabilities for (Y1, Y2) under the bivariate probit
    real lp0 = biprobit_lpdf(Y20[i] | mu1[i], mu2[i], rho); // true Y2=0
    real lp1 = biprobit_lpdf(Y21[i] | mu1[i], mu2[i], rho); // true Y2=1

    if (Y[i,2] == 1) {
      // Ever-vaping was reported "Yes" -> must have told truth on ever with prob p_ever
      if (C2[i] == 1) {
        // Case A: reported current = 1
        target += log(p_ever) + lp1
                  + log(prob_C[i]) + log(p_curr);
      } else {
        // Case B: reported current = 0
        target += log(p_ever) + lp1
                  + log_sum_exp(
                      log1m(prob_C[i]),
                      log(prob_C[i]) + log1m(p_curr)
                    );
      }
    } else {
      // Case C: reported ever = 0 (skip current question)
      // Either truly never OR ever but lied on ever; current is integrated out
      target += log_sum_exp(
        lp0,
        log1m(p_ever) + lp1
        );
    }
  }
}
