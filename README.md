# Bayesian Tobacco Control Thesis

This repository contains the R simulation and Stan code implementing the Bayesian models presented in Chapters 3–6 of my PhD thesis: 
**BAYESIAN MODELLING STRATEGIES FOR TOBACCO CONTROL SURVEILLANCE: APPLICATIONS TO SMOKING AND VAPING IN SINGAPORE**.

## 📂 Repository Structure

The code is organized by thesis chapters. Due to privacy regulations, raw data is not included. Only simulated data is provided.

### `chapter-03`
* **Focus**: Simulation study to validate the model performance and compare the mixing of Stan and Gibbs samplers in Chapter 3.
* **Files**:
    * `simulation_study_03.R`: Simulated data for Chapter 3.
    * `model_gibbs_sampler.R`: R code for the Gibbs sampler.
    * `model_stan_sampler.stan`: Stan code for the model in Chapter 3.

### `chapter-04`
* **Focus**: Simulation study to compare baseline and full models in Chapter 4.
* **Files**:
    * `simulation_study_04.R`: Simulated data for Chapter 4.
    * `model_friend_baseline.stan`: Stan code for the baseline model in Chapter 4.
    * `model_friend_full.stan`: Stan code for the full model in Chapter 4.

### `chapter-05`
* **Files**: Contains Stan code for the model in Chapter 5 (allow multi-year surveys and power prior).

### `chapter-06`
* **Files**: Contains Stan code for delta, PO and PPO models in Chapter 6.

---

## 🚀 Prerequisites

* R (>= 4.0.0)
* Stan (via `cmdstanr`)
* Required R packages: `tidyverse`, `MASS`, `TruncatedNormal`, `extraDistr`.


## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

**Author**: Zheng Haoliang
**Institution**: National University of Singapore
**Contact**: haoliang.zheng@u.nus.edu