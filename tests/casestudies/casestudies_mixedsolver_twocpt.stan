// Source: charlesm93/MixedSolver (fTwoCpt / fTwoCpt_mixed Friberg-Karlsson 2-cpt PK/PD)
// URL: https://github.com/charlesm93/MixedSolver
// License: BSD-3-Clause (Copyright (c) 2017, Charles Margossian)
// Pure-Stan extraction using matrix_exp for linear 2-compartment PK dosing and
// ode_bdf for the coupled 5-state Friberg-Karlsson PD transit-compartment ODE.
functions {
  vector pk_two_cpt_step(real dt, vector x0, real CL, real Q, real VC, real VP, real ka) {
    real k10 = CL / VC;
    real k12 = Q / VC;
    real k21 = Q / VP;
    matrix[3, 3] K = rep_matrix(0.0, 3, 3);
    K[1, 1] = -ka;
    K[2, 1] = ka;
    K[2, 2] = -(k10 + k12);
    K[2, 3] = k21;
    K[3, 2] = k12;
    K[3, 3] = -k21;
    return matrix_exp(dt * K) * x0;
  }

  vector pd_feedback_ode(real t, vector y, real CL, real Q, real VC, real VP, real ka,
                         real MTT, real circ0, real alpha, real gamma,
                         vector pk0) {
    vector[3] pk = pk_two_cpt_step(t, pk0, CL, Q, VC, VP, ka);
    real conc = pk[2] / VC;
    real Edrug = alpha * conc / (1.0 + alpha * conc);
    real ktr = 4.0 / MTT;
    real prol = y[1] + circ0;
    real transit1 = y[2] + circ0;
    real transit2 = y[3] + circ0;
    real transit3 = y[4] + circ0;
    real circ = y[5] + circ0;
    vector[5] dydt;
    dydt[1] = ktr * prol * ((1.0 - Edrug) * pow(circ0 / circ, gamma) - 1.0);
    dydt[2] = ktr * (prol - transit1);
    dydt[3] = ktr * (transit1 - transit2);
    dydt[4] = ktr * (transit2 - transit3);
    dydt[5] = ktr * (transit3 - circ);
    return dydt;
  }
}
data {
  int<lower=1> nt;
  int<lower=1> nObsPK;
  int<lower=1> nObsPD;
  array[nObsPK] int<lower=1, upper=nt> iObsPK;
  array[nObsPD] int<lower=1, upper=nt> iObsPD;
  array[nt] real<lower=0> amt;
  array[nt] int<lower=1, upper=3> cmt;
  array[nt] int<lower=0, upper=1> evid;
  array[nt] real<lower=0> time;
  vector<lower=0>[nObsPK] cObs;
  vector<lower=0>[nObsPD] neutObs;
  real<lower=0> CLPrior;
  real<lower=0> CLPriorCV;
  real<lower=0> QPrior;
  real<lower=0> QPriorCV;
  real<lower=0> VCPrior;
  real<lower=0> VCPriorCV;
  real<lower=0> VPPrior;
  real<lower=0> VPPriorCV;
  real<lower=0> kaPrior;
  real<lower=0> kaPriorCV;
  real<lower=0> mttPrior;
  real<lower=0> mttPriorCV;
  real<lower=0> circ0Prior;
  real<lower=0> circ0PriorCV;
  real<lower=0> alphaPrior;
  real<lower=0> alphaPriorCV;
  real<lower=0> gammaPrior;
  real<lower=0> gammaPriorCV;
}
transformed data {
  vector[nObsPK] logCObs = log(cObs);
  vector[nObsPD] logNeutObs = log(neutObs);
}
parameters {
  real<lower=0> CL;
  real<lower=0> Q;
  real<lower=0> VC;
  real<lower=0> VP;
  real<lower=0> ka;
  real<lower=0> mtt;
  real<lower=0> circ0;
  real<lower=0> alpha;
  real<lower=0> gamma;
  real<lower=0> sigma;
  real<lower=0> sigmaNeut;
}
transformed parameters {
  vector[nt] cHat;
  vector[nt] neutHat;
  {
    vector[3] pk = rep_vector(0.0, 3);
    vector[5] pd = rep_vector(0.0, 5);
    for (i in 1:nt) {
      real dt = (i == 1) ? 0.0 : (time[i] - time[i - 1]);
      if (dt > 0.0) {
        array[1] vector[5] sol = ode_bdf(pd_feedback_ode, pd, 0.0, {dt},
                                         CL, Q, VC, VP, ka, mtt, circ0, alpha, gamma, pk);
        pd = sol[1];
        pk = pk_two_cpt_step(dt, pk, CL, Q, VC, VP, ka);
      }
      if (evid[i] == 1) {
        pk[cmt[i]] += amt[i];
      }
      cHat[i] = pk[2] / VC;
      neutHat[i] = pd[5] + circ0;
    }
  }
  vector[nObsPK] cHatObs = cHat[iObsPK];
  vector[nObsPD] neutHatObs = neutHat[iObsPD];
}
model {
  CL ~ lognormal(log(CLPrior), CLPriorCV);
  Q ~ lognormal(log(QPrior), QPriorCV);
  VC ~ lognormal(log(VCPrior), VCPriorCV);
  VP ~ lognormal(log(VPPrior), VPPriorCV);
  ka ~ lognormal(log(kaPrior), kaPriorCV);
  sigma ~ cauchy(0, 1);

  mtt ~ lognormal(log(mttPrior), mttPriorCV);
  circ0 ~ lognormal(log(circ0Prior), circ0PriorCV);
  alpha ~ lognormal(log(alphaPrior), alphaPriorCV);
  gamma ~ lognormal(log(gammaPrior), gammaPriorCV);
  sigmaNeut ~ cauchy(0, 1);

  logCObs ~ normal(log(cHatObs), sigma);
  logNeutObs ~ normal(log(neutHatObs), sigmaNeut);
}
generated quantities {
  array[nObsPK] real cObsPred;
  array[nObsPD] real neutPred;
  for (i in 1:nObsPK)
    cObsPred[i] = exp(normal_rng(log(cHatObs[i]), sigma));
  for (i in 1:nObsPD)
    neutPred[i] = exp(normal_rng(log(neutHatObs[i]), sigmaNeut));
}
