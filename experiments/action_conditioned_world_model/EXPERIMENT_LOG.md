CPU development runs on two effective cores, 8 GiB cap. See requirements.txt for the verified Python 3.12.14 inventory.

## Protocol and provenance

Base 5ddc685264308442864bcf8af5e9910c22a14c8c. Simulator c2da8c6, CNN ff60e00, recurrent training e056904, metrics 0890537, interventions 3171d4d, Gaussian extensions cf14009, control 55c6cd2, combined workflow f483910. Seed 42 ran in stages. Seed 43 ran through the embedded notebook source on CPU with IPython display support in a temporary tool directory. Both use the full 2,000 episodes. These are short-budget CPU experiments, separate from future GPU work.

Dataset seed 42. First 1,600 episodes train, next 200 validate, last 200 test. Uniform independent impulses numbered 0–4 occurred 8026, 7990, 7984, 8099 and 7901 times. Initial positions uniform [2,29), velocities uniform [−1,1). There were 2,000 unique initial states. Every transition and raster was checked. No state input enters fitting. Each arm restarts from identical seed, uses the same shuffled batches of 32 and Adam at 0.003. Three epochs per image model and RSSM, ten per GRU. Lowest validation objective wins independently. Training plus validation epoch times sum to 111.21 s and 101.48 s respectively, excluding separate evaluation. See results/*.log and results/seed43/epochs.log.

|Training seed|Predictor|Step 1 px|Step 16 px|Step 16 MSE|
|---|---|---:|---:|---:|
|Both|Persistence|1.022|7.509|0.022568|
|42|Masked|0.786|6.949|0.022162|
|42|Conditioned|0.208|0.586|0.003729|
|43|Masked|0.788|6.954|0.022108|
|43|Conditioned|0.204|0.660|0.004183|

All six metrics by horizon are in scores.csv. The blind arm uses one embedding row. Matched nominal parameter counts therefore overstate its active capacity. Prediction differences survive masking, causal time checks and the paired branch intervention. The supplied future actions and built-in translation structure make this easier than unconstrained video prediction. Neither model sees the simulator velocity. The two runs share episodes, so they do not establish robustness across environments.

## Failures and ablations

* A black frame achieved MSE 0.01194 while missing every foreground pixel. At seed 42 plain vs weighted reconstruction MSE was 0.001205 vs 0.001600. Foreground MSE was 0.04705 vs 0.01362. Weighting helps the object at a background cost. Downstream use of weighted vision was fixed before this comparison.
* At step one opposite-action separation was 1.928 px in simulation, 1.936 conditioned and zero masked. Conditioned error near walls was 0.234 vs 0.207 elsewhere. By step 16 all branch pairs were near walls and conditioned error reached 1.039. Clipping can hide overshoot. Blank interior entries mean no qualifying pairs.
* The VAE had zero active appearance dimensions at both seeds with mean KL 1.022 and 1.232 nats. This suggests weak input dependence even with nonzero KL. A fixed disk has little appearance variation. RSSM prior-mean step-16 errors were 1.544 and 1.582 pixels. The smaller training budget and different objective preclude a general deterministic-versus-stochastic conclusion.
* MPC reached 18/32 and 21/32 goals versus 0/32 random at both seeds. The goals and random sequences were reused. In seed 42 episode 1801 finished 1.74 px away and 1802 missed at 3.72 px. Four-step terminal cost ignores braking beyond the horizon. No safety or transfer claim follows.
