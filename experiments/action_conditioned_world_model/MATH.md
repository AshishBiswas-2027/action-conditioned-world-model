# From physics to predictions

Read B as batch size. Coordinates are ordered x then y. All errors below use the same [0,1] intensity scale.

## Simulator and visible features

For a two-component velocity v and action vector a, compute v′ = 0.7v + a and u = p + v′. Clip u into [2,29] componentwise to obtain p′. Set v′ to zero on each clipped axis. For x=28.8, vx=1 and a right impulse, the proposed x=30.5 becomes 29 and vx becomes zero. Zero impulse would still give a proposed 29.5. The model sees the raster mask 1[(x−px)²+(y−py)² ≤ 4]. Multiple continuous states can give the same mask.

In vision.center, brightness b is the channel mean. The x coordinate is Σ xb / Σ b across pixels and likewise for y. Equal bright pixels at columns 4 and 6 give 5. A blank frame returns (15.5,15.5) by convention. Never interpret that fallback as successful detection.

## Image compression

A PyTorch convolution actually computes cross-correlation. For each output channel and location (i,j), sum weight[c,u,v] times image[c,2i+u−1,2j+v−1] over input channels and kernel offsets, then add bias. Zero padding supplies outside values. Output length floor((n+2p−k)/s)+1 gives 16 for n=32, p=1, k=4, s=2. ReLU keeps max(0,x). Flatten combines channel and spatial indices without mixing examples. A linear layer computes Wx+b. Tanh bounds the 62 appearance values. This bottleneck and the two measured coordinates form latent z.

The decoder reverses spatial sizing using (n−1)s−2p+k. A transposed convolution distributes each input through a learned kernel and sums overlapping contributions. It is not an inverse. Sigmoid 1/(1+exp(−x)) maps intensities into (0,1). The sampling grid subtracts the center from every output pixel and divides by four. Bilinear interpolation weights four neighbors by fractional distance. Halfway between intensities 0 and 1 gives 0.5. This makes position differentiable almost everywhere.

## Dynamics and learning

Concatenating position/31, finite difference and an 8-vector embedding creates input x. Embedding is learned row selection by integer action. PyTorch's GRU uses reset r, update u and candidate n, with separate learned affine maps A and B for each gate.

    r = sigmoid(Ar(x) + Br(h))
    u = sigmoid(Au(x) + Bu(h))
    n = tanh(An(x) + r ⊙ Bn(h))
    h′ = u ⊙ h + (1−u) ⊙ n

The symbol ⊙ means componentwise product. If u=0.8, h=1 and n=0 the new memory is 0.8. Dynamics.motion converts h′ to displacement. Add it to the measured or imagined position, clip and retain appearance. After the prefix each prediction feeds the next prediction. Errors can accumulate even if each one-step estimate is accurate.

With target y and prediction f, weighted_error averages (1+4y)(f−y)². A white pixel predicted as 0.5 costs 1.25 before averaging. A black pixel predicted as 0.5 costs 0.25. The GRU objective adds mean squared visual center error and ten times this image error. Only two latent components change. Pixel-derived targets never use simulator velocity. Validation follows the same teacher-forced objective, which can rank models differently from rollout error.

Backward accumulates derivatives by the chain rule. For (w−3)² at w=1 the gradient is −4. Adam updates exponentially smoothed gradients m and squared gradients v with decay 0.9 and 0.999, bias-corrects each by dividing by 1−decay^step and subtracts 0.003 m̂/(√v̂+1e−8). Clearing gradients separates batches. Detach breaks the gradient path, so tests detach and clone weights for comparison but training retains the recurrent path.

## Conditional VAE and recurrent uncertainty

Given the visible center c, PatchVAE learns q(z|image) with 62 independent Gaussian coordinates. Log variance l gives standard deviation exp(l/2). Draw z=μ+exp(l/2)ε for standard normal ε. Randomness enters through ε so μ and l remain differentiable. For μ=2, variance=4 and ε=−0.5 the sample equals 1.

The evidence lower bound is E_q log p(image|z,c) − KL(q||p). With independent unit-variance Gaussian pixels, training minimizes half the summed squared residual plus KL to a standard normal, ignoring constants. Each image gets one draw. Validation substitutes the posterior mean, a proxy that does not estimate the expectation. Conditioning supplies location directly. If all objects look alike the decoder may ignore z. Inspect mean KL and count dimensions with across-image variance of μ above 0.01.

For posterior (q,lq) and prior (m,lp), the diagonal Gaussian KL sums
0.5[lp−lq+exp(lq−lp)+(q−m)²exp(−lp)−1] across dimensions. Identical distributions give zero. Two unit-variance coordinates each shifted by one give one nat.

RSSM.cell maps the previous stochastic displacement, current position and action to h′ [B,32]. The prior maps h′ to four values for two means and two log variances. The posterior also sees the next visual difference [B,2]. The sampled displacement updates the position and feeds the next recurrent step. During observation, real image centers correct position. During imagination only the prior remains. Training uses 100 times weighted pixel loss plus 0.05 times average transition KL, a regularized objective distinct from the conditional VAE likelihood. Evaluation uses mean displacements. Sampling is available but calibration was not tested.

## Reading scores and planning

* MSE averages squared errors. MAE averages absolute errors. For residuals 0 and 0.2 these are 0.02 and 0.1. PSNR = −10 log10(MSE) dB, about 16.99 here, and infinite at exact agreement.
* SSIM averages [(2μxμy+C1)/(μx²+μy²+C1)] [(2cov(x,y)+C2)/(var(x)+var(y)+C2)] over channels, examples and valid 7×7 windows. C1=0.0001 and C2=0.0009. Local means compare brightness and population covariance compares structure.
* Foreground MSE uses only target values above 0.5. Extra predicted objects can escape that penalty. Always read global scores too.
* Position error averages √(Δx²+Δy²) between image centers. A (3,4) difference costs five pixels. Branch separation uses the same distance between two predictions. Large separation alone can indicate a wrong direction, so check error against simulator branches.
* Random shooting minimizes terminal distance over 32 sampled four-action sequences. Execute only the first action, observe, then solve again. The final task score uses the true continuous center and a two-pixel tolerance after 12 steps. This differs deliberately from measuring visual forecasts.
