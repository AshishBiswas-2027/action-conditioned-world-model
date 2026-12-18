# Where the information flows

```mermaid
flowchart LR
  RGB --> Moments --> State
  RGB --> CNN --> State
  State --> Difference --> GRU
  Action --> Embedding --> GRU
  GRU --> Delta --> Predicted
  State --> Predicted
  Predicted --> Decoder --> Image
  Predicted -->|open loop| Difference
  Simulator -->|reference only| Evaluation
  Image --> Evaluation
```

## Low-level contracts

B counts episodes, T counts transitions and K counts known frames. Float images use RGB channels first and intensity in [0,1]. Dataset storage uses channels last and uint8. Actions are int64 indices. At training time B=32 and T=20.

|Stage|Per-example dimensions|Reason|
|---|---|---|
|Two stride-two convolutions|3×32×32 → 8×16×16 → 8×8×8|Local patterns with shared weights|
|Flatten and project|512 → 62|Bound appearance with tanh|
|Brightness moments|3×32×32 → 2|Retain translation explicitly|
|Concatenate|2+62 → 64|Visual latent|
|Difference and embedding|2+2+8 → 12|Location, observed motion, impulse|
|GRU and linear head|12 → 32 → 2|Predict displacement|
|Residual addition|2+62 → 64|Carry constant appearance|
|Patch generator|62 → 32 → 8×2×2 → 8×4×4 → 3×8×8|Decode local texture|
|Bilinear sampler|3×8×8 → 3×32×32|Translate patch onto canvas|

At training step t, the inputs include the true **image** at t. Targets use the image at t+1. The first difference is zero because no earlier frame exists. Sharing the frozen encoder prevents moving targets. Backpropagation through the unrolled GRU includes past hidden states. The frozen decoder still differentiates sampling coordinates. The clipping operation has zero slope outside the legal interval. This can impede recovery near walls.

At evaluation the first five images warm up memory. The model consumes actions 0–4 and retains only the last prediction, for frame 5. Actions 5–19 use imagined latents. No future image corrects drift. The known disk radius, dark background, fixed appearance and image-derived centroid make this a structured visual baseline. A cluttered scene or two disks would violate its assumptions.
Vision has 36,665 weights and biases. Both recurrent variants add 4,522 trainable parameters for 41,187 total. The blind arm only exercises one embedding row.

## Stochastic extension

```mermaid
flowchart LR
  Memory --> Cell
  Position --> Cell
  Motion --> Cell
  Impulse --> Cell
  Cell --> Prior
  Cell --> Posterior
  Evidence[Next visible displacement] --> Posterior
  Posterior -->|observed| Sample
  Prior -->|imagined| Sample
  Sample --> NextPosition --> PatchDecoder
  Sample -->|next step| Motion
  Cell -->|next step| Memory
```

The conditional VAE projects [B,62] to [B,124] and splits means and log variances. It reuses the patch decoder design. RSSM uses an independently trained transition and frozen deterministic vision. Its input [B,12] combines position, motion and embedding. Hidden [B,32] supplies prior [B,4]. Adding evidence gives [B,34] for posterior [B,4]. Two means and two log variances describe displacement. Stack predicted codes over time before decoding. Neither Gaussian model replaces the main matched comparison.
