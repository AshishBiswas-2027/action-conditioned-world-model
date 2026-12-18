# Predicting what a push will do

A single white disk moves under inertia. Five frames show its recent motion. Can a model predict the next 16 frames when given the future impulses?

**Yes, in this simulator.** Across two training seeds the action-conditioned GRU ended within 0.59–0.66 pixels on average. The same network with constant action input missed by about 6.95 pixels. These are open-loop predictions on 200 held-out episodes. The model uses a single-object visual centroid and a learned CNN appearance code. Real camera generalization remains untested.

![Mean forecast error by horizon for seed 42](results/error.png)

[Study guide](LEARNING_GUIDE.md) · [Architecture](ARCHITECTURE.md) · [Equations](MATH.md) · [Experiments](EXPERIMENT_LOG.md) · [Handover](WORLD_MODEL_FINAL_HANDOVER.txt)

## Reproduce on CPU

From the repository root on the configured Python 3.12 Linux cloud computer, run the following. Skip setup if the verified environment already exists.

```bash
cd experiments/action_conditioned_world_model
bash setup.sh
source /workspace/world-model-venv/bin/activate
python -m pytest -q
python run.py --folder runs/seed42 --seed 42 --vision 3 --epochs 10 --extra 3
python run.py --folder runs/seed43 --seed 43 --vision 3 --epochs 10 --extra 3
```

An interrupted run resumes from the last completed epoch with the same command. Use a fresh folder after code or settings changes. For a quick trial use --folder runs/quick --vision 1 --epochs 1 and omit --extra. Every run generates all episodes in memory. Generated outputs stay under the selected folder. The checked-in results are snapshots. Logs report model, epoch, training loss, validation loss and seconds. Absolute losses differ across objectives.

## Try a different future

![Same history with repeated left and right acceleration](results/branches.gif)

Left and right columns apply opposite impulses. Rows show simulator truth, the masked GRU and the action-conditioned GRU. In [the ordinary rollout](results/trajectory.png), time runs left to right and rows show truth, persistence, masked and conditioned predictions. [Reconstructions](results/reconstruction.png) pair originals above outputs.

## Kaggle

1. Download [kaggle.ipynb](notebooks/kaggle.ipynb) using GitHub's raw download. In Kaggle create a notebook and import that file.
2. Select a free GPU if available. The script uses cuda:0 or falls back to CPU. Leave internet off. Kaggle supplies its own Python libraries. Do not run setup.sh there.
3. Run All. Check the device line and epoch output. Save a version with outputs and download world_model_results.zip. For recovery attach the extracted archive as private input and set RESTORE to its seed_42 directory before running with the same settings in a fresh session.

The notebook's code cells ran locally on CPU. Kaggle and GPU execution remain unverified. CUDA sampling gradients can be nondeterministic.

## Attribution and scope

This AI-written experiment lives alongside [Datawhale Learn World Models](https://github.com/datawhalechina/learn-world-model). The upstream English notebooks p01–p06 informed the teaching progression, convolution sizing, recurrent inference and branching experiments. The upstream TypeScript notebook builder targets documentation. This independent Python pipeline embeds its own source for execution. All original course files and attribution remain unchanged. No user-run GPU results are included.
