# Study path for a first research interview

Open [the shape chart](ARCHITECTURE.md) beside [the equations](MATH.md). Sketch one episode before opening the model. Ask at every step whether a quantity would exist on a camera-equipped robot at decision time.

## 1. Start with one trajectory

**data.py** defines the world, the only place where physics is known. Read ACCEL, step, render, generate and dataset in that order. Print generate()[1][0] to find the 20 impulses for one episode. Trace v′=0.7v+a, the clipped position and the disk equation. TensorDataset packages only RGB and action. The next file can learn from these without seeing state. Interview question — why split by episode? Adjacent images from the same trajectory share hidden conditions and can artificially inflate test accuracy. Independent episodes can still share individual images.

**tests/test_data.py** checks alignment and recomputes frames. Run python -m pytest -s tests/test_data.py to see action counts. Why also test hand-calculated collisions? Reusing the simulator to check itself can reproduce a bug. The hand cases anchor the convention that up decreases y.

## 2. Learn what one image tells you

**vision.py** turns one image into a code and back. Start at Vision.forward, then follow encode, center, appearance, decode and patch. Use the convolution sizing and brightness equations in MATH.md. Print Vision()(torch.zeros(1,3,32,32)).shape after importing torch and Vision. It returns one RGB image. Why preserve two explicit coordinates? They isolate translation and improve sample efficiency. The prior breaks for dark objects or clutter. A blank input can still decode a disk.

**tests/test_vision.py** locates a single bright pixel and checks the CNN receives a gradient through the decoder. Move that pixel to a new column and predict which coordinate changes. Why is checking output shape insufficient? A disconnected encoder can produce the right shape while learning nothing.

**train.py** is the training loop shared by every model. Follow reconstruction from [32,21,3,32,32] through flatten to 672 separate images, then weighted_error. Compare plain_reconstruction. In fit, inspect the two passes per epoch, loss times batch size, Adam updates, best validation and last checkpoint. Why multiply by batch size? The final validation batch has eight episodes, so averaging batch means equally would overweight them. Never load unrelated weights into the same run folder.

**tests/test_resume.py** trains on a shortened time axis then reloads the saved best model. Equal parameters establish restoration. What remains untested? Exact restart after a process dies in the middle of writing a file.

## 3. Add time and action

**dynamics.py** connects the trained visual code to Dynamics.forward, prediction_loss and rollout. Follow the GRU equations and draw two timelines, one using real histories and the other feeding back predictions. Why use hidden memory if position is known? A still image does not identify velocity. Why keep appearance fixed? This disk never changes identity. Articulated objects need a different model.

**tests/test_dynamics.py** exercises backward, optimizer updates, action masking and causal ordering. Run it with python -m pytest -q tests/test_dynamics.py. What should happen when only the last action changes? Only the last output can change. A nonzero action gradient alone cannot prove useful action sensitivity.

**run.py** wires training and evaluation together. Follow main from the argument parser to generate, fit and evaluate. The model seed resets before both GRUs. The dataset seed stays 42. Why? Changing only training randomness keeps the test problems paired. The CLI treats an output folder as one protocol. A different seed requires a different folder.

## 4. Challenge the result

**evaluate.py** converts open-loop predictions to metrics, contact sheets and CSVs. Read metrics, evaluate, compare_weights, strip and save_rows. Compare the first and last rows per model in results/scores.csv. Does a high PSNR guarantee a useful object? No. Most pixels are background. Read results/reconstruction.csv and weighting.csv alongside their foreground errors. The SSIM convention is specified in MATH.md.

**tests/test_metrics.py** uses a known three-column translation. Why does MSE equal 2/1024? One pixel disappears and another appears in each channel. Averaging over all channels cancels the factor of three.

**intervene.py** creates two histories identical through frame four, then uses repeated left or right impulses. In compare, follow commands[:,4:] into both simulator and rollout. Inspect results/branches.gif with results/branches.csv. Why compare to two references? A model could swap left and right and still predict the correct separation. Near-wall groups change composition each step.

## 5. Introduce uncertainty and control

**stochastic.py** separates variation in appearance from uncertainty about motion. Trace gaussian and kl before PatchVAE, vae_loss, RSSM.forward, rollout, rssm_loss and diagnose. Try comparing two sampled futures with the same prefix. The posterior can see the next observation during training. Why forbid it after the prefix? It would reveal the target. A small reconstruction error cannot rule out posterior collapse. Inspect results/vae.csv and rssm.csv. The latter uses mean rollouts and cannot establish distributional accuracy.

**tests/test_stochastic.py** checks identical Gaussians, a one-nat shift and gradients through both inference paths. Why test the prior? Only the prior can predict unseen steps. A successful shape check alone would miss a disconnected KL term.

**planning.py** calls the deterministic model many times. In shoot, flatten the episode and candidate indices, then restore them before minimizing cost per goal. In plan, inspect the real step after action selection. Compare episode 1801 with 1802 in results/planning.csv. Why discard three planned actions? Real feedback corrects imagined drift. Random shooting can miss useful sequences.

**tests/test_plan.py** constructs two hypothetical terminal images and a goal at x=8. The second plan must win. Does that prove control success? It verifies ranking only. Actual closed-loop success needs simulator trials.

## 6. Reproduce and defend

**setup.sh and requirements.txt** rebuild the CPU interpreter from its full inventory. Run bash setup.sh before activation on a fresh compatible cloud image. Which packages are mathematically essential? PyTorch supplies differentiation, NumPy supplies simulation. Pillow and Matplotlib support reporting. The pinned inventory also preserves previously provisioned scientific tools. CPU wheels must stay off Kaggle.

**notebook.py and notebooks/kaggle.ipynb** connect the same equations to a portable runtime. Run python notebook.py after changing a module. Read the visible source cells and follow the command output into the archive. Why avoid separate GPU implementations? Code drift would invalidate comparisons. **tests/test_notebook.py** checks syntax, notebook format and source equality. It cannot test CUDA hardware.

**README.md** gives the command sequence. **PROJECT_SPEC.md** fixes the question. **PLAN.md**, **AGENTS.md** and **PROGRESS.md** record execution rules and resumption. **EXPERIMENT_LOG.md** explains measurements, flags failures and identifies hardware. **ARCHITECTURE.md** maps dimensions, **MATH.md** derives operations and **WORLD_MODEL_FINAL_HANDOVER.txt** summarizes the defense. Treat results/*.log as epoch evidence and results/*.png as illustrations. The seed-specific CSVs use the same formulas. An illustration is a single example, never an estimate of population performance.

## Complete dry run

Take a white disk centered at (10,12) with true velocity (1,0). Action 4 is right. The simulator computes (1.7,0) and (11.7,12). The camera discretizes that new center. The exact velocity and position are hidden from the learner.

1. At the first frame, RGB [1,3,32,32] goes through 8×16×16 and 8×8×8 features. The 512 flattened numbers produce 62 bounded features. Brightness moments supply (10,12). The joined code has shape [1,64].
2. Duplicate the first position as previous. Difference is (0,0). Concatenate (10/31,12/31), that difference and embedding row 4. The single-step GRU receives [1,1,12] and zero memory [1,1,32].
3. The linear head returns two learned numbers. For illustration only, if they were (1.2,0), the predicted center would be (11.2,12), half a pixel short of the continuous reference. The actual loss compares to the rendered target centroid, which can differ from 11.7.
4. Keep the 62 appearance values, decode the 8×8 patch and sample it at the predicted center. Output is [1,3,32,32]. Training combines center and pixel losses. Backward updates the GRU, embedding and motion head. The visual model remains frozen.
5. In the experiment, repeat with real frames through frame four. After action four in time order (index 4, the fifth impulse), use predicted frame-five latent and carried memory. Continue to frame 20 for 16 forecasts. The blind arm replaces each ID by zero. Persistence copies frame four.
6. To plan, score 32 alternative four-step futures against the goal, execute one impulse and observe again. A real robot would also need perception under occlusion, action calibration and safety constraints.
