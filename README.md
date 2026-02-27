

Solving a class of stochastic optimal control problems by physics-informed learning.

Zhe Jiao, Wantao Jia and Weiqiu Zhu

## Project Structure

- `main.py`: entry point for training, evaluation, plotting, and artifact export.
- `HJBPINN.py`: HJB PINN model definition and loss terms.
- `NN.py`: fully-connected subnetworks for value function `q` and control `u`.
- `utils.py`: data initialization and one-step training utility.
- `myFunctionforLBFGs.py`: L-BFGS optimization wrapper via TensorFlow Probability.
- `parameters.py`: experiment and network hyperparameters.
- `plotControlFocre.m`, `plotErrControl_mean.m`: optional MATLAB post-processing scripts.

## Requirements

Install dependencies from `requirements.txt`.

## Quick Start

1. Create and activate a Python environment (recommended Python 3.10 or 3.11).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run training:

```bash
python main.py
```

## What `main.py` Produces

During and after training, files are created under:

- `data/`
  - `training_log.txt`: Adam and L-BFGS training logs.
  - `loss.mat`: total and component losses (`loss`, `loss1`, `loss2`, `loss3`).
  - `trajectory.mat`, `trajectory_it.mat`: trajectory snapshots.
  - `valfun.mat`, `valfun_it.mat`: value function snapshots.
  - `control.mat`, `control_it.mat`, `control_ref.mat`: learned and reference controls.
  - `time.mat`: time grid.
- `saved/model_weights/net_weight`: trained model weights.
- Root-level figures: `u1.png`, `u2.png`, `u3.png`, `u4.png`, `v1.png`.

## Reproducibility Notes

- Random sampling is used for initial perturbation matrices and Brownian increments.
- If deterministic behavior is required, set random seeds for both NumPy and TensorFlow before model/grid creation.


## Typical Workflow

1. Edit values in `parameters.py`.
2. Run `python main.py`.
3. Inspect `.mat` outputs and generated plots.
4. (Optional) use MATLAB scripts for additional visualization.
