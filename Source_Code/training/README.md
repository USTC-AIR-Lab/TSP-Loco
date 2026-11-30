# Training

Run commands from `training/` in a separate environment from ROS deployment.

## Installation

Use Ubuntu 20.04, Python 3.8, CUDA 12.1, PyTorch 2.4.1, and NVIDIA Isaac Gym Preview 4 (installed separately).

```bash
conda create -n qrc-training python=3.8
conda activate qrc-training
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install -e /absolute/path/to/isaacgym/python
pip install -r requirements.txt
pip install -e rsl_rl
pip install -e legged_gym
```

Verify `urdfpy`, NumPy, and trimesh imports before training.

## Train and export

```bash
python legged_gym/legged_gym/scripts/train.py --task go2_qrc --experiment_name go2_qrc --run_name r2_run --headless
python legged_gym/legged_gym/scripts/train.py --task terrain_a --headless
python legged_gym/legged_gym/scripts/train.py --task terrain_d --headless
```

A uses 60% Static Ramps and D uses 60% Diagonal K-Rails; both also use 10% rough slope, 20% dense stumble, and 10% cross-slope stumble. Other tasks are listed in [envs/__init__.py](legged_gym/legged_gym/envs/__init__.py). Use distinct experiment names: checkpoints are saved under `legged_gym/logs/<experiment_name>/`.

To load your checkpoint and export its policy:

```bash
python legged_gym/legged_gym/scripts/play.py --task go2_qrc --experiment_name go2_qrc --load_run <run_directory_name> --checkpoint <iteration>
```

The export is saved to `legged_gym/logs/<experiment_name>/exported/policies/policy.pt`. `play.py` changes settings for visualization.


## Manuscript-related options

Append `--manuscript_commands` to a QRC or stairs training command to use the A–F target longitudinal ranges from the supplementary table. Auxiliary terrains retain their inherited samplers. Target commands use the listed fixed bounds from the start; auxiliary terrains keep their inherited speed curriculum.

Append `--no_contact_estimation` to train the no-contact ablation from scratch: privileged contact targets and the contact head are omitted. Use the same contact-estimation option and a compatible architecture when resuming or exporting.

`--resume --load_run <run_directory_name> --checkpoint <iteration>` loads the supplied checkpoint in the chosen experiment. For a warm start, use a compatible checkpoint and the same policy and observation architecture.

The four training robot URDF variants share identical visual meshes under `legged_gym/resources/robots/go2/dae`; keep that directory with the variants when copying training assets. Their geometry and inertial settings remain in each URDF.
