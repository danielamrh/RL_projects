# dex_manip_rl — Dexterous Grasping from Human Demonstrations

Teach a simulated **Allegro Hand** to grasp and lift a cube, starting from your own hand movements recorded with a laptop webcam.

The pipeline combines imitation learning and reinforcement learning:

```
Webcam ──► MediaPipe hand landmarks ──► Retargeting ──► Behavioral Cloning ──► SAC fine-tuning
          (21 × 3 per frame)            (16 joint       (MLP warm-start)       (MuJoCo, reward
                                         angles)                                 for grasp + lift)
```

Demonstrations give the policy a sensible starting point (closing the fingers around an object), and SAC then refines it through trial and error in simulation.

## Repository structure

```
dex_manip_rl/
├── scripts/
│   └── build_allegro_xml.py   # Adds table + cube to the Allegro Hand model from MuJoCo Menagerie
├── src/
│   ├── capture.py             # Records hand landmarks from the webcam (MediaPipe)
│   ├── retarget.py            # Converts landmarks → Allegro joint angles
│   ├── env.py                 # Gymnasium environment: Allegro Hand + cube in MuJoCo
│   ├── bc_train.py            # Behavioral Cloning on retargeted demos
│   └── rl_finetune.py         # SAC training, optionally warm-started from the BC policy
└── requirements.txt
```

## Installation

```bash
git clone https://github.com/danielamrh/RL_projects.git
cd RL_projects/dex_manip_rl
pip install -r requirements.txt

# Allegro Hand model
git clone https://github.com/google-deepmind/mujoco_menagerie.git
```

Requirements: Python 3.9+, MuJoCo ≥ 3.0, Gymnasium, Stable-Baselines3 ≥ 2.0, PyTorch, MediaPipe, OpenCV. A webcam is only needed for recording demonstrations.

## Usage

### 1. Build the scene

```bash
python scripts/build_allegro_xml.py --out assets/allegro_cube.xml
```

This inserts a table and a 5 cm cube into `mujoco_menagerie/wonik_allegro/left_hand.xml`. The resulting XML is written **next to the Menagerie file** (`mujoco_menagerie/wonik_allegro/allegro_cube.xml`) so that the mesh paths resolve. `assets/allegro_cube.xml` only contains the path to that file. Pass the real XML path to the scripts below.

### 2. Record demonstrations

```bash
python src/capture.py --out data/demos/demo_01.npy --seconds 10
```

Mime a grasp in front of the webcam. Each frame stores 21 landmarks × (x, y, z) → array of shape `(T, 63)`. Press `Q` to stop early. Record several demos (`demo_01`, `demo_02`, …).

### 3. Retarget to the Allegro Hand

```bash
python src/retarget.py --demo data/demos/demo_01.npy --out data/demos/joints_01.npy
```

For each finger, the bend angles at MCP, PIP and DIP are computed from the landmark chain and clipped to the Allegro joint limits. Output shape: `(T, 16)`.

### 4. Behavioral Cloning

```bash
python src/bc_train.py \
    --demos  "data/demos/joints_*.npy" \
    --xml    mujoco_menagerie/wonik_allegro/allegro_cube.xml \
    --out    checkpoints/bc_policy.pt \
    --epochs 100
```

The retargeted joint trajectories are played back in the environment to collect `(observation, action)` pairs. An MLP (2 × 256, ReLU, Tanh output) is then trained with MSE loss. The architecture matches the SAC actor, so the weights can be transferred directly.

### 5. SAC fine-tuning

```bash
python src/rl_finetune.py \
    --xml        mujoco_menagerie/wonik_allegro/allegro_cube.xml \
    --bc_policy  checkpoints/bc_policy.pt \
    --save_dir   checkpoints/ \
    --timesteps  500000
```

The BC weights are copied into the SAC actor (`latent_pi` + `mu`). Training uses `VecNormalize` for observations and rewards. A checkpoint is saved every 50k steps. Without `--bc_policy`, SAC trains from scratch, which is a useful baseline for comparison.

## Environment details

| | |
|---|---|
| **Observation (35)** | 16 joint positions + 4 fingertip positions (4 × 3) + cube position (3) + cube quaternion (4) |
| **Action (16)** | Absolute target joint angles, normalized to [-1, 1] and mapped onto the Allegro joint limits |
| **Reward** | `−mean(fingertip–cube distance) + 10 · cube height gain + 0.01` |
| **Termination** | Cube lifted more than 5 cm above its start height |
| **Reset** | Cube XY position randomized by ±2 cm |

## Known limitations

- **Retargeting is simplified:** lateral finger spread and the thumb's rotation/spread joints are set to 0. Only flexion is transferred. The thumb therefore cannot oppose properly, which limits grasp quality from demos alone.
- **Monocular depth:** MediaPipe's z coordinate is only a relative estimate, so bend angles from a single webcam are noisy.
- **Open-loop demos:** during BC data collection the demo is replayed without checking whether it actually reaches the cube. Demos that miss the cube still produce training data.
- **Name dependencies:** `env.py` expects joints `joint_0 … joint_15`, fingertip bodies `index_tip`, `middle_tip`, `ring_tip`, `thumb_tip`, a body `cube` and a free joint `cube_free`. If the Menagerie model uses different names, adjust `_find_ids()` or the XML.
- **Reward:** there is no explicit contact or grasp-stability term yet, so the policy may push the cube instead of grasping it.

## Possible next steps

- Retarget via fingertip inverse kinematics instead of joint angles (including spread and thumb opposition)
- Contact-based reward terms (number of fingers touching the cube, force closure)
- Domain randomization (cube size, mass, friction)
- Compare SAC from scratch vs. BC warm-start (success rate, sample efficiency)
- DAPG / demo-augmented RL instead of plain weight initialization

## Results

_TODO: success rate, learning curves (BC warm-start vs. scratch), rollout video._
