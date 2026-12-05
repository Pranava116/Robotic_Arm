# 4-DOF SG90 Robotic Arm — Description, Simulation & RL

ROS 2 robot description and MuJoCo reinforcement learning (SAC) workspace for a 4-DOF SG90-actuated robotic arm.

## MuJoCo Simulation Demo

![MuJoCo Simulation Demo](assets/sim.gif)

---

## Repository Structure

```text
.
├── assets/
│   └── sim.gif                    # MuJoCo simulation demo GIF
├── robotic_arm_description/       # ROS 2 URDF, meshes, RViz, and Gazebo/MoveIt launch files
│   ├── launch/
│   │   ├── python.launch.py       # RViz + robot_state_publisher + joint_state_publisher_gui
│   │   └── simulation.launch.py   # Gazebo + MoveIt 2 + RViz launch
│   ├── meshes/                    # STL CAD meshes for links and gripper jaw
│   ├── rviz/
│   │   └── robotic_arm.rviz
│   ├── urdf/
│   │   ├── robotic_arm.urdf
│   │   ├── robotic_arm_original.urdf
│   │   └── robotic_arm.mjcf
│   ├── world/
│   │   └── robotic_arm.sdf
│   ├── CMakeLists.txt
│   └── package.xml
└── robotic_arm_rl/                # MuJoCo + Gymnasium + Stable-Baselines3 SAC training
    ├── env/
    │   └── arm_env.py             # ArmEnv pick-and-lift Gymnasium environment
    ├── models/                    # Saved SAC checkpoints (e.g., sac_arm_final.zip)
    ├── xml/
    │   └── ouput.xml              # MuJoCo XML arm definition
    ├── main.py                    # Standalone MuJoCo passive viewer test
    ├── train.py                   # SAC training script
    └── eval.py                    # Trained policy evaluation in MuJoCo viewer
```

---

## Robot Specifications

The arm has 4 revolute joints driven by SG90-class position servos (stall torque modeled at `±0.2 Nm` in MuJoCo, `0.1765 Nm` effort in URDF):

| Joint | Axis | Range (rad) |
| :--- | :---: | :--- |
| `base_rotation_joint` | Z | `[-1.5708, 1.5708]` |
| `shoulder_joint` | X | `[-1.5708, 1.5708]` |
| `elbow_joint` | X | `[-1.5708, 1.5708]` |
| `gripper_joint` | X | `[0.0, 1.0472]` |

---

## MuJoCo Reinforcement Learning (`robotic_arm_rl`)

### Environment (`ArmEnv`)

- **Task:** Reach a 14 mm cube spawned in front of the arm (`r ∈ [0.09, 0.14] m`, `yaw ∈ [-0.6, 0.6] rad`), grasp it between `jaw_link` and `forearm_link`, and lift it more than `4 cm` above the floor.
- **Observation space (`20`):** Joint positions (`4`), joint velocities (`4`), cube position (`3`), cube-to-tip vector (`3`), gripper tip position (`3`), finger-cube contact flags (`2`), and cube height (`1`).
- **Action space (`4`):** Continuous values in `[-1, 1]` applied as scaled deltas (`action_scale=0.12`) to the position-servo joint targets.
- **Algorithm:** Soft Actor-Critic (`SAC`, `MlpPolicy`, `[256, 256]`) via `stable-baselines3`.

### Setup

```bash
cd robotic_arm_rl
python3 -m venv venv
source venv/bin/activate
pip install mujoco gymnasium stable-baselines3 tensorboard
```

### Run MuJoCo Viewer Check

```bash
cd robotic_arm_rl
python3 main.py
```

### Train

Trains with a live MuJoCo viewer by default (pass `--headless` to disable rendering):

```bash
cd robotic_arm_rl
python3 train.py --steps 300000 --headless
```

Resume from a saved checkpoint:

```bash
python3 train.py --resume models/sac_arm_50000_steps.zip --steps 300000 --headless
```

Checkpoints are saved every `50,000` steps to `models/`, and TensorBoard logs are written to `runs/`:

```bash
tensorboard --logdir runs
```

### Evaluate

Runs the trained policy (`models/sac_arm_final.zip` by default) in the MuJoCo viewer:

```bash
cd robotic_arm_rl
python3 eval.py
# Or specify a checkpoint:
python3 eval.py models/sac_arm_50000_steps.zip
```

---

## ROS 2 Description (`robotic_arm_description`)

Build the package inside a ROS 2 colcon workspace (with this repository cloned into `src/`):

```bash
colcon build --packages-select robotic_arm_description
source install/setup.bash
```

Visualize the URDF with joint sliders in RViz:

```bash
ros2 launch robotic_arm_description python.launch.py
```

> **Note:** `simulation.launch.py` launches Gazebo, `ros_gz_bridge`, MoveIt 2 (`move_group`), and RViz, and requires the `robotic_arm_movit_configs` package in the workspace.
