import os
import re

import gymnasium as gym
import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XML_PATH = os.path.join(ROOT, "xml", "ouput.xml")
MESH_DIR = os.path.abspath(os.path.join(ROOT, "..", "robotic_arm_description", "meshes"))

ARM_JOINTS = ["base_rotation_joint", "shoulder_joint", "elbow_joint", "gripper_joint"]
FINGER_GEOMS = ["jaw_link_collision", "forearm_link_collision"]
CUBE_HALF = 0.007


def _arm_xml():
    """ouput.xml holds two concatenated <mujoco> docs; use the first (fixed base)."""
    text = open(XML_PATH).read()
    text = text[: text.index("</mujoco>") + len("</mujoco>")]
    text = re.sub(r'file="[^"]*/meshes/', f'file="{MESH_DIR}/', text)
    return text


def build_model():
    spec = mujoco.MjSpec.from_string(_arm_xml())
    spec.option.timestep = 0.002

    # Servo-like position control. Raw motors (gear 1, unbounded) are far too strong for 10 g links.
    for act in spec.actuators:
        jnt = spec.joint(act.target)
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        act.gainprm[0] = 0.5
        act.biasprm[:3] = [0, -0.5, -0.02]
        act.ctrllimited = True
        act.ctrlrange = jnt.range
        act.forcelimited = True
        act.forcerange = [-0.2, 0.2]  # ~SG90 stall torque
    for jnt in spec.joints:
        jnt.damping = [0.01, 0, 0]
        jnt.armature = 1e-4

    world = spec.worldbody
    world.add_geom(
        name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0.6, 0.6, 0.01],
        rgba=[0.35, 0.37, 0.4, 1], contype=1, conaffinity=1, friction=[1, 0.01, 0.01],
    )
    cube = world.add_body(name="cube", pos=[0, -0.12, CUBE_HALF])
    cube.add_freejoint()
    cube.add_geom(
        name="cube_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[CUBE_HALF] * 3, mass=0.004,
        rgba=[0.9, 0.15, 0.15, 1], contype=1, conaffinity=1, friction=[1.5, 0.02, 0.01],
        solref=[0.005, 1], solimp=[0.99, 0.999, 1e-5, 0.5, 2],
    )
    # Camera for the viewer
    world.add_camera(
        name="overview", pos=[0.35, 0.35, 0.3], mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY,
        targetbody="cube",
    )
    world.add_light(pos=[0, 0, 1], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8])
    return spec.compile()


class ArmEnv(gym.Env):
    """Pick task: reach cube, close jaw on it, lift it 4 cm above the floor.

    Obs: joint pos/vel (8), cube pos (3), cube-tip vec (3), tip pos (3), finger-cube contacts (2),
         cube height (1)  -> 20
    Action: 4 values in [-1,1], delta on the position-servo targets.
    """

    metadata = {"render_modes": ["human"], "render_fps": 25}

    def __init__(self, render_mode=None, frame_skip=10, max_steps=200, action_scale=0.12):
        self.render_mode = render_mode
        self.model = build_model()
        self.data = mujoco.MjData(self.model)
        self.frame_skip = frame_skip
        self.max_steps = max_steps
        self.action_scale = action_scale

        m = self.model
        self.qadr = np.array([m.joint(j).qposadr[0] for j in ARM_JOINTS])
        self.vadr = np.array([m.joint(j).dofadr[0] for j in ARM_JOINTS])
        self.lo = m.actuator_ctrlrange[:, 0].copy()
        self.hi = m.actuator_ctrlrange[:, 1].copy()
        self.cube_qadr = m.jnt_qposadr[m.body("cube").jntadr[0]]
        self.cube_body = m.body("cube").id
        self.cube_geom = m.geom("cube_geom").id
        self.finger_ids = [m.geom(g).id for g in FINGER_GEOMS]
        self.jaw_body = m.body("jaw_link").id
        self.forearm_body = m.body("forearm_link").id
        self.jaw_geom = self.finger_ids[0]

        self.action_space = gym.spaces.Box(-1.0, 1.0, (4,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (20,), np.float32)
        self.viewer = None
        self.target = np.zeros(4)
        self.steps = 0

    # --- helpers ---
    def _tip(self):
        # grasp point: middle of the jaw mesh (jaw frame z 0.07 toward its tip)
        d = self.data
        R = d.xmat[self.jaw_body].reshape(3, 3)
        return d.xpos[self.jaw_body] + R @ np.array([0.0, 0.0, 0.07])

    def _contacts(self):
        hit = [0.0, 0.0]
        d = self.data
        for i in range(d.ncon):
            c = d.contact[i]
            pair = (c.geom1, c.geom2)
            if self.cube_geom in pair:
                other = pair[0] if pair[1] == self.cube_geom else pair[1]
                for k, g in enumerate(self.finger_ids):
                    if other == g:
                        hit[k] = 1.0
        return hit

    def _obs(self):
        d = self.data
        cube = d.xpos[self.cube_body]
        tip = self._tip()
        return np.concatenate([
            d.qpos[self.qadr], d.qvel[self.vadr], cube, cube - tip, tip,
            self._contacts(), [cube[2]],
        ]).astype(np.float32)

    # --- gym API ---
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        rng = self.np_random
        r = rng.uniform(0.09, 0.14)
        yaw = rng.uniform(-0.6, 0.6)
        x, y = r * np.sin(yaw), -r * np.cos(yaw)
        a = self.cube_qadr
        self.data.qpos[a:a + 3] = [x, y, CUBE_HALF]
        self.data.qpos[a + 3:a + 7] = [1, 0, 0, 0]
        self.target = np.clip(np.zeros(4), self.lo, self.hi)
        self.target[3] = self.hi[3] * 0.8  # start with open jaw
        self.data.ctrl[:] = self.target
        self.data.qpos[self.qadr] = self.target
        mujoco.mj_forward(self.model, self.data)
        for _ in range(20):
            mujoco.mj_step(self.model, self.data)
        self.steps = 0
        self._sync()
        return self._obs(), {}

    def step(self, action):
        action = np.clip(action, -1, 1)
        self.target = np.clip(self.target + self.action_scale * action * (self.hi - self.lo) / 2, self.lo, self.hi)
        self.data.ctrl[:] = self.target
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        self.steps += 1

        obs = self._obs()
        cube = self.data.xpos[self.cube_body]
        dist = np.linalg.norm(cube - self._tip())
        touch = self._contacts()
        lift = max(0.0, cube[2] - CUBE_HALF)
        grasped = touch[0] and touch[1] and lift > 0.005

        reward = -dist * 5.0 + 0.5 * np.exp(-dist / 0.03)
        reward += 0.5 * (touch[0] + touch[1])
        reward += 100.0 * lift
        if grasped:
            reward += 1.0
        success = lift > 0.04 and touch[0] > 0
        if success:
            reward += 20.0
        reward -= 0.01 * float(np.sum(np.square(action)))

        fell = np.linalg.norm(cube[:2]) > 0.4
        terminated = bool(success or fell)
        truncated = self.steps >= self.max_steps
        self._sync()
        return obs, float(reward), terminated, truncated, {"is_success": bool(success), "dist": float(dist)}

    # --- viewer (windowed, non-headless) ---
    def _sync(self):
        if self.render_mode == "human":
            self.render()

    def render(self):
        if self.render_mode != "human":
            return
        if self.viewer is None:
            import mujoco.viewer
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        if self.viewer.is_running():
            self.viewer.sync()

    def viewer_alive(self):
        return self.viewer is None or self.viewer.is_running()

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
