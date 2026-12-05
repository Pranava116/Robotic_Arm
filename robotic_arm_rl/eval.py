"""Watch a trained policy in the MuJoCo viewer."""
import sys
import time

from stable_baselines3 import SAC

from env.arm_env import ArmEnv

path = sys.argv[1] if len(sys.argv) > 1 else "models/sac_arm_final.zip"
env = ArmEnv(render_mode="human")
model = SAC.load(path, device="cpu")
obs, _ = env.reset()
wins = n = 0
while env.viewer_alive():
    act, _ = model.predict(obs, deterministic=True)
    obs, r, term, trunc, info = env.step(act)
    time.sleep(0.02)
    if term or trunc:
        n += 1
        wins += info["is_success"]
        print(f"episode {n}: success={info['is_success']} total {wins}/{n}", flush=True)
        obs, _ = env.reset()
env.close()
