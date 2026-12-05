"""SAC training for the pick task. Opens a live MuJoCo viewer (use --headless to disable)."""
import argparse
import os

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from env.arm_env import ArmEnv

p = argparse.ArgumentParser()
p.add_argument("--steps", type=int, default=300_000)
p.add_argument("--headless", action="store_true")
p.add_argument("--resume", default=None, help="path to a saved model .zip")
p.add_argument("--out", default="models")
args = p.parse_args()



class SuccessLog(BaseCallback):
    def __init__(self):
        super().__init__()
        self.wins = []

    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if done:
                self.wins.append(float(info.get("is_success", False)))
                if len(self.wins) % 20 == 0:
                    rate = sum(self.wins[-50:]) / len(self.wins[-50:])
                    print(f"episodes={len(self.wins)} steps={self.num_timesteps} success(last50)={rate:.2f}", flush=True)
        return True


os.makedirs(args.out, exist_ok=True)
env = Monitor(ArmEnv(render_mode=None if args.headless else "human"))
inner = env.unwrapped

if args.resume:
    model = SAC.load(args.resume, env=env, tensorboard_log="runs")
else:
    model = SAC("MlpPolicy", env, learning_rate=3e-4, buffer_size=300_000, batch_size=256,
                learning_starts=2_000, gamma=0.98, tau=0.02, train_freq=1, gradient_steps=1,
                policy_kwargs=dict(net_arch=[256, 256]), tensorboard_log="runs", verbose=0, device="cpu")


class ViewerGuard(BaseCallback):
    def _on_step(self):
        return inner.viewer_alive()


try:
    model.learn(args.steps, callback=[SuccessLog(), ViewerGuard(),
                                      CheckpointCallback(50_000, args.out, name_prefix="sac_arm")],
                reset_num_timesteps=not args.resume)
finally:
    model.save(os.path.join(args.out, "sac_arm_final"))
    print("saved", os.path.join(args.out, "sac_arm_final.zip"))
    env.close()
