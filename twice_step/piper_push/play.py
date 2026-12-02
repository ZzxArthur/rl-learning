import time
import threading
import mujoco.viewer
from env import PiperPushEnv  # PiperPushEnv() -> env

env = PiperPushEnv()
observation, _ = env.reset(seed=42)
model = env.model
data = env.data
cumulative_reward = 0
control_dt = env.frame_skip * model.opt.timestep
terminated, truncated = False, False
viewer_threads_before = set(threading.enumerate())
with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        step_start = time.monotonic()
        action = env.action_space.sample()
        observation, reward, terminated, truncated, _ = env.step(action)
        cumulative_reward += reward
        viewer.sync()
        elapsed = time.monotonic() - step_start
        if control_dt > elapsed:
            time.sleep(control_dt - elapsed)
        if env.steps % 20 == 0:
            print(env.steps, reward, cumulative_reward)
        if terminated or truncated:
            break

print(f"总步数 {env.steps}，累计奖励 {cumulative_reward:.3f}，terminated={terminated}，truncated={truncated}")
env.close()
# 等窗口线程完成关闭，避免 MuJoCo 的 GLFW 退出竞争（官方 issue #3923）。
for thread in set(threading.enumerate()) - viewer_threads_before:
    thread.join()
