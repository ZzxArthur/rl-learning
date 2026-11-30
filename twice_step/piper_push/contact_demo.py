"""Validate finger contact with a fixed joint trajectory in MuJoCo."""

import argparse
import time

import mujoco
import numpy as np

if __package__:
    from .scene import build_scene, BLOCK_SIZE_M, GOAL_POSITION_M, GOAL_HALF_SIZE_M, PUSH_START_JOINTS_DEG
else:
    from scene import build_scene, BLOCK_SIZE_M, GOAL_POSITION_M, GOAL_HALF_SIZE_M, PUSH_START_JOINTS_DEG


# At y=20 cm, the upright fingers push the block toward negative base X.
PUSH_WAYPOINTS_DEG = np.vstack((PUSH_START_JOINTS_DEG, [
    [65.106387, 92.643456, -37.653821, 0.000027, 40.008947, -24.894129],
    [67.209138, 92.024186, -36.894392, 0.000011, 39.868783, -22.791366],
    [69.378235, 91.454470, -36.204844, -0.000005, 39.748949, -20.622257],
    [71.610339, 90.937747, -35.587047, -0.000022, 39.647872, -18.390140],
    [73.901153, 90.477394, -35.042784, -0.000040, 39.563958, -16.099312],
    [76.245403, 90.076634, -34.573710, -0.000058, 39.495642, -13.755048],
    [78.636856, 89.738451, -34.181323, -0.000077, 39.441436, -11.363580],
    [81.068374, 89.465499, -33.866928, -0.000097, 39.399992, -8.932048],
    [83.532004, 89.260012, -33.631605, -0.000116, 39.370154, -6.468403],
    [86.019117, 89.123732, -33.476184, -0.000136, 39.351013, -3.981275],
    [88.520568, 89.057839, -33.401222, -0.000156, 39.341944, -1.479808],
    [91.026895, 89.062914, -33.406992, -0.000176, 39.342639, 1.026535],
]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()

    model, data = build_scene(use_recorded_start=False)
    block_id = model.body("push_block").id
    block_velocity_index = int(model.joint("push_block_free").dofadr[0])
    finger_ids = {model.body("link7").id, model.body("link8").id}
    waypoints = np.deg2rad(PUSH_WAYPOINTS_DEG)
    viewer = None
    if not args.no_render:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(model, data)
        viewer.cam.lookat[:] = [0.00, 0.20, 0.06]
        viewer.cam.distance = 0.85
        viewer.cam.azimuth = 104
        viewer.cam.elevation = -25

    first_position = None
    contact_steps = 0
    peak_contact_force = 0.0
    max_tilt_deg = 0.0
    min_contact_distance = 0.0
    stable_steps = 0
    force = np.empty(6)
    try:
        for step in range(225):
            if viewer is not None and not viewer.is_running():
                break
            started = time.monotonic()
            # 25 cycles settle the cube, 150 cycles push, and 50 cycles hold.
            progress = np.clip((step - 25) / 149, 0.0, 1.0)
            interval = progress * (len(waypoints) - 1)
            index = min(int(interval), len(waypoints) - 2)
            fraction = interval - index
            data.ctrl[:6] = (1 - fraction) * waypoints[index] + fraction * waypoints[index + 1]

            for _ in range(20):
                mujoco.mj_step(model, data)
                finger_contact = False
                for contact_index, contact in enumerate(data.contact):
                    bodies = {int(model.geom_bodyid[contact.geom1]), int(model.geom_bodyid[contact.geom2])}
                    min_contact_distance = min(min_contact_distance, contact.dist)
                    if block_id in bodies and bodies & finger_ids:
                        finger_contact = True
                        mujoco.mj_contactForce(model, data, contact_index, force)
                        peak_contact_force = max(peak_contact_force, float(np.linalg.norm(force[:3])))
                contact_steps += int(finger_contact)

            mujoco.mj_forward(model, data)
            block_position = data.xpos[block_id].copy()
            block_rotation = data.xmat[block_id].reshape(3, 3)
            tilt_deg = float(np.rad2deg(np.arccos(np.clip(block_rotation[2, 2], -1, 1))))
            max_tilt_deg = max(max_tilt_deg, tilt_deg)
            if step == 24:
                first_position = block_position.copy()

            projected_half_size = np.abs(block_rotation[:2]) @ (BLOCK_SIZE_M / 2)
            inside = np.all(np.abs(block_position[:2] - GOAL_POSITION_M[:2]) + projected_half_size <= GOAL_HALF_SIZE_M)
            speed = float(np.linalg.norm(data.qvel[block_velocity_index:block_velocity_index + 3]))
            stable_steps = stable_steps + 1 if inside and speed < 0.01 and tilt_deg < 5 else 0
            if viewer is not None:
                viewer.sync()
                time.sleep(max(0.0, 20 * model.opt.timestep - (time.monotonic() - started)))

        final_position = data.xpos[block_id].copy()
        success = stable_steps >= 10 and contact_steps > 0 and min_contact_distance > -0.001
        print(f"方块最终中心 {(final_position * 100).round(3).tolist()} cm。", flush=True)
        if first_position is not None:
            print(f"实际位移 {((final_position - first_position) * 100).round(3).tolist()} cm。", flush=True)
        print(f"最终平面误差 {np.linalg.norm(final_position[:2] - GOAL_POSITION_M[:2]) * 1000:.2f} mm。", flush=True)
        print(f"最大倾斜 {max_tilt_deg:.3f}°，最大接触力 {peak_contact_force:.3f} N。", flush=True)
        print(f"手指接触物理步数 {contact_steps}，最大穿入 {-min_contact_distance * 1000:.3f} mm。", flush=True)
        print(f"整块进入目标区并稳定停留 {'通过' if success else '未通过'}。", flush=True)
        if viewer is not None:
            print("演示结束，窗口保留最终场景，关闭窗口即可退出。", flush=True)
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.04)
    finally:
        if viewer is not None:
            viewer.close()
    raise SystemExit(0 if success else 1)


# 本文件主要代码由 AI 助手完成。
