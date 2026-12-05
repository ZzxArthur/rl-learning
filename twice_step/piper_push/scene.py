"""Build and display the fixed-start PiPER tabletop pushing scene."""

from pathlib import Path
import json
import time

import mujoco
import numpy as np

if __package__:
    from .workbench import TABLE_LENGTH_M, TABLETOP_Z_M, add_workbench
else:
    from workbench import TABLE_LENGTH_M, TABLETOP_Z_M, add_workbench


BLOCK_MASS_KG = 0.03642
BLOCK_SIZE_M = np.array([0.05, 0.05, 0.03])
BLOCK_CENTER_Z_M = TABLETOP_Z_M + BLOCK_SIZE_M[2] / 2
# 面对桌内，+Y 是正前方，+X 在右侧。两中心距基座前方均为 20 cm。
BLOCK_START_M = np.array([0.04, 0.20, BLOCK_CENTER_Z_M])
GOAL_POSITION_M = np.array([-0.04, 0.20, BLOCK_CENTER_Z_M])
GOAL_HALF_SIZE_M = 0.04
CONTACT_FRICTION = [0.5, 0.005, 0.0001]
CONTACT_SOLREF = [0.008, 1.0]
CONTACT_SOLIMP = [0.95, 0.99, 0.001, 0.5, 2.0]
PUSH_START_JOINTS_DEG = np.array([63.072407, 93.308845, -38.481207, 0.000041, 40.170948, -26.928120])
INITIAL_STATE_PATH = Path(__file__).resolve().with_name("initial_state.json")
# 照片中安装板前沿近似与前桌边齐平，第一轴取在 100 mm 宽板的中心。
BASE_TO_FRONT_M = 0.05
# 左右净距分别从安装板外边量起。横向暂按第一轴居于板中，单位为米。
BASE_TO_LEFT_M = (0.72 + (TABLE_LENGTH_M - 0.615)) / 2
TABLE_INWARD_YAW_DEG = 90.0  # 照片中夹爪朝桌内、肘部朝桌外，对应基座 +Y 指向桌内。


def build_scene(use_recorded_start=True, distance_sensors=False):
    directory = Path(__file__).resolve().parent
    spec = mujoco.MjSpec.from_file(str(directory.parents[1] / "assets/agilex_piper/scene.xml"))
    add_workbench(
        spec,
        base_to_front_m=BASE_TO_FRONT_M,
        base_to_left_m=BASE_TO_LEFT_M,
        inward_yaw_deg=TABLE_INWARD_YAW_DEG,
        friction=CONTACT_FRICTION,
        solref=CONTACT_SOLREF,
        solimp=CONTACT_SOLIMP,
    )
    # 原资产的薄碰撞盒未覆盖手指外形，推块时使用手指网格的凸包碰撞。
    for finger_name in ("link7", "link8"):
        for geom in list(spec.body(finger_name).geoms):
            if geom.type != mujoco.mjtGeom.mjGEOM_MESH:
                spec.delete(geom)
                continue
            geom.name = f"{finger_name}_contact_mesh"
            geom.contype = 1
            geom.conaffinity = 1
            geom.friction = CONTACT_FRICTION
            geom.solref = CONTACT_SOLREF
            geom.solimp = CONTACT_SOLIMP
    spec.body("link6").add_site(
        name="push_point", pos=[0, 0, 0.12003], size=[0.004, 0, 0], rgba=[0.9, 0.1, 0.1, 1],
    )

    spec.add_mesh(
        name="push_block_mesh",
        file=str(directory / "assets/push_block_50x50x30mm.stl"),
        scale=[0.001, 0.001, 0.001],
    )
    block = spec.worldbody.add_body(name="push_block", pos=BLOCK_START_M)
    block.add_freejoint(name="push_block_free")
    block.add_geom(
        name="push_block_collision",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="push_block_mesh",
        # STL 的原点在底面，平移后让 body 原点落在方块中心。
        pos=[0, 0, -BLOCK_SIZE_M[2] / 2],
        mass=BLOCK_MASS_KG,
        friction=CONTACT_FRICTION,
        solref=CONTACT_SOLREF,
        solimp=CONTACT_SOLIMP,
        rgba=[0.95, 0.45, 0.1, 1],
    )
    spec.worldbody.add_site(
        name="push_goal",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[*GOAL_POSITION_M[:2], TABLETOP_Z_M + 0.0005],
        size=[GOAL_HALF_SIZE_M, GOAL_HALF_SIZE_M, 0.0005],
        rgba=[0.1, 0.8, 0.2, 0.45],
    )
    if distance_sensors:
        # GPU 的同类传感器直接计算凸几何距离，不用点距离近似手指外形。
        for finger in (7, 8):
            spec.add_sensor(
                name=f"finger{finger}_block_distance", type=mujoco.mjtSensor.mjSENS_GEOMDIST,
                objtype=mujoco.mjtObj.mjOBJ_GEOM, objname=f"link{finger}_contact_mesh",
                reftype=mujoco.mjtObj.mjOBJ_GEOM, refname="push_block_collision", cutoff=1.0,
            )
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    if use_recorded_start and INITIAL_STATE_PATH.exists():
        recorded = json.loads(INITIAL_STATE_PATH.read_text())
        robot_qpos = np.asarray(recorded["robot_qpos"], dtype=np.float64)
        robot_ctrl = np.asarray(recorded["robot_ctrl"], dtype=np.float64)
        if robot_qpos.shape != (8,) or robot_ctrl.shape != (7,) or not (
            np.isfinite(robot_qpos).all() and np.isfinite(robot_ctrl).all()
        ):
            raise ValueError("initial_state.json 的 robot_qpos 须为 8 个有限值，robot_ctrl 须为 7 个有限值")
        data.qpos[:8] = robot_qpos
        data.ctrl[:7] = robot_ctrl
    else:
        data.qpos[:6] = np.deg2rad(PUSH_START_JOINTS_DEG)
        data.ctrl[:6] = data.qpos[:6]
    mujoco.mj_forward(model, data)
    return model, data


if __name__ == "__main__":
    import mujoco.viewer

    model, data = build_scene()
    if INITIAL_STATE_PATH.exists():
        print(f"已载入真机初始姿态 {INITIAL_STATE_PATH}。")
    print(f"方块质量 {BLOCK_MASS_KG * 1000:.2f} g，初始中心 {BLOCK_START_M * 100} cm。")
    print(f"目标中心 {GOAL_POSITION_M * 100} cm，绿色目标区边长 {GOAL_HALF_SIZE_M * 200:g} cm。")
    print(f"模型 nq={model.nq}，nv={model.nv}，nu={model.nu}。")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = (data.geom("tabletop").xpos + data.geom("tabletop_far").xpos) / 2
        viewer.cam.lookat[2] = -0.30
        viewer.cam.distance = 2.8
        viewer.cam.azimuth = TABLE_INWARD_YAW_DEG
        viewer.cam.elevation = -41
        while viewer.is_running():
            started = time.monotonic()
            mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)
            viewer.sync()
            time.sleep(max(0.0, model.opt.timestep - (time.monotonic() - started)))


# 本文件主要代码由 AI 助手完成。
