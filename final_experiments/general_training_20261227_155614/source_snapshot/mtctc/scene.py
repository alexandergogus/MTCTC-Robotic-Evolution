from __future__ import annotations
import numpy as np
import mujoco
import mujoco_menagerie as menagerie
from .config import MTCTCConfig

COLORS = {"red": (0.92, 0.055, 0.045, 1.0), "green": (0.04, 0.78, 0.12, 1.0), "blue": (0.055, 0.20, 0.96, 1.0)}
COLOR_ORDER = ("red", "green", "blue")

def _id(model, typ, name):
    return int(mujoco.mj_name2id(model, typ, name))

def build_mtctc_model(cfg: MTCTCConfig):
    panda = menagerie.get("franka_emika_panda")
    spec = panda.spec("scene")
    hand = spec.body("hand")
    hand.add_site(name="tcp", pos=[0, 0, 0.12], size=[0.008], rgba=[1, 0, 0, 1])
    # Three physically separate work surfaces, all inside the Panda workspace.
    for i, (x, y) in enumerate(cfg.table_centers):
        table = spec.worldbody.add_body(name=f"table_{i}", pos=[x, y, cfg.table_top - 0.05])
        table.add_geom(name=f"table_surface_{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                       size=[cfg.table_half_size[0], cfg.table_half_size[1], 0.05],
                       rgba=[0.42, 0.43, 0.46, 1], friction=[1.0, 0.005, 0.0001])
    # Fixed overhead RGB camera. It is the agent's only source of scene information.
    spec.worldbody.add_camera(name="overview", pos=[0.50, 0.0, 1.85],
                              xyaxes=[1, 0, 0, 0, 1, 0], fovy=cfg.camera_fovy_deg)
    cube_names=[]
    for color in COLOR_ORDER:
        for k in range(cfg.cubes_per_color):
            name=f"cube_{color}_{k:02d}"
            body=spec.worldbody.add_body(name=name, pos=[0.5, 0, cfg.table_top+cfg.cube_half])
            body.add_freejoint(name=f"{name}_free")
            body.add_geom(name=f"{name}_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                          size=[cfg.cube_half]*3, mass=0.08, rgba=COLORS[color],
                          friction=[1.2, 0.01, 0.001], condim=4)
            cube_names.append((name,color,k))
    # Non-colliding visual markers indicate the three table workspaces to the evaluator.
    model=spec.compile()
    ids={
      "tcp":_id(model,mujoco.mjtObj.mjOBJ_SITE,"tcp"),
      "arm_joints":[_id(model,mujoco.mjtObj.mjOBJ_JOINT,f"joint{i}") for i in range(1,8)],
      "arm_actuators":[_id(model,mujoco.mjtObj.mjOBJ_ACTUATOR,f"actuator{i}") for i in range(1,8)],
      "gripper_actuator":_id(model,mujoco.mjtObj.mjOBJ_ACTUATOR,"actuator8"),
      "finger_joints":[_id(model,mujoco.mjtObj.mjOBJ_JOINT,"finger_joint1"),_id(model,mujoco.mjtObj.mjOBJ_JOINT,"finger_joint2")],
      "left_finger":_id(model,mujoco.mjtObj.mjOBJ_BODY,"left_finger"),
      "right_finger":_id(model,mujoco.mjtObj.mjOBJ_BODY,"right_finger"),
      "cubes":[]
    }
    for name,color,k in cube_names:
      jid=_id(model,mujoco.mjtObj.mjOBJ_JOINT,f"{name}_free")
      ids["cubes"].append({"name":name,"color":color,"index":k,
        "body":_id(model,mujoco.mjtObj.mjOBJ_BODY,name),
        "geom":_id(model,mujoco.mjtObj.mjOBJ_GEOM,f"{name}_geom"),
        "joint":jid,"qpos":int(model.jnt_qposadr[jid]),"dof":int(model.jnt_dofadr[jid])})
    return model,ids


def sample_layout(cfg: MTCTCConfig, seed: int):
    """Sample hidden cube states with non-overlapping initial positions."""
    rng = np.random.default_rng(seed)
    states = []

    for color in COLOR_ORDER:
        for k in range(cfg.cubes_per_color):
            table = int(rng.integers(0, 3))
            cx, cy = cfg.table_centers[table]

            position = None

            for _ in range(5000):
                x = cx + rng.uniform(-0.19, 0.19)
                y = cy + rng.uniform(-0.075, 0.075)

                candidate = np.array([x, y])

                overlaps = any(
                    np.linalg.norm(
                        candidate - np.asarray(s["position"][:2])
                    ) < 0.058
                    for s in states
                    if s["table"] == table
                )

                if not overlaps:
                    position = [
                        float(x),
                        float(y),
                        float(cfg.table_top + cfg.cube_half),
                    ]
                    break

            if position is None:
                raise RuntimeError(
                    f"Could not sample a non-overlapping cube: "
                    f"color={color}, index={k}, table={table}. "
                    "Increase the table area or reduce cube count."
                )

            yaw = float(rng.uniform(-np.pi, np.pi))

            states.append({
                "color": color,
                "table": table,
                "position": position,
                "yaw": yaw,
            })

    return states

