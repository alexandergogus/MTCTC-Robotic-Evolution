from dataclasses import dataclass


@dataclass(frozen=True)
class MTCTCConfig:
    cubes_per_color: int = 6
    seed: int = 7

    image_width: int = 640
    image_height: int = 360
    camera_fovy_deg: float = 43.0

    table_top: float = 0.30
    cube_half: float = 0.025

    table_centers: tuple = (
        (0.50, -0.31),
        (0.50, 0.00),
        (0.50, 0.31),
    )
    table_half_size: tuple = (0.27, 0.135)

    settle_steps: int = 300
    move_steps: int = 360
    gripper_steps: int = 180
    stability_steps: int = 600
    max_episode_actions: int = 300
