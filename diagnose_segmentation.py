import cv2
import numpy as np
import mujoco

from mtctc.env import MTCTCEnv


def main():
    env = MTCTCEnv(render=False)

    try:
        # Capture the ordinary RGB image.
        rgb = env.observe_rgb()

        # Temporarily switch the same renderer to segmentation mode.
        env.renderer.enable_segmentation_rendering()

        try:
            env.renderer.update_scene(env.data, camera="overview")
            segmentation = env.renderer.render().copy()
        finally:
            env.renderer.disable_segmentation_rendering()

        print("\nMUJOCO SEGMENTATION DIAGNOSTIC")
        print("=" * 55)
        print("RGB shape:", rgb.shape)
        print("Segmentation shape:", segmentation.shape)
        print("Segmentation dtype:", segmentation.dtype)

        geom_ids = segmentation[:, :, 0]
        object_types = segmentation[:, :, 1]

        expected_type = int(mujoco.mjtObj.mjOBJ_GEOM)

        print("Object types in image:", np.unique(object_types))
        print()

        # Every cube has its own geometry ID.
        cube_metadata = env.scene_ids["cubes"]

        visible_count = 0
        debug = rgb.astype(np.float32).copy()

        for index, meta in enumerate(cube_metadata):
            geom_id = meta["geom"]

            mask = (
                (geom_ids == geom_id)
                & (object_types == expected_type)
            )

            pixel_count = int(np.count_nonzero(mask))

            if pixel_count > 0:
                visible_count += 1

                # Give each instance a different debug color.
                color = np.array([
                    80 + (index * 67) % 176,
                    80 + (index * 97) % 176,
                    80 + (index * 131) % 176,
                ], dtype=np.float32)

                debug[mask] = (
                    0.45 * debug[mask] + 0.55 * color
                )

            print(
                f"{meta['name']:15s} "
                f"color={meta['color']:5s} "
                f"geom_id={geom_id:3d} "
                f"pixels={pixel_count:5d}"
            )

        print()
        print(f"Visible cube instances: {visible_count}/{len(cube_metadata)}")

        # Save images for visual inspection.
        cv2.imwrite(
            "segmentation_rgb.png",
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
        )

        debug = np.clip(debug, 0, 255).astype(np.uint8)

        cv2.imwrite(
            "segmentation_debug.png",
            cv2.cvtColor(debug, cv2.COLOR_RGB2BGR),
        )

        print("\nSaved:")
        print("  segmentation_rgb.png")
        print("  segmentation_debug.png")

    finally:
        env.close()


if __name__ == "__main__":
    main()
