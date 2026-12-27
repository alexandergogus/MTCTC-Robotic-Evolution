
import imageio.v3 as iio

from mtctc.config import MTCTCConfig
from mtctc.env import MTCTCEnv

env = MTCTCEnv(MTCTCConfig(seed=7), render=False)

try:
    rgb = env.observe_rgb()
    iio.imwrite("mtctc_rgb_seed7.png", rgb)
    print("Saved mtctc_rgb_seed7.png")
    print("Image shape:", rgb.shape)
finally:
    env.close()
