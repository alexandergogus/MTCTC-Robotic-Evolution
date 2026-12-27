
import numpy as np

from placement_geometry import (
    assess_stack_stability,
    plan_next_placement,
)


def test_single_cube():
    stable, margin, reason = assess_stack_stability(
        [(0.50, 0.0)]
    )
    assert stable
    print("Single cube:", reason)


def test_aligned_stack():
    stable, margin, reason = assess_stack_stability(
        [
            (0.50, 0.0),
            (0.50, 0.0),
            (0.50, 0.0),
        ]
    )
    assert stable
    print("Aligned stack:", reason)


def test_small_offset():
    stable, margin, reason = assess_stack_stability(
        [
            (0.50, 0.0),
            (0.505, 0.0),
            (0.510, 0.0),
        ]
    )
    assert stable
    print("Small offset:", reason)


def test_large_offset():
    stable, margin, reason = assess_stack_stability(
        [
            (0.50, 0.0),
            (0.52, 0.0),
            (0.54, 0.0),
        ]
    )
    assert not stable
    print("Large offset correctly rejected:", reason)


def test_next_placement():
    plan = plan_next_placement(
        tower_centers_xy=[
            (0.50, 0.0),
            (0.504, 0.002),
        ],
        default_target_xy=(0.50, 0.0),
    )

    assert np.allclose(plan.target_xy, (0.504, 0.002))
    assert plan.stable
    print("Next placement:", plan)


def test_bad_tower():
    plan = plan_next_placement(
        tower_centers_xy=[(0.52, 0.0)],
        default_target_xy=(0.50, 0.0),
    )

    assert not plan.stable
    print("Bad tower correctly rejected:", plan.reason)


if __name__ == "__main__":
    test_single_cube()
    test_aligned_stack()
    test_small_offset()
    test_large_offset()
    test_next_placement()
    test_bad_tower()

    print("\nAll 6 placement geometry tests passed.")
