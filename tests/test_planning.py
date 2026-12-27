import unittest

from mtctc.planning import assign_colors


TABLE_CENTERS = [
    (0.50, -0.31),
    (0.50, 0.00),
    (0.50, 0.31),
]


class PlanningTests(unittest.TestCase):

    def test_diagonal_assignment(self):
        detections = []

        counts = [
            {"red": 5, "green": 1, "blue": 0},
            {"red": 1, "green": 5, "blue": 1},
            {"red": 0, "green": 1, "blue": 5},
        ]

        for table_index, table_counts in enumerate(counts):
            x, y = TABLE_CENTERS[table_index]

            for color, count in table_counts.items():
                for _ in range(count):
                    detections.append({
                        "color": color,
                        "position": [x, y, 0.325],
                    })

        assignment, observed_counts = assign_colors(
            detections,
            TABLE_CENTERS,
        )

        self.assertEqual(
            assignment,
            {
                "red": 0,
                "green": 1,
                "blue": 2,
            },
        )

    def test_multiple_colors_can_choose_same_table(self):
        detections = []

        counts = [
            {"red": 5, "green": 4, "blue": 3},
            {"red": 1, "green": 1, "blue": 1},
            {"red": 0, "green": 0, "blue": 0},
        ]

        for table_index, table_counts in enumerate(counts):
            x, y = TABLE_CENTERS[table_index]

            for color, count in table_counts.items():
                for _ in range(count):
                    detections.append({
                        "color": color,
                        "position": [x, y, 0.325],
                    })

        assignment, _ = assign_colors(
            detections,
            TABLE_CENTERS,
        )

        self.assertEqual(
            assignment,
            {
                "red": 0,
                "green": 0,
                "blue": 0,
            },
        )


if __name__ == "__main__":
    unittest.main()
