"""Independent small-instance checks of minimax costs and FIFO behavior."""
import heapq
import unittest

import numpy as np

from experiments.opf_profile import make_dataset, profile_opf


def scalar_reference(points, labels, prototypes):
    n = len(points)
    cost, pred, assigned = [float("inf")]*n, [-1]*n, [-1]*n
    queue = []
    ticket = 0
    for p in prototypes:
        cost[p], assigned[p] = 0., int(labels[p])
        heapq.heappush(queue, (0., ticket, int(p)))
        ticket += 1
    done = set()
    while queue:
        cs, _, s = heapq.heappop(queue)
        if s in done or cs != cost[s]:
            continue
        done.add(s)
        for t in range(n):
            if t == s or cost[t] <= cs:
                continue
            distance = sum((float(a)-float(b))**2 for a, b in zip(points[s], points[t]))
            tentative = max(cs, distance)
            if tentative < cost[t]:
                cost[t], pred[t], assigned[t] = tentative, s, assigned[s]
                heapq.heappush(queue, (tentative, ticket, t))
                ticket += 1
    return cost, pred, assigned


class ProfileTests(unittest.TestCase):
    def test_costs_against_bottleneck_floyd_warshall(self):
        # Integer coordinates avoid differing float reduction order in equality tests.
        rng = np.random.default_rng(42)
        for _ in range(8):
            points = rng.integers(-10, 11, size=(12, 2))
            labels = np.arange(12) % 3
            prototypes = [0, 4, 8]
            result = profile_opf(points, labels, prototypes)
            matrix = np.sum((points[:, None, :]-points[None, :, :])**2, axis=2)
            for k in range(len(points)):
                matrix = np.minimum(matrix, np.maximum(matrix[:, k, None], matrix[k, None, :]))
            np.testing.assert_array_equal(result.costs, matrix[prototypes].min(axis=0))
            reference = scalar_reference(points, labels, prototypes)
            for actual, expected in zip((result.costs, result.predecessors, result.labels), reference):
                np.testing.assert_array_equal(actual, expected)
            self.assertEqual(result.summary["sources_processed"], 12)
            self.assertEqual(result.summary["positions_examined"], 144)
            self.assertEqual(result.summary["total_improvements"], result.update_counts.sum())
            self.assertEqual(result.summary["queue_pushes"], 3+result.update_counts.sum())
            self.assertEqual(result.summary["stale_heap_pops"], result.summary["decrease_keys"])

    def test_repeated_improvements(self):
        result = profile_opf([[0, 0], [10, 0], [6, 0], [3, 0]], [0]*4, [0])
        np.testing.assert_array_equal(result.costs, [0, 16, 9, 9])
        np.testing.assert_array_equal(result.update_counts, [0, 3, 2, 1])
        self.assertEqual([r["improvements"] for r in result.steps], [3, 2, 1, 0])

    def test_no_improvements_still_has_query_proxy(self):
        result = profile_opf([[0, 0], [1, 0], [2, 0]], [0, 1, 2], [0, 1, 2])
        self.assertEqual(result.summary["total_improvements"], 0)
        self.assertEqual(result.summary["distance_evaluations"], 0)
        self.assertAlmostEqual(result.summary["query_proxy"], 3*np.sqrt(3))

    def test_reproducible_dataset(self):
        for family in ("separated", "overlapping", "elongated"):
            first = make_dataset(32, family, 4, 2)
            second = make_dataset(32, family, 4, 2)
            for a, b in zip(first, second):
                np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
