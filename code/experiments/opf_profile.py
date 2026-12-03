"""Instrumented complete-graph minimax OPF; distances are evaluated on demand."""
from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass

import numpy as np


FAMILIES = ("separated", "overlapping", "elongated")


@dataclass
class Profile:
    costs: np.ndarray
    predecessors: np.ndarray
    labels: np.ndarray
    update_counts: np.ndarray
    steps: list[dict]
    summary: dict


def make_dataset(n: int, family: str, seed: int, prototypes_per_class: int = 1):
    """Three balanced classes in 2D; prototypes are supplied, not found by MST."""
    if family not in FAMILIES:
        raise ValueError(f"Unknown family: {family}")
    if prototypes_per_class < 1 or n // 3 < prototypes_per_class:
        raise ValueError("Each class needs at least prototypes_per_class samples")
    rng = np.random.default_rng(np.random.SeedSequence([seed, FAMILIES.index(family), n]))
    labels = np.arange(n) % 3
    if family == "separated":
        centers = np.array([[-6., 0.], [6., 0.], [0., 10.]])
        points = rng.normal(size=(n, 2)) * .7 + centers[labels]
    elif family == "overlapping":
        centers = np.array([[-1., 0.], [1., 0.], [0., 1.]])
        points = rng.normal(size=(n, 2)) * 1.3 + centers[labels]
    else:
        # Parallel elongated classes with different densities and overlap.
        scales = np.array([[3., .15], [2., .5], [4., .25]])
        centers = np.array([[0., -1.], [0., 0.], [0., 1.]])
        points = rng.normal(size=(n, 2)) * scales[labels] + centers[labels]
    prototypes = np.concatenate([
        rng.choice(np.flatnonzero(labels == c), prototypes_per_class, replace=False)
        for c in range(3)
    ])
    return points, labels, prototypes


def profile_opf(points, true_labels, prototypes) -> Profile:
    """Algorithm 1 with FIFO ties and lazy deletion in a classical binary heap.

    Squared Euclidean distances preserve all minimax order comparisons. The
    filter and the distances for one source are vectorized, but every examined
    position and computed distance is counted. No N-by-N matrix is allocated.
    """
    points = np.asarray(points, dtype=float)
    true_labels = np.asarray(true_labels, dtype=int)
    prototypes = np.asarray(prototypes, dtype=int)
    if points.ndim != 2 or len(points) == 0 or not np.isfinite(points).all():
        raise ValueError("points must be a nonempty finite 2D array")
    n = len(points)
    if len(true_labels) != n or not len(prototypes):
        raise ValueError("Provide one label per point and at least one prototype")
    if np.any(prototypes < 0) or np.any(prototypes >= n) or len(set(prototypes)) != len(prototypes):
        raise ValueError("Prototype indices must be unique and in range")
    costs = np.full(n, np.inf)
    pred = np.full(n, -1, dtype=int)
    labels = np.full(n, -1, dtype=int)
    counts = np.zeros(n, dtype=int)
    settled = np.zeros(n, dtype=bool)
    versions = np.zeros(n, dtype=int)
    heap = []
    ticket = 0
    for node in prototypes:
        costs[node] = 0.
        labels[node] = true_labels[node]
        heapq.heappush(heap, (0., ticket, int(node), 0))
        ticket += 1
    steps = []
    pending_stale = 0
    total_stale = 0
    started = time.perf_counter()
    while heap:
        cs, _, s, version = heapq.heappop(heap)
        if settled[s] or versions[s] != version:
            pending_stale += 1
            total_stale += 1
            continue
        settled[s] = True
        # All N positions are inspected by this baseline, including s itself.
        candidates = np.flatnonzero(costs > cs)
        distance_started = time.perf_counter()
        delta = points[candidates] - points[s]
        distances = np.einsum("ij,ij->i", delta, delta)
        tentative = np.maximum(cs, distances)
        distance_seconds = time.perf_counter() - distance_started
        improved = tentative < costs[candidates]
        targets = candidates[improved]
        new_costs = tentative[improved]
        decrease_keys = int(np.isfinite(costs[targets]).sum())
        # Ascending target indices match the scalar reference's FIFO insertion.
        for t, new_cost in zip(targets, new_costs):
            costs[t] = new_cost
            pred[t] = s
            labels[t] = labels[s]
            counts[t] += 1
            versions[t] += 1
            heapq.heappush(heap, (float(new_cost), ticket, int(t), int(versions[t])))
            ticket += 1
        k = len(targets)
        steps.append(dict(
            step=len(steps), source=s, source_cost_squared=cs,
            positions_examined=n, eligible_candidates=len(candidates),
            distance_evaluations=len(candidates), improvements=k,
            first_discoveries=k-decrease_keys, decrease_keys=decrease_keys,
            queue_pushes=k, stale_pops_before_step=pending_stale,
            heap_size_after_step=len(heap), distance_seconds=distance_seconds,
            query_proxy=math.sqrt(n*(k+1)),
        ))
        pending_stale = 0
    elapsed = time.perf_counter() - started
    u = int(counts.sum())
    proxy = sum(row["query_proxy"] for row in steps)
    scanned = sum(row["positions_examined"] for row in steps)
    evaluated = sum(row["distance_evaluations"] for row in steps)
    summary = dict(
        n=n, dimension=points.shape[1], prototype_count=len(prototypes),
        sources_processed=len(steps), positions_examined=scanned,
        distance_evaluations=evaluated, total_improvements=u,
        improvements_per_node=u/n, max_updates_per_node=int(counts.max()),
        nodes_updated_more_than_once=int((counts > 1).sum()),
        zero_improvement_steps=sum(row["improvements"] == 0 for row in steps),
        mean_improvements_per_source=u/len(steps),
        median_improvements_per_source=float(np.median([r["improvements"] for r in steps])),
        max_improvements_per_source=max(r["improvements"] for r in steps),
        decrease_keys=sum(row["decrease_keys"] for row in steps),
        queue_pushes=ticket, stale_heap_pops=total_stale,
        query_proxy=proxy, scan_to_query_proxy_ratio=scanned/proxy,
        distance_to_query_proxy_ratio=evaluated/proxy,
        distance_seconds=sum(row["distance_seconds"] for row in steps),
        total_profile_seconds=elapsed,
    )
    return Profile(costs, pred, labels, counts, steps, summary)
