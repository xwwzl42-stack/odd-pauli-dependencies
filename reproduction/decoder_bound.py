"""Deterministic parity-decoder lower bound for Z/ZZ Pauli--Lindblad noise."""

from math import expm1, log1p

import numpy as np


def syndrome_sign(bits, edges):
    """Witness sign on a physical syndrome bit string.

    Each edge has endpoints numbered by bit position. The parity rules count
    active edges, active vertices of induced degree two, and edges between
    two such vertices. The latter two terms repair path overlaps at low noise.
    """
    active = set(bits)
    active_edges = [(u, v) for u, v in edges if u in active and v in active]
    degrees = dict.fromkeys(active, 0)
    for u, v in active_edges:
        degrees[u] += 1
        degrees[v] += 1
    degree_two = {v for v in active if degrees[v] == 2}
    exponent = len(active) + len(active_edges) + len(degree_two)
    exponent += sum(u in degree_two and v in degree_two for u, v in active_edges)
    return (-1) ** (exponent % 2)


def _ports():
    # The extra bit z expands the edge factor (-1)^(eta_u eta_v)
    # as 1 - 2 eta_u eta_v. It needs a second value only on active edges.
    return np.array([
        (u, v, b, z)
        for u in (0, 1)
        for v in (0, 1)
        for b in (0, 1)
        for z in range(1 + u * v)
    ], dtype=np.int8)


PORTS = _ports()


def _node_tensor(vertex, local_rate, edges, incident, visit_index, pair_rates):
    if not incident:
        # Both local syndrome possibilities have the correct witness sign.
        return np.array(1.0)
    shape = (len(PORTS),) * len(incident)
    indices = np.indices(shape, sparse=True)
    active = None
    valid = np.ones(shape, dtype=bool)
    neighbors = np.zeros(shape, dtype=np.int8)
    parity = np.zeros(shape, dtype=np.int8)
    needs_degree_two = np.zeros(shape, dtype=bool)
    factors = np.ones(shape)
    for axis, edge_index in enumerate(incident):
        u, v = edges[edge_index]
        first, second, fault, expansion = np.moveaxis(PORTS[indices[axis]], -1, 0)
        here, other = (first, second) if vertex == u else (second, first)
        if active is None:
            active = here
        else:
            valid &= active == here
        neighbors += other
        parity ^= fault
        needs_degree_two |= expansion != 0
        if visit_index[vertex] < visit_index[v if vertex == u else u]:
            probability = -expm1(-2 * pair_rates[u, v]) / 2
            factors *= np.where(fault, -probability, 1 - probability)
            factors *= np.where(first * second, -1, 1)
            factors *= np.where(expansion, -2, 1)
    degree_two = (active != 0) & (neighbors == 2)
    valid &= ~needs_degree_two | degree_two
    probability = -expm1(-2 * local_rate) / 2
    factors *= np.where(active ^ parity, probability, 1 - probability)
    factors *= np.where(degree_two, -1, 1)
    return np.where(valid, factors, 0.0)


def syndrome_bias(graph, local_rates, pair_rates, visit_order):
    """Evaluate E[(-1)^H f(S)] by contracting a tensor of bond dimension 10.

    Inputs map physical nodes and sorted undirected edges to integrated
    rates. The vertex sweep is exact up to floating-point roundoff. Its
    memory depends on the number of edges crossing the sweep frontier.
    """
    edges = sorted(tuple(sorted(edge)) for edge in graph.edges)
    incident = {vertex: [] for vertex in graph}
    for index, (u, v) in enumerate(edges):
        incident[u].append(index)
        incident[v].append(index)
    if len(visit_order) != len(graph) or set(visit_order) != set(graph):
        raise ValueError("The visit order must contain each physical vertex once")
    visit_index = {vertex: i for i, vertex in enumerate(visit_order)}
    frontier = []
    boundary = np.array(1.0)
    for vertex in visit_order:
        legs = incident[vertex]
        node = _node_tensor(vertex, local_rates[vertex], edges, legs, visit_index, pair_rates)
        shared = sorted(set(frontier).intersection(legs))
        boundary = np.tensordot(
            boundary, node,
            axes=([frontier.index(edge) for edge in shared],
                  [legs.index(edge) for edge in shared]),
        )
        frontier = [edge for edge in frontier if edge not in shared]
        frontier.extend(edge for edge in legs if edge not in shared)
    return float(boundary)


def verify_syndrome_witness():
    """Compare the tensor contraction with rational XOR convolution."""
    from fractions import Fraction
    from itertools import combinations

    import networkx as nx

    cases = [
        nx.empty_graph(4), nx.path_graph(4), nx.star_graph(3),
        nx.cycle_graph(4), nx.complete_bipartite_graph(2, 3),
        nx.complete_graph(4),
    ]
    discrepancies = []
    for graph in cases:
        edges = sorted(tuple(sorted(edge)) for edge in graph.edges)
        local = [Fraction(i + 1, 43) for i in graph]
        pair = [Fraction(2 + i % 3, 47) for i, _ in enumerate(edges)]
        generators = [1 << v for v in graph] + [(1 << u) ^ (1 << v) for u, v in edges]
        coefficients = [Fraction(int(label == 0)) for label in range(1 << len(graph))]
        for generator, q in zip(generators, local + pair):
            coefficients = [
                (1 - q) * value - q * coefficients[label ^ generator]
                for label, value in enumerate(coefficients)
            ]
        signs = [
            syndrome_sign([v for v in graph if label & (1 << v)], edges)
            for label in range(len(coefficients))
        ]
        expected = sum(sign * coefficient for sign, coefficient in zip(signs, coefficients))
        actual = syndrome_bias(
            graph,
            {v: -log1p(-2 * float(local[v])) / 2 for v in graph},
            {edge: -log1p(-2 * float(q)) / 2 for edge, q in zip(edges, pair)},
            list(reversed(tuple(graph))),
        )
        discrepancies.append(abs(actual - float(expected)))
        assert discrepancies[-1] < 1e-12
        assert abs(expected) <= sum(map(abs, coefficients))

        if not any(nx.triangles(graph).values()):
            assert all(signs[generator] == -1 for generator in generators)
            two_fault_errors = sum(
                signs[left ^ right] == -1 for left, right in combinations(generators, 2)
            )
            assert two_fault_errors == 3 * len(edges)
    return len(cases), max(discrepancies)


if __name__ == "__main__":
    cases, error = verify_syndrome_witness()
    print(f"Verified {cases} parity-witness tensors by exact XOR convolution, max error {error:.3g}.")
