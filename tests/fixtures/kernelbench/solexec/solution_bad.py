"""Incorrect synthetic candidate that fails the correctness check."""


def run(hidden_states, weight):
    return [[0.0 for _ in row] for row in hidden_states]
