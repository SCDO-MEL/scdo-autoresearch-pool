"""Correct synthetic RMSNorm candidate. Not an NVIDIA kernel."""


def run(hidden_states, weight):
    eps = 1e-5
    out = []
    for row in hidden_states:
        mean_sq = sum(v * v for v in row) / len(row)
        inv = (mean_sq + eps) ** -0.5
        out.append([v * inv * w for v, w in zip(row, weight)])
    return out
