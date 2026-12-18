"""Synthetic CPU vector-add fixture. Not a GPU MODE problem file."""


def _value(seed, index):
    return ((int(seed) + index) % 5) / 2.0


def generate_input(size, seed):
    n = int(size)
    return {
        "a": [_value(seed, i) for i in range(n)],
        "b": [_value(seed + 3, i) for i in range(n)],
        "size": n,
    }


def ref_kernel(data):
    return [x + y for x, y in zip(data["a"], data["b"])]


def check_implementation(data, output):
    expected = ref_kernel(data)
    got = list(output)
    if len(got) != len(expected):
        return False, "shape mismatch"
    for left, right in zip(got, expected):
        if float(left) != float(right):
            return False, "exact mismatch"
    return True, ""
