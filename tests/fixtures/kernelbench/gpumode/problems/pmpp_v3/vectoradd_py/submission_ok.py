"""Correct synthetic vector-add candidate. Not an upstream submission."""


def custom_kernel(data):
    return [x + y for x, y in zip(data["a"], data["b"])]
