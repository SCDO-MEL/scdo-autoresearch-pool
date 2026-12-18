"""Correct synthetic grayscale candidate. Not an upstream submission."""


def custom_kernel(data):
    rgb = data["rgb"]
    out = []
    for i in range(0, len(rgb), 3):
        r, g, b = rgb[i], rgb[i + 1], rgb[i + 2]
        out.append(0.2989 * r + 0.5870 * g + 0.1140 * b)
    return out
