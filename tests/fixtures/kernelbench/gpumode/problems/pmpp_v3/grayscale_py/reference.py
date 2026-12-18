"""Synthetic CPU grayscale fixture. Not a GPU MODE problem file."""


def _pixel(seed, index):
    return ((int(seed) + index) % 5 + 1) / 10.0


def generate_input(size, seed):
    rgb = [_pixel(seed, i) for i in range(int(size) * int(size) * 3)]
    return {"rgb": rgb, "size": int(size)}


def ref_kernel(data):
    rgb = data["rgb"]
    out = []
    for i in range(0, len(rgb), 3):
        r, g, b = rgb[i], rgb[i + 1], rgb[i + 2]
        out.append(0.2989 * r + 0.5870 * g + 0.1140 * b)
    return out


def check_implementation(data, output):
    expected = ref_kernel(data)
    if list(output) is None or len(list(output)) != len(expected):
        return False, "shape mismatch"
    for got, want in zip(output, expected):
        if abs(float(got) - float(want)) > 1e-4 + 1e-4 * abs(float(want)):
            return False, "value mismatch"
    return True, ""
