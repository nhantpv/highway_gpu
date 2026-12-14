"""Exact mode computes highway-env's dot products, norms and vehicle polygons with the numpy calls highway-env makes,
so it follows this machine's BLAS (which may fuse multiply-adds) rather than a formula of its own."""
import numpy as np
import torch
from highway_env.vehicle.kinematics import Vehicle

from hgpu.sim import MathOps


def same_bits(a, b) -> bool:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return a.shape == b.shape and np.array_equal(a.view(np.int64), b.view(np.int64))


def vectors(n, seed):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((n, 2)) * rng.choice([1e-3, 1.0, 30.0, 1e4], size=(n, 1))
    special = [[-1.0, -1.0], [0.0, 0.0], [-0.0, -0.0], [-0.0, 1.0], [1e308, 1e308], [3.0, 4.0], [-2.5, 1.0], [0.1, 0.2]]
    v[:min(n, 8)] = special[:n]
    return v


def test_exact_dot_is_numpys_dot():
    a, b = vectors(4000, 0), vectors(4000, 1)
    b[0] = [0.0, 0.0]
    got = MathOps(True).dot2(*(torch.as_tensor(c) for c in (a[:, 0], a[:, 1], b[:, 0], b[:, 1])))
    assert same_bits(got.numpy(), [np.dot(a[k], b[k]) for k in range(len(a))])


def test_exact_dot_broadcasts_like_its_operands():
    a, b = vectors(12, 2).reshape(3, 4, 2), vectors(3, 3)
    got = MathOps(True).dot2(torch.as_tensor(a[..., 0]), torch.as_tensor(a[..., 1]),
                             torch.as_tensor(b[:, 0])[:, None], torch.as_tensor(b[:, 1])[:, None])
    assert same_bits(got.numpy(), [[np.dot(a[i, j], b[i]) for j in range(4)] for i in range(3)])


def test_exact_norm_is_numpys_norm():
    v = vectors(4000, 4)
    got = MathOps(True).norm2(torch.as_tensor(v[:, 0]), torch.as_tensor(v[:, 1]))
    assert same_bits(got.numpy(), [np.linalg.norm(v[k]) for k in range(len(v))])


def test_exact_corners_are_highway_env_polygons():
    rng = np.random.default_rng(5)
    n = 2000
    x, y = rng.uniform(0, 3000, n), rng.uniform(-2, 14, n)
    heading = np.concatenate([[0.0, -0.0, np.pi / 2], rng.normal(0, 0.2, n - 3)])
    m = MathOps(True)
    h = torch.as_tensor(heading)
    xs, ys = m.corners(m.cos(h), m.sin(h), torch.as_tensor(x), torch.as_tensor(y))
    want = np.stack([Vehicle(None, [x[k], y[k]], heading[k], 20.0).polygon()[:4] for k in range(n)])
    assert same_bits(xs.numpy(), want[:, :, 0]) and same_bits(ys.numpy(), want[:, :, 1])


def test_fast_mode_uses_the_formulas():
    a, b = vectors(50, 6), vectors(50, 7)
    t = [torch.as_tensor(c) for c in (a[:, 0], a[:, 1], b[:, 0], b[:, 1])]
    fast = MathOps(False)
    assert torch.equal(fast.dot2(*t), t[0] * t[2] + t[1] * t[3])
    assert torch.equal(fast.norm2(t[0], t[1]), torch.sqrt(t[0] * t[0] + t[1] * t[1]))
