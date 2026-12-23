"""Procedural tileable textures and BC1 encoding. No game or third-party images are used."""
from __future__ import annotations

import zlib

import numpy as np

SIZE = 256


def rng_for(name: str) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(name.encode()))


def noise(rng, size=SIZE, octaves=(4, 8, 16, 32, 64, 128), gain=0.6) -> np.ndarray:
    """Tileable value noise in [0, 1]."""
    out, amp, tot = np.zeros((size, size)), 1.0, 0.0
    for o in octaves:
        g = rng.random((o, o))
        t = np.arange(size) * o / size
        i = t.astype(int)
        f = t - i
        f = f * f * (3 - 2 * f)
        a, b = g[i % o], g[(i + 1) % o]
        r = a * (1 - f[:, None]) + b * f[:, None]
        out += amp * (r[:, i % o] * (1 - f) + r[:, (i + 1) % o] * f)
        tot += amp
        amp *= gain
    out /= tot
    return (out - out.min()) / (np.ptp(out) + 1e-9)


def tint(base, var, amount) -> np.ndarray:
    """RGB float image from a base colour modulated by a [0,1] map."""
    return np.clip(np.asarray(base, float)[None, None] * (1 + amount * (var[..., None] - 0.5) * 2), 0, 255)


def ground_texture(name: str) -> np.ndarray:
    r = rng_for(name)
    n, fine = noise(r), noise(r, octaves=(64, 128, 256), gain=0.9)
    if name == "road":
        img = tint((78, 78, 80), 0.6 * n + 0.4 * fine, 0.22)
    elif name == "sidewalk":
        img = tint((158, 154, 146), 0.5 * n + 0.5 * fine, 0.12)
        for k in (0, SIZE // 2):
            img[k:k + 2] *= 0.72
            img[:, k:k + 2] *= 0.72
    elif name == "grass":
        img = tint((86, 104, 52), 0.45 * n + 0.55 * fine, 0.42)
        img[..., 0] += 26 * noise(r, octaves=(4, 8))
    elif name == "concrete":
        img = tint((138, 135, 128), 0.7 * n + 0.3 * fine, 0.18)
        img[:2] *= 0.8
        img[:, :2] *= 0.8
    elif name == "seabed":
        img = tint((122, 110, 84), 0.6 * n + 0.4 * fine, 0.25)
    else:  # curb
        img = tint((172, 169, 162), 0.6 * n + 0.4 * fine, 0.12)
    return np.clip(img, 0, 255).astype(np.uint8)


def mipmaps(img: np.ndarray) -> list[np.ndarray]:
    out = [img]
    while min(out[-1].shape[:2]) > 4:
        a = out[-1].astype(np.uint16)
        out.append(((a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2] + 2) // 4).astype(np.uint8))
    return out


def bc1(img: np.ndarray) -> bytes:
    """Encode an RGB image (sides multiple of 4) as BC1 by principal-axis range fit."""
    h, w = img.shape[:2]
    b = img[..., :3].reshape(h // 4, 4, w // 4, 4, 3).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 3).astype(np.float32)
    mean = b.mean(1, keepdims=True)
    d = b - mean
    cov = np.einsum("nij,nik->njk", d, d)
    ax = np.ones((len(b), 3), np.float32)
    for _ in range(6):
        ax = np.einsum("nij,nj->ni", cov, ax) + 1e-6
        ax /= np.linalg.norm(ax, axis=1, keepdims=True)
    t = np.einsum("nij,nj->ni", d, ax)
    lo, hi = t.min(1), t.max(1)
    c0, c1 = mean[:, 0] + ax * hi[:, None], mean[:, 0] + ax * lo[:, None]

    def q565(c):
        q = np.clip(np.round(c * (31, 63, 31) / 255), 0, (31, 63, 31)).astype(np.uint32)
        return (q[:, 0] << 11) | (q[:, 1] << 5) | q[:, 2]

    def un(q):
        return np.stack(((q >> 11) * 255 / 31, ((q >> 5) & 63) * 255 / 63, (q & 31) * 255 / 31), 1)

    a, z = q565(c0), q565(c1)
    a, z = np.maximum(a, z), np.minimum(a, z)
    p0, p1 = un(a), un(z)
    pal = np.stack((p0, p1, (2 * p0 + p1) / 3, (p0 + 2 * p1) / 3), 1)
    idx = ((b[:, :, None] - pal[:, None]) ** 2).sum(-1).argmin(-1).astype(np.uint32)
    idx[a == z] = 0
    bits = (idx << (2 * np.arange(16, dtype=np.uint32))).sum(1).astype(np.uint32)
    out = np.empty(len(b), dtype=[("a", "<u2"), ("b", "<u2"), ("i", "<u4")])
    out["a"], out["b"], out["i"] = a, z, bits
    return out.tobytes()


def to_gta(img: np.ndarray) -> tuple[int, int, str, list[bytes]]:
    """Encode for rsc.ytd. The chain stops at 8 px, so three 256 px textures fill a 128 KB page."""
    mips = [m for m in mipmaps(img) if min(m.shape[:2]) >= 8]
    return img.shape[1], img.shape[0], "BC1", [bc1(m) for m in mips]
