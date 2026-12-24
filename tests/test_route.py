"""Directions of the in-game map, without the game: python tests/test_route.py      needs clang++ or g++"""
import ctypes
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from rw2gta import routes  # noqa: E402
from rw2gta.world import Road, World  # noqa: E402
from test_life import town  # noqa: E402

GLUE = """
#include "%s/plugin/route.h"
extern "C" {
char* cut(char* t) { return route::cut(t); }
int load(char* t) { return route::parse(t); }
int find(float a, float b, float c, float d) { return route::find(a, b, c, d) ? route::length : 0; }
void points(float* p) { for (int i = 0; i < route::length; i++) { p[2 * i] = route::way[i][0]; p[2 * i + 1] = route::way[i][1]; } }
int turns(float* p) { for (int i = 0; i < route::turns; i++) { p[3 * i] = route::turn[i].at; p[3 * i + 1] = route::turn[i].way; p[3 * i + 2] = route::turn[i].name; } return route::turns; }
float progress(float x, float y, float* off) { return route::progress(x, y, off); }
}"""


class Guide:
    def __init__(self, w, tmp):
        cc = shutil.which("clang++") or shutil.which("g++")
        (tmp / "glue.cpp").write_text(GLUE % ROOT)
        subprocess.run([cc, "-std=c++17", "-O1", "-shared", "-fPIC", "-o", tmp / "route.so", tmp / "glue.cpp"], check=True)
        self.lib = ctypes.CDLL(str(tmp / "route.so"))
        self.lib.progress.restype = ctypes.c_float
        self.text = routes.text(w)
        self.names = self.text.split("\n")[1:]
        self.buffer = ctypes.create_string_buffer(self.text.encode("ascii"))
        assert self.lib.load(self.buffer)

    def find(self, a, b):
        n = self.lib.find(*(ctypes.c_float(v) for v in (*a, *b)))
        p = (ctypes.c_float * (2 * max(n, 1)))()
        self.lib.points(p)
        t = (ctypes.c_float * 1200)()
        k = self.lib.turns(t)
        return np.array(p[:2 * n]).reshape(-1, 2), [(t[3 * i], int(t[3 * i + 1]), self.names[int(t[3 * i + 2])]) for i in range(k)]


def length(p):
    return np.hypot(*np.diff(p, axis=0).T).sum()


def test_grid(tmp):
    w = town()
    for r in w.roads:
        r.name = "Straße " + r.id if r.id != "alley" else ""
    g = Guide(w, tmp)
    # r0* run north, r1* run east; streets every 110 m
    p, t = g.find((-275, -200), (100, -55))
    assert np.hypot(*(p[0] - (-275, -200))) < 1 and np.hypot(*(p[-1] - (100, -55))) < 1, (p[0], p[-1])
    assert abs(length(p) - (145 + 375)) < 3, length(p)
    assert [q[1] for q in t] == [2] and t[0][2] == "Strasse r12" and abs(t[0][0] - 145) < 2, t
    p, t = g.find((100, -55), (-275, -200))
    assert [q[1] for q in t] == [-2], t
    off = ctypes.c_float()
    s = g.lib.progress(ctypes.c_float(0.0), ctypes.c_float(-50.0), ctypes.byref(off))
    assert abs(s - 100) < 2 and abs(off.value - 5) < 0.5
    p, _ = g.find((-275, -200), (-275, -100))                    # within one street, across a junction
    assert abs(length(p) - 100) < 1
    p, _ = g.find((-275, -190), (-275, -240))                    # on one edge, backwards
    assert abs(length(p) - 50) < 1


def test_oneway(tmp):
    """The one-way street r04 runs north: going south has to use another street."""
    g = Guide(town(), tmp)
    up, _ = g.find((165, -200), (165, 100))
    down, _ = g.find((165, 100), (165, -200))
    assert abs(length(up) - 300) < 2 and length(down) > 400, (length(up), length(down))


def test_every_pair_is_connected_and_continuous(tmp):
    w = town()
    g = Guide(w, tmp)
    rng = np.random.default_rng(1)
    for _ in range(300):
        a, b = rng.uniform(-300, 300, (2, 2))
        p, t = g.find(a, b)
        assert len(p) > 1
        assert all(0 <= q[0] <= length(p) + 1 for q in t)


def test_damaged_text(tmp):
    g = Guide(town(), tmp)
    for text in ("", "names 1\n", g.text[:len(g.text) // 2], "nodes 5\n", g.text.replace("names", "game", 1)):
        g.lib.load(ctypes.create_string_buffer(text.encode()))      # must not crash
    assert not g.lib.load(ctypes.create_string_buffer(b"names 1\n\nnodes 1\n0 0\nedges 1\n0 7 0 30 0 0\n"))


def test_no_road_to_the_goal(tmp):
    """A street without a link to the others: the way leads as near to it as roads do."""
    w = town()
    w.roads.append(Road(id="far", line=np.array([(-380.0, y) for y in range(-300, 301, 50)]), width=6.0, cls="residential", lanes=2, oneway=False,
                        connectors=[(f"far{i}", i / 12) for i in range(13)]))
    p, _ = Guide(w, tmp).find((-275, -200), (-380, 100))
    assert len(p) > 1 and np.hypot(*(p[-1] - (-380, 100))) < 120, p[-1]


def test_lines_before_the_streets(tmp):
    g = Guide(town(), tmp)
    g.lib.cut.restype = ctypes.c_void_p
    for end in (b"\n", b"\r\n"):
        b = ctypes.create_string_buffer(b"miles" + end + b"weather SNOW" + end + b"names 1")
        q = g.lib.cut(b)
        assert b.value == b"miles" and ctypes.string_at(q).startswith(b"weather SNOW")
        assert ctypes.string_at(g.lib.cut(ctypes.c_void_p(q))) == b"names 1"


def test_names():
    assert routes.plain("Rue de l’Hôtel-de-Ville") == "Rue de l'Hotel-de-Ville"
    assert routes.plain("東京通り") == "" and routes.plain("Łódzka ß") == "Lodzka ss"


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            start = time.time()
            with tempfile.TemporaryDirectory() as t:
                test(*([Path(t)] if test.__code__.co_argcount else []))
            print(f"ok {name} {time.time() - start:.1f}s")
