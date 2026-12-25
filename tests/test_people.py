"""People in rooms and how the plugin brings them in, without the game: python tests/test_people.py      needs clang++ or g++"""
import ctypes
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from shapely.geometry import Point, Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from rw2gta import buildings, people, rooms  # noqa: E402
from rw2gta.world import Building  # noqa: E402
from test_buildings import box, world  # noqa: E402

# a tiny game: remembers which natives were called and which people exist
GLUE = """
#include <map>
#include <string>
typedef unsigned long long u64;
#include "%s/plugin/route.h"
static float me[3]; static std::map<int, unsigned> alive; static std::map<u64, int> calls; static int made = 0, shooting = 0; static std::string last;
static u64 arg(float v) { return *(unsigned*)&v; }
static u64 arg(int v) { return (u64)(long long)v; }
static u64 arg(u64 v) { return v; }
static u64 arg(const char* v) { return (u64)v; }
static float real(u64 v) { unsigned x = (unsigned)v; return *(float*)&x; }
static u64* game(u64 native, const u64* a) {
    static u64 out[3];
    calls[native]++; out[0] = 1;
    switch (native) {
    case 0x3FEF770D40960D5A: for (int i = 0; i < 3; i++) out[i] = arg(me[i]); break;
    case 0x34616828CD07F1A1: out[0] = shooting; break;
    case 0x35B9E0803292B641: out[0] = a[0] != 0xBAD; break;
    case 0xC906A7DAB05C8D2B: *(float*)a[3] = real(a[2]) - 0.9f; break;
    case 0x2DA49C3B79856961: case 0x5F9532F3B5CC2551: out[0] = 0; break;                    // no such dictionary, nobody is dead
    case 0xD49F9B0955C367DE: alive[++made] = (unsigned)a[1]; out[0] = made; break;
    case 0x7239B21A38F536BA: out[0] = alive.count((int)a[0]); break;
    case 0x9614299DCB53E54B: alive.erase(*(int*)a[0]); break;
    case 0x142A02425FF02BD9: case 0xFA4EFC79F69D4F07: last = (const char*)a[1]; break;
    }
    return out;
}
template <class... A> static u64* call(u64 native, A... a) { u64 v[] = {arg(a)..., 0}; return game(native, v); }
static bool starts(const char* p, const char* word) { while (*word) if (*p++ != *word++) return false; return true; }
#include "numbers.h"
#include "%s/plugin/people.h"
extern "C" {
void add(char* t) { people::add(t); }
int count() { return people::count; }
unsigned hash(char* t) { return people::hash_of(t); }
void at(int i, float* p) { for (int k = 0; k < 4; k++) p[k] = people::all[i].at[k]; }
const char* action() { return last.c_str(); }
int visit(float x, float y, float z, int shoot, int frames) { me[0] = x; me[1] = y; me[2] = z; for (int i = 0; i < frames; i++) { shooting = shoot && !i; people::update(); } return (int)alive.size(); }
int called(u64 native) { return calls[native]; }
}"""
COWER, HELLO = 0x3EB1FE9E8E908E15, 0x8E04FEDD28D42462


def _plugin(tmp: Path):
    source = (ROOT / "plugin/rw2gta.cpp").read_text()
    start = source.index("static char* numbers(")
    (tmp / "numbers.h").write_text(source[start:source.index("\n}\n", start) + 3])
    (tmp / "glue.cpp").write_text(GLUE % (ROOT, ROOT))
    subprocess.run([shutil.which("clang++") or shutil.which("g++"), "-std=c++17", "-O1", "-shared", "-fPIC", "-fno-strict-aliasing", "-o", tmp / "people.so", tmp / "glue.cpp"], check=True)
    lib = ctypes.CDLL(str(tmp / "people.so"))
    lib.hash.restype, lib.action.restype = ctypes.c_uint, ctypes.c_char_p
    lib.visit.argtypes = [ctypes.c_float] * 3 + [ctypes.c_int] * 2
    lib.called.argtypes = [ctypes.c_uint64]
    return lib


def _town(country=""):
    w = world()
    w.country = country
    w.dem = np.full_like(w.dem, 5.0)
    w.places, w.buildings = [1], []
    for i, use in enumerate(rooms.KINDS):
        x, y = -330 + 28 * (i % 23), -292 + 80 * (i // 23)
        b = Building(use, box(x, y, x + 14, y + 12), 8.0, 2, "civic" if i % 5 == 0 else "commercial", True)
        b.use = use
        if i % 5:
            b.shops = [(x + 7, y + 1, use)]
        w.buildings.append(b)
    buildings.build(w, [w.extent])
    return w, [(p, r) for p in w.building_plans[1] for r in p.rooms]


def test_who():
    """Everybody stands inside their room, clear of the door and of each other, and the staff suits the place."""
    w, made = _town()
    for plan, r in made:
        f = rooms.Frame(None, r.edge.a, r.edge.b, plan.z + r.floor)
        W = rooms.WALL
        floor = Polygon([f.at(s, 0, -W - d)[:2] for s, d in ((r.x0, 0), (r.x1, 0), (r.x1, r.deep), (r.x0, r.deep))]).buffer(-0.15)
        way = Polygon([f.at(s, 0, -W - d)[:2] for s, d in ((r.door[0], 0), (r.door[1], 0), (r.door[1], 1.1), (r.door[0], 1.1))])
        assert len(r.people) <= people.MOST and (r.people or r.use == "laundry"), r.use
        for i, p in enumerate(r.people):
            here = Point(p.at[:2])
            assert floor.contains(here) and way.distance(here) > 0.2, (r.use, p)
            assert 0 <= p.at[2] - f.z < 0.9 and 0 <= p.heading < 360
            assert all(here.distance(Point(q.at[:2])) > 0.45 for q in r.people[:i]), (r.use, p)
        assert any(p.staff for p in r.people) or r.use == "laundry", r.use
    find = lambda use: next(r for _, r in made if r.use == use).people
    assert {p.model for p in find("police") if p.staff} <= {"s_m_y_cop_01", "s_f_y_cop_01"}
    barber = find("barber")
    assert "hairdress" in barber[0].model or "barber" in barber[0].model
    faces = lambda p: np.array((-np.sin(np.radians(p.heading)), np.cos(np.radians(p.heading))))
    if any(p.action == people.UPRIGHT for p in barber):      # who cuts looks at the head in front
        d = [np.subtract(p.at[:2], barber[0].at[:2]) for p in barber[1:]]
        d = min(d, key=np.linalg.norm)
        assert np.linalg.norm(d) < 1.0 and d @ faces(barber[0]) > 0.7
    india, _ = _town("IN")
    names = [p.model for plan in india.building_plans[1] for r in plan.rooms for p in r.people if not p.staff]
    assert sum("indian" in n for n in names) > 0.6 * len(names)


def test_plugin():
    """People come when the player is near, a few at a time, and are gone when the player is."""
    w, made = _town()
    text = people.lines(w, (6300.0, -1500.0))
    assert len(text) > 60 and all(len(t.split()) == 8 for t in text)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        lib = _plugin(Path(tmp))
        assert lib.hash(b"adder") == 0xB779A091
        keep = [ctypes.create_string_buffer(t[7:].encode()) for t in text]
        for t in keep:
            lib.add(t)
        assert lib.count() == len(text)
        at, first = (ctypes.c_float * 4)(), [float(v) for v in text[0].split()[1:5]]
        lib.at(0, at)
        assert np.allclose(list(at), first, atol=0.01)
        assert lib.visit(0, 0, 70, 0, 600) == 0                                     # far away
        x, y, z = first[:3]
        assert 5 < lib.visit(x, y, z + 1, 0, 600) <= 16
        assert lib.action().decode().split("_")[1] == "HUMAN" and lib.called(HELLO) >= 1 and not lib.called(COWER)
        n = lib.visit(x, y, z + 1, 1, 30)
        assert n and lib.called(COWER) >= 1
        assert lib.visit(x + 300, y + 300, z, 0, 60) < 17 and lib.visit(0, 0, 70, 0, 60) == 0


if __name__ == "__main__":
    test_who()
    test_plugin()
    print("ok")
