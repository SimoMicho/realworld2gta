// Directions: reads the street network that rw2gta/routes.py writes and finds the fastest way through it.
// Plain C++ without any library, so that tests/test_route.py can run it outside the game.
namespace route {

const int NODES = 60000, EDGES = 90000, POINTS = 400000, NAMES = 12000, WAY = 30000, TURNS = 400;
struct Edge { int a, b, name, first, count; float speed, length; bool oneway; };
struct Turn { float at; int way; int name; };            // metres from the start; -3..3 from sharp left to sharp right

static float node[NODES][2], point[POINTS][2], cost[NODES + 2];
static Edge edge[EDGES];
static const char* name[NAMES];
static int nodes, edges, points, names;
static int head[NODES + 2], next_[2 * EDGES], came[NODES + 2];     // edges at each node; edge that leads to a node
static int heap[4 * EDGES + 16], heaped; static float key[4 * EDGES + 16];

static float way[WAY][2], along[WAY];                    // the route found last, and the metres from its start
static int length;                                       // points in it, 0 without a route
static Turn turn[TURNS];
static int turns;

static float root(float v) { return v > 0 ? __builtin_sqrtf(v) : 0; }
static float gap(const float* p, const float* q) { return root((p[0] - q[0]) * (p[0] - q[0]) + (p[1] - q[1]) * (p[1] - q[1])); }

static char* number(char* p, float* out) {
    while (*p == ' ' || *p == '\r' || *p == '\n') p++;
    double sign = 1, v = 0, scale = 1;
    if (*p == '-') { sign = -1; p++; }
    for (; *p >= '0' && *p <= '9'; p++) v = v * 10 + (*p - '0');
    if (*p == '.') for (p++; *p >= '0' && *p <= '9'; p++) { scale /= 10; v += (*p - '0') * scale; }
    *out = (float)(sign * v);
    return p;
}
static char* number(char* p, int* out) { float v; p = number(p, &v); *out = (int)v; return p; }
static char* section(char* p, const char* word, int* count) {
    while (*p == '\r' || *p == '\n') p++;
    while (*word) if (*p++ != *word++) return 0;
    return number(p, count);
}

// Ends the line at `p` with a zero and returns the start of the next one, or the end of the text.
static char* cut(char* p) {
    while (*p && *p != '\n') { if (*p == '\r') *p = 0; p++; }
    if (*p) *p++ = 0;
    return p;
}

static const float* at(const Edge& e, int i) {           // points of an edge, its two nodes included
    return i == 0 ? node[e.a] : i > e.count ? node[e.b] : point[e.first + i - 1];
}

// Reads the network and leaves zeros between the names. False if there is none or it is damaged.
static bool parse(char* p) {
    nodes = edges = points = names = length = turns = 0;
    int n;
    if (!(p = section(p, "names", &n)) || n < 1 || n > NAMES) return false;
    while (*p && *p != '\n') p++;
    for (; names < n && *p; names++) {
        *p++ = 0;
        name[names] = p;
        while (*p && *p != '\n') { if (*p == '\r') *p = 0; p++; }
    }
    if (*p) *p++ = 0;
    if (!(p = section(p, "nodes", &n)) || n < 1 || n > NODES) return false;
    for (int i = 0; i < n; i++) { p = number(p, &node[i][0]); p = number(p, &node[i][1]); }
    int all = n;
    if (!(p = section(p, "edges", &n)) || n < 1 || n > EDGES) return false;
    for (int i = 0; i < all; i++) head[i] = -1;
    for (int i = 0; i < n; i++) {
        Edge& e = edge[i];
        int one;
        p = number(p, &e.a); p = number(p, &e.b); p = number(p, &e.name); p = number(p, &e.speed); p = number(p, &one); p = number(p, &e.count);
        if (e.a < 0 || e.a >= all || e.b < 0 || e.b >= all || e.name < 0 || e.name >= names || e.count < 0 || points + e.count > POINTS) return false;
        e.oneway = one != 0;
        e.first = points;
        if (e.speed < 5) e.speed = 5;
        for (int k = 0; k < e.count; k++, points++) { p = number(p, &point[points][0]); p = number(p, &point[points][1]); }
        e.length = 0;
        for (int k = 0; k <= e.count; k++) e.length += gap(at(e, k), at(e, k + 1));
        next_[2 * i] = head[e.a]; head[e.a] = 2 * i;            // 2i leaves from a, 2i + 1 from b
        next_[2 * i + 1] = head[e.b]; head[e.b] = 2 * i + 1;
    }
    nodes = all; edges = n;
    return true;
}

struct Spot { int e, piece; float x, y, before, off; };      // nearest place on a street; `before`: metres from the edge's start

static Spot nearest(float x, float y, bool reached = false) {      // `reached`: only streets the last search got to
    Spot s = {-1, 0, 0, 0, 0, 1e9f};
    for (int i = 0; i < edges; i++) {
        const Edge& e = edge[i];
        if (reached && cost[e.a] > 1e17f) continue;
        float run = 0;
        for (int k = 0; k <= e.count; k++) {
            const float *p = at(e, k), *q = at(e, k + 1);
            float dx = q[0] - p[0], dy = q[1] - p[1], ln = dx * dx + dy * dy;
            float t = ln > 0 ? ((x - p[0]) * dx + (y - p[1]) * dy) / ln : 0;
            t = t < 0 ? 0 : t > 1 ? 1 : t;
            float c[2] = {p[0] + dx * t, p[1] + dy * t}, me[2] = {x, y}, d = gap(c, me);
            ln = root(ln);
            if (d < s.off) s = {i, k, c[0], c[1], run + ln * t, d};
            run += ln;
        }
    }
    return s;
}

static void push(float k, int v) {
    if (heaped >= 4 * EDGES + 15) return;
    int i = ++heaped;
    for (; i > 1 && key[i / 2] > k; i /= 2) { key[i] = key[i / 2]; heap[i] = heap[i / 2]; }
    key[i] = k; heap[i] = v;
}
static int pop(float* k) {
    int v = heap[1], i = 1, last = heap[heaped];
    *k = key[1];
    float l = key[heaped--];
    for (int c; (c = 2 * i) <= heaped; i = c) {
        if (c < heaped && key[c + 1] < key[c]) c++;
        if (key[c] >= l) break;
        key[i] = key[c]; heap[i] = heap[c];
    }
    key[i] = l; heap[i] = last;
    return v;
}

static void add(const float* p) {
    if (length && gap(way[length - 1], p) < 0.05f) return;
    if (length >= WAY) return;
    way[length][0] = p[0]; way[length][1] = p[1];
    along[length] = length ? along[length - 1] + gap(way[length - 1], p) : 0;
    length++;
}

static void place(float s, float* out) {                 // the point `s` metres along the route
    if (s <= 0 || length < 2) { out[0] = way[0][0]; out[1] = way[0][1]; return; }
    int lo = 0, hi = length - 1;
    if (s >= along[hi]) { out[0] = way[hi][0]; out[1] = way[hi][1]; return; }
    while (hi - lo > 1) { int m = (lo + hi) / 2; (along[m] <= s ? lo : hi) = m; }
    float t = (s - along[lo]) / (along[hi] - along[lo]);
    for (int i = 0; i < 2; i++) out[i] = way[lo][i] + (way[hi][i] - way[lo][i]) * t;
}

// Which way the route bends at `s`: -3 sharp left, -2 left, -1 slightly left, 0 straight on, ... 3 sharp right.
static int bend(float s) {
    float p[2], q[2], r[2];
    place(s - 14, p); place(s, q); place(s + 14, r);
    float ax = q[0] - p[0], ay = q[1] - p[1], bx = r[0] - q[0], by = r[1] - q[1];
    float size = root((ax * ax + ay * ay) * (bx * bx + by * by));
    if (size < 1) return 0;
    float cross = (ax * by - ay * bx) / size, dot = (ax * bx + ay * by) / size;
    int k = dot > 0.92f ? 0 : dot > 0.72f ? 1 : dot > -0.6f ? 2 : 3;
    return cross > 0 ? -k : k;
}

static int streets_at(int v) { int n = 0; for (int k = head[v]; k >= 0; k = next_[k]) n++; return n; }

// Fastest way between two places. Fills `way`, `along` and `turn`.
static bool find(float x0, float y0, float x1, float y1, bool reached = false) {
    static int steps[NODES];
    length = turns = 0;
    if (!edges) return false;
    Spot s = nearest(x0, y0), t = nearest(x1, y1, reached);
    if (t.e < 0) return false;
    const Edge &es = edge[s.e], &et = edge[t.e];
    const int END = nodes;
    for (int i = 0; i <= nodes; i++) { cost[i] = 1e18f; came[i] = -1; }
    heaped = 0;
    const int FROM_START = -2;
    float direct = 1e18f;
    if (s.e == t.e && (t.before >= s.before || !es.oneway)) {
        direct = (t.before > s.before ? t.before - s.before : s.before - t.before) / es.speed;
    }
    cost[es.b] = (es.length - s.before) / es.speed; came[es.b] = FROM_START; push(cost[es.b], es.b);
    if (!es.oneway) {
        float c = s.before / es.speed;
        if (c < cost[es.a]) { cost[es.a] = c; came[es.a] = FROM_START; push(c, es.a); }
    }
    cost[END] = direct;
    while (heaped) {
        float c;
        int v = pop(&c);
        if (c > cost[v]) continue;
        if (c >= cost[END]) break;
        if (v == et.a && c + t.before / et.speed < cost[END]) { cost[END] = c + t.before / et.speed; came[END] = 2 * t.e; }
        if (v == et.b && !et.oneway && c + (et.length - t.before) / et.speed < cost[END]) { cost[END] = c + (et.length - t.before) / et.speed; came[END] = 2 * t.e + 1; }
        for (int k = head[v]; k >= 0; k = next_[k]) {
            const Edge& e = edge[k / 2];
            if ((k & 1) && e.oneway) continue;
            int u = k & 1 ? e.a : e.b;
            float d = c + e.length / e.speed + 0.012f;           // every junction costs a little
            if (d < cost[u]) { cost[u] = d; came[u] = k; push(d, u); }
        }
    }
    if (cost[END] > 1e17f) return !reached && find(x0, y0, x1, y1, true);       // no road there: as near as roads lead
    float start[2] = {s.x, s.y}, end[2] = {t.x, t.y};
    add(start);
    if (came[END] < 0) {                                         // both on the same street
        if (t.piece > s.piece) for (int k = s.piece + 1; k <= t.piece; k++) add(at(es, k));
        else for (int k = s.piece; k > t.piece; k--) add(at(es, k));
        add(end);
        return length > 1;
    }
    int n = 0, first = came[END] & 1 ? et.b : et.a;
    for (int v = first; came[v] != FROM_START && n < NODES; ) { int k = came[v]; steps[n++] = k; v = k & 1 ? edge[k / 2].b : edge[k / 2].a; first = v; }
    if (first == es.b) for (int k = s.piece + 1; k <= es.count + 1; k++) add(at(es, k));      // a loop edge ends at its start too: forward wins
    else for (int k = s.piece; k >= 0; k--) add(at(es, k));
    int street = es.name, here = first;
    for (int i = n; i >= 0; i--) {
        int k = i ? steps[i - 1] : came[END];
        const Edge& e = edge[k / 2];
        // remembered as a possible turn; judged below, once the points on both sides are known
        if (streets_at(here) > 2 && turns < TURNS) turn[turns++] = {along[length - 1], e.name == street ? 0 : 1, e.name};
        street = e.name;
        if (i) {
            if (k & 1) for (int j = e.count; j >= 0; j--) add(at(e, j));
            else for (int j = 1; j <= e.count + 1; j++) add(at(e, j));
            here = k & 1 ? e.a : e.b;
        } else {
            if (k & 1) for (int j = e.count; j > t.piece; j--) add(at(e, j));
            else for (int j = 1; j <= t.piece; j++) add(at(e, j));
        }
    }
    add(end);
    int kept = 0;
    for (int i = 0; i < turns; i++) {
        Turn q = turn[i];
        int b = bend(q.at), size = b < 0 ? -b : b;
        if (size < 2 && !(size == 1 && q.way)) continue;        // straight on
        if (kept && q.at - turn[kept - 1].at < 12 && (turn[kept - 1].way < 0) == (b < 0)) { turn[kept - 1].name = q.name; continue; }
        turn[kept++] = {q.at, b, q.name};
    }
    turns = kept;
    return length > 1;
}

// Metres along the route of the place nearest to a point; `off` is the distance to it.
static float progress(float x, float y, float* off) {
    float best = 1e9f, s = 0, me[2] = {x, y};
    for (int i = 0; i + 1 < length; i++) {
        float dx = way[i + 1][0] - way[i][0], dy = way[i + 1][1] - way[i][1], ln = dx * dx + dy * dy;
        float t = ln > 0 ? ((x - way[i][0]) * dx + (y - way[i][1]) * dy) / ln : 0;
        t = t < 0 ? 0 : t > 1 ? 1 : t;
        float c[2] = {way[i][0] + dx * t, way[i][1] + dy * t}, d = gap(c, me);
        if (d < best) { best = d; s = along[i] + root(ln) * t; }
    }
    *off = best;
    return s;
}

}  // namespace route
