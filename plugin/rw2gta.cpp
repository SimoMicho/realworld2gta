// RealWorld2GTA in-game helper, a ScriptHookV plugin for single player.
// F9 takes the player (and the car they sit in) to the generated map, F9 again brings them back.
// While the player is there, a minimap of the town covers the game's empty radar. F10 opens a map over the whole screen, where a
// click sets a waypoint; the fastest way there is drawn on both maps, with directions at every turn.
// Reads <GTA>\rw2gta.txt: "x y z heading", the name of the place, "west north size" of the map picture, then optional lines
// ("miles", "alone" for a map in the place of Los Santos, "weather NAME", "room X Y Z REACH", "person ..." as in people.h) and the streets as rw2gta/routes.py writes them.
// Built without a Windows SDK: see plugin/build.sh.
typedef unsigned long long u64;
typedef unsigned long DWORD;
typedef void* HANDLE;
struct HINSTANCE__;
typedef HINSTANCE__* HMODULE;

__declspec(dllimport) void scriptWait(DWORD);
__declspec(dllimport) void scriptRegister(HMODULE, void (*)());
__declspec(dllimport) void scriptUnregister(HMODULE);
__declspec(dllimport) void nativeInit(u64);
__declspec(dllimport) void nativePush64(u64);
__declspec(dllimport) u64* nativeCall();

extern "C" {
__declspec(dllimport) HANDLE CreateFileA(const char*, DWORD, DWORD, void*, DWORD, DWORD, HANDLE);
__declspec(dllimport) int ReadFile(HANDLE, void*, DWORD, DWORD*, void*);
__declspec(dllimport) int CloseHandle(HANDLE);
__declspec(dllimport) DWORD GetModuleFileNameA(HMODULE, char*, DWORD);
__declspec(dllimport) short GetAsyncKeyState(int);
__declspec(dllimport) HANDLE GetForegroundWindow();
__declspec(dllimport) DWORD GetWindowThreadProcessId(HANDLE, DWORD*);
__declspec(dllimport) DWORD GetCurrentProcessId();
int _fltused = 0;
void* memset(void* p, int v, unsigned long long n) { volatile char* c = (volatile char*)p; while (n--) *c++ = (char)v; return p; }
void* memcpy(void* p, const void* q, unsigned long long n) { volatile char* c = (volatile char*)p; const char* d = (const char*)q; while (n--) *c++ = *d++; return p; }
}
#include "route.h"

static HMODULE self;
static char dir[600], text[8 << 20];
static const char* place = "the generated map";
static float target[4], home[4], chart[3];      // chart: west and north edge of the picture, its size in metres
static bool miles = false;
static bool alone = false;                      // the map lies where Los Santos was: there is nothing to go back to
static float room[256][4];                      // lamps in rooms one can walk into: position and reach
static int rooms = 0;
static const char* weather = 0;                 // of the climate, or 0 for the game's own

static u64 arg(float v) { return *(unsigned*)&v; }
static u64 arg(int v) { return (u64)(long long)v; }
static u64 arg(u64 v) { return v; }
static u64 arg(const char* v) { return (u64)v; }
template <class... A> static u64* call(u64 native, A... a) {
    nativeInit(native);
    (nativePush64(arg(a)), ...);
    return nativeCall();
}
static float real(u64 v) { unsigned x = (unsigned)v; return *(float*)&x; }

static void tell(const char* message) {
    call(0x202709F4C58A0424, "STRING");             // BEGIN_TEXT_COMMAND_THEFEED_POST
    call(0x6C188BE134E074AA, message);              // ADD_TEXT_COMPONENT_SUBSTRING_PLAYER_NAME
    call(0x2ED7843F8F801023, 0, 0);                 // END_TEXT_COMMAND_THEFEED_POST_TICKER
}

// Keys count only while the game is the window in front.
static bool focused() {
    DWORD process = 0;
    GetWindowThreadProcessId(GetForegroundWindow(), &process);
    return process == GetCurrentProcessId();
}
static bool key(int code) { return (GetAsyncKeyState(code) & 1) && focused(); }
static bool down(int code) { return (GetAsyncKeyState(code) & 0x8000) && focused(); }

static void player(float* out) {
    u64* q = call(0x3FEF770D40960D5A, *call(0xD80958FC74E988A6), 1);        // GET_ENTITY_COORDS
    out[0] = real(q[0]); out[1] = real(q[1]);
}

static char* numbers(char* p, float* out, int count) {
    for (int i = 0; i < count; i++) {
        while (*p == ' ') p++;
        double sign = 1, v = 0, scale = 1;
        if (*p == '-') { sign = -1; p++; }
        for (; *p >= '0' && *p <= '9'; p++) v = v * 10 + (*p - '0');
        if (*p == '.') for (p++; *p >= '0' && *p <= '9'; p++) { scale /= 10; v += (*p - '0') * scale; }
        out[i] = (float)(sign * v);
    }
    return p;
}

static bool starts(const char* p, const char* word) { while (*word) if (*p++ != *word++) return false; return true; }

#include "people.h"

static bool load() {
    char path[640]; int n = 0;
    for (const char* p = dir; *p; p++) path[n++] = *p;
    for (const char* p = "rw2gta.txt"; *p; p++) path[n++] = *p;
    path[n] = 0;
    HANDLE h = CreateFileA(path, 0x80000000, 7, 0, 3, 0, 0);
    if (h == (HANDLE)-1) return false;
    DWORD size = 0;
    ReadFile(h, text, sizeof(text) - 1, &size, 0);          // the rest of the buffer is zero
    CloseHandle(h);
    text[size] = 0;
    char* p = numbers(text, target, 4);
    while (*p && *p != '\n') p++;
    if (*p && p[1]) place = p + 1;
    char* q = p + (*p != 0);
    while (*q && *q != '\n') { if (*q == '\r') *q = 0; q++; }
    if (!*q) return true;
    *q = 0;
    q = numbers(q + 1, chart, 3);
    while (*q && *q != '\n') q++;
    if (*q) q++;
    while (*q) {                                    // optional lines, then the streets
        if (starts(q, "names ")) { route::parse(q); break; }
        char* line = q;
        q = route::cut(q);
        if (starts(line, "miles")) miles = true;
        if (starts(line, "alone")) alone = true;
        if (starts(line, "weather ")) weather = line + 8;
        if (starts(line, "person ")) people::add(line + 7);
        if (starts(line, "room ") && rooms < 256) numbers(line + 5, room[rooms++], 4);
    }
    return true;
}

// A mission would fail as soon as its player disappears, so its scripts end first. Nothing is saved by this.
static void pause_story() {
    static const char* scripts[] = {"replay_controller", "flow_controller", "mission_triggerer_a", "mission_triggerer_b",
                                    "mission_triggerer_c", "mission_triggerer_d", "armenian1", "respawn_controller", "comms_controller"};
    if (*call(0xD3C2E180A40F031E) & 1) call(0xD220BDD222AC4A1E);    // STOP_CUTSCENE_IMMEDIATELY
    for (const char* s : scripts) call(0x9DC711BC69C548DF, s);      // TERMINATE_ALL_SCRIPTS_WITH_THIS_NAME
    scriptWait(1500);
    tell("Story missions and the phone are off until you restart the game. Do not save now.");
}

static void go(const float* to) {
    call(0x891B5B39AC6302AF, 400);                                  // DO_SCREEN_FADE_OUT
    scriptWait(500);
    if (*call(0xA33CDCCDA663159E) & 1) pause_story();               // GET_MISSION_FLAG
    u64 ped = *call(0xD80958FC74E988A6), body = ped;
    if (*call(0x997ABD671D25CA0B, ped, 0) & 1) body = *call(0x9A9112A0FE9A4713, ped, 0);
    call(0x239A3351AC1DA385, body, to[0], to[1], to[2] + 1.0f, 0, 0, 0);     // SET_ENTITY_COORDS_NO_OFFSET
    call(0x8E2530AA8ADA980E, body, to[3]);                          // SET_ENTITY_HEADING
    call(0x428CA6DBD1094446, body, 1);                              // held in the air until the ground has loaded
    u64 z[3] = {0, 0, 0};
    for (int i = 0; i < 150; i++) {
        call(0x07503F7948F491A7, to[0], to[1], to[2]);              // REQUEST_COLLISION_AT_COORD
        scriptWait(100);
        if (i > 15 && (*call(0xC906A7DAB05C8D2B, to[0], to[1], to[2] + 4.0f, (u64)z, 0, 0) & 1)) break;
    }
    if (z[0]) call(0x239A3351AC1DA385, body, to[0], to[1], real(z[0]) + 1.05f, 0, 0, 0);
    call(0x428CA6DBD1094446, body, 0);
    call(0xD4E8E24955024033, 600);                                  // DO_SCREEN_FADE_IN
}

static const char* PICTURE = "rw2gta_chart";
static const char* SHAPES = "rw2gta_chart_arrow";       // arrow, dot and pin, all white
struct Colour { int r, g, b, a; };
static const Colour WHITE = {255, 255, 255, 255}, ROUTE = {150, 90, 235, 255}, GOAL = {240, 200, 80, 255};

static void rect(float x, float y, float w, float h, int c, int a) {
    call(0x3A618A217E5154F0, x, y, w, h, c, c, c, a, 0);            // DRAW_RECT
}

static void shape(const char* name, float x, float y, float size, float aspect, float turn, Colour c) {
    call(0xE7FFAE5EBF23D890, SHAPES, name, x, y, size / aspect, size, turn, c.r, c.g, c.b, c.a, 0, 0);         // DRAW_SPRITE
}

static void label(float x, float y, float scale, const char* message, bool centre = true, Colour c = WHITE) {
    call(0x66E0276CC5F6B9DA, 4);                                    // SET_TEXT_FONT
    call(0x07C837F9A01C34C9, 1.0f, scale);                          // SET_TEXT_SCALE
    call(0xBE6B23FFA53FB442, c.r, c.g, c.b, c.a);                   // SET_TEXT_COLOUR
    call(0xC02F4DBFB51D988B, (int)centre);                          // SET_TEXT_CENTRE
    call(0x2513DFB0FB8400FE);                                       // SET_TEXT_OUTLINE
    call(0x25FBB336DF1804CB, "STRING");                             // BEGIN_TEXT_COMMAND_DISPLAY_TEXT
    call(0x6C188BE134E074AA, message);
    call(0xCD015E5BB0D96A57, x, y, 0);                              // END_TEXT_COMMAND_DISPLAY_TEXT
}

static void click(const char* sound) { call(0x67C540AA08E4A6F5, -1, sound, "HUD_FRONTEND_DEFAULT_SOUNDSET", 1); }      // PLAY_SOUND_FRONTEND

struct Writer {                                                     // builds a short line of text
    char to[200]; int n = 0;
    Writer& add(const char* s) { while (*s && n < 198) to[n++] = *s++; to[n] = 0; return *this; }
    Writer& add(int v) {
        char b[12]; int k = 0;
        do { b[k++] = (char)('0' + v % 10); v /= 10; } while (v && k < 11);
        while (k && n < 198) to[n++] = b[--k];
        to[n] = 0;
        return *this;
    }
    Writer& distance(float metres) {
        if (metres < 0) metres = 0;
        float small = miles ? metres * 3.2808f : metres, big = miles ? metres / 1609.34f : metres / 1000;
        if (small < 1000) return add((int)(small / 10 + 0.5f) * 10).add(miles ? " ft" : " m");
        int tenths = (int)(big * 10 + 0.5f);
        return add(tenths / 10).add(".").add(tenths % 10).add(miles ? " mi" : " km");
    }
};

// ---------------------------------------------------------------- the waypoint and the way to it

static bool have_goal = false, routed = false;
static float goal[2], goal_z, travelled;                            // travelled: metres of the route behind the player
static bool goal_z_known;

static void set_goal(float x, float y, bool tell_game) {
    goal[0] = x; goal[1] = y;
    have_goal = true; goal_z_known = false; travelled = 0;
    float me[2]; player(me);
    routed = route::find(me[0], me[1], x, y);
    if (tell_game) call(0xFE43368D2AA4F2FC, x, y);                  // SET_NEW_WAYPOINT
}

static void clear_goal() {
    have_goal = routed = false;
    call(0xA7E4E2D361C2627F);                                       // SET_WAYPOINT_OFF
}

static bool on_chart(float x, float y, float margin = 0) {
    return x > chart[0] - margin && x < chart[0] + chart[2] + margin && y < chart[1] + margin && y > chart[1] - chart[2] - margin;
}

// Called every frame: takes over a waypoint set in the game's own map, notices arrival and finds a new way after a wrong turn.
static void guide() {
    static int frame = 0, lost = 0;
    static bool was_active = false;
    static float known[2];
    float me[2]; player(me);
    if (++frame % 20 == 0) {
        bool active = *call(0x1DD1F58F493F1DA5) & 1;                // IS_WAYPOINT_ACTIVE
        if (active) {
            u64* q = call(0xFA7C7F0AADF25D09, *call(0x1BEDE233E6CD2A1F, 8));             // GET_BLIP_INFO_ID_COORD of the waypoint
            float p[2] = {real(q[0]), real(q[1])};
            if (!was_active || route::gap(p, known) > 3) {
                known[0] = p[0]; known[1] = p[1];
                if (on_chart(p[0], p[1]) && (!have_goal || route::gap(p, goal) > 3)) set_goal(p[0], p[1], false);
            }
        } else if (was_active && have_goal) {
            have_goal = routed = false;                             // taken away in the game's own map
        }
        was_active = active;
    }
    if (!have_goal || !on_chart(me[0], me[1], 200)) return;
    if (route::gap(me, goal) < 14) {
        clear_goal();
        was_active = false;
        click("WAYPOINT_SET");
        tell("You have arrived.");
        return;
    }
    if (routed && frame % 6 == 0) {
        float off;
        travelled = route::progress(me[0], me[1], &off);
        lost = off > 28 ? lost + 1 : 0;
        if (lost > 15) { lost = 0; routed = route::find(me[0], me[1], goal[0], goal[1]); travelled = 0; }
    }
    if (route::gap(me, goal) < 350) {                               // a column of light at the goal
        if (!goal_z_known && frame % 15 == 0) {
            u64 z[2] = {0, 0};
            if (*call(0xC906A7DAB05C8D2B, goal[0], goal[1], 900.0f, (u64)z, 0, 0) & 1) { goal_z = real(z[0]); goal_z_known = true; }
        }
        if (goal_z_known) call(0x28477EC23D892089, 1, goal[0], goal[1], goal_z - 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 3.0f, 3.0f, 60.0f,
                               GOAL.r, GOAL.g, GOAL.b, 70, 0, 0, 2, 0, 0, 0, 0);          // DRAW_MARKER
    }
}

// ---------------------------------------------------------------- the picture

// A piece of the map on the screen: centre and size there, and the part of the picture it shows.
struct Window {
    float x, y, w, h, u, v, du, dv;                                 // du, dv: half of the shown part
    float at_x(float px) const { return x + (px - u) / (2 * du) * w; }
    float at_y(float py) const { return y + (py - v) / (2 * dv) * h; }
    bool holds(float sx, float sy, float rim = 0) const { return sx > x - w / 2 + rim && sx < x + w / 2 - rim && sy > y - h / 2 + rim && sy < y + h / 2 - rim; }
};
static float to_u(float x) { return (x - chart[0]) / chart[2]; }
static float to_v(float y) { return (chart[1] - y) / chart[2]; }

static void draw_picture(const Window& m) {
    // the part of the view that lies on the picture, so that nothing repeats beyond its edge
    float u0 = m.u - m.du, u1 = m.u + m.du, v0 = m.v - m.dv, v1 = m.v + m.dv;
    float a0 = u0 < 0 ? 0 : u0, a1 = u1 > 1 ? 1 : u1, b0 = v0 < 0 ? 0 : v0, b1 = v1 > 1 ? 1 : v1;
    if (a1 <= a0 || b1 <= b0) return;
    call(0x95812F9B26074726, PICTURE, "chart", m.at_x((a0 + a1) / 2), m.at_y((b0 + b1) / 2), (a1 - a0) / (2 * m.du) * m.w, (b1 - b0) / (2 * m.dv) * m.h,
         a0, b0, a1, b1, 0.0f, 255, 255, 255, 255, 0);              // DRAW_SPRITE_ARX_WITH_UV
}

static void draw_route(const Window& m, float aspect, float size) {
    if (have_goal && routed) {
        float total = route::along[route::length - 1], metres = 2 * m.dv * chart[2] / m.h;      // per screen height
        float step = size * 0.45f * metres;
        if ((total - travelled) / step > 700) step = (total - travelled) / 700;
        int drawn = 0;
        for (float s = travelled; s < total && drawn < 400; s += step) {
            float p[2];
            route::place(s, p);
            float x = m.at_x(to_u(p[0])), y = m.at_y(to_v(p[1]));
            if (m.holds(x, y, size / 2)) { shape("dot", x, y, size, aspect, 0, ROUTE); drawn++; }
        }
    }
    if (have_goal) {
        float x = m.at_x(to_u(goal[0])), y = m.at_y(to_v(goal[1])), rim = 0.012f;
        float l = m.x - m.w / 2 + rim / aspect, r = m.x + m.w / 2 - rim / aspect, t = m.y - m.h / 2 + rim * 2, b = m.y + m.h / 2;
        x = x < l ? l : x > r ? r : x; y = y < t ? t : y > b ? b : y;                       // stays at the rim while it is outside
        shape("pin", x, y - size * 1.5f, size * 3, aspect, 0, GOAL);
    }
}

// Driving against the route: a new route often begins behind the car.
static bool wrong_way() {
    u64 me = *call(0xD80958FC74E988A6);                             // PLAYER_PED_ID
    if (real(*call(0xD5037BA82E12416F, me)) < 3) return false;      // GET_ENTITY_SPEED
    float a[2], b[2];
    route::place(travelled, a);
    route::place(travelled + 10, b);
    float d = route::gap(a, b);
    if (d < 4) return false;
    float x = real(*call(0x8BB4EF4214E0E6D5, me)), y = real(*call(0x866A4A5FAE349510, me));              // GET_ENTITY_FORWARD_X, _Y
    return ((b[0] - a[0]) * x + (b[1] - a[1]) * y) / d < -0.7f;
}

static void draw_directions(float aspect) {
    if (!have_goal || !routed) return;
    int i = 0;
    while (i < route::turns && route::turn[i].at < travelled + 3) i++;
    float total = route::along[route::length - 1];
    Writer line, rest;
    int way = 0;
    bool back = wrong_way();
    if (back) {
        line.add("Turn around");
    } else if (i < route::turns) {
        const route::Turn& t = route::turn[i];
        static const char* words[] = {"Sharp left", "Turn left", "Keep left", "Straight on", "Keep right", "Turn right", "Sharp right"};
        way = t.way;
        line.distance(t.at - travelled).add("   ").add(words[way + 3]);
        const char* street = route::name[t.name];
        if (*street) line.add(" onto ").add(street);
    } else {
        line.distance(total - travelled).add("   Straight on to your waypoint");
    }
    rest.distance(total - travelled).add(" to go");
    float x = 0.5f, y = 0.93f, w = 0.62f / aspect * 1.2f;
    rect(x, y, w, 0.075f, 10, 170);
    static const float angle[] = {-135, -90, -40, 0, 40, 90, 135};
    shape("arrow", x - w / 2 + 0.04f / aspect, y, 0.045f, aspect, back ? 180 : angle[way + 3], WHITE);
    label(x + 0.02f / aspect, y - 0.034f, 0.46f, line.to);
    label(x + 0.02f / aspect, y + 0.001f, 0.34f, rest.to, true, {200, 200, 200, 255});
}

static bool map_open = false;
static float view_u, view_v, view = 1;                              // middle of the big map and the part of the picture it shows

static bool ready() {
    bool yes = true;
    const char* needed[] = {PICTURE, SHAPES};
    for (const char* d : needed)
        if (!(*call(0x0145F696AAAAD2E4, d) & 1)) { call(0xDFA2EF8E04127DD5, d, 0); yes = false; }     // HAS_ / REQUEST_STREAMED_TEXTURE_DICT
    return yes;
}

// Keeps the screen filled with the map as far as the zoom allows; the bars above and below may cover none of it.
static void keep_inside(float aspect) {
    float least = 120 / chart[2];
    if (view < least) view = least;
    if (view > 1.15f) view = 1.15f;
    float u = view * aspect / 2, v0 = 0.44f * view, v1 = 1 - 0.45f * view;
    view_u = u > 0.5f ? 0.5f : view_u < u ? u : view_u > 1 - u ? 1 - u : view_u;
    view_v = v0 > v1 ? 0.5f : view_v < v0 ? v0 : view_v > v1 ? v1 : view_v;
}

// The map over the whole screen. The mouse sets the waypoint, moves and zooms the map.
static void draw_big_map(float aspect, const float* me, float heading) {
    static float down_x, down_y, last_x, last_y;
    static bool held = false, dragged = false;
    call(0x5F4B6931816E599B, 0);                                    // DISABLE_ALL_CONTROL_ACTIONS
    call(0xAAE7CE1D63167423);                                       // SET_MOUSE_CURSOR_THIS_FRAME
    float mx = real(*call(0x11E65974A982637C, 0, 239)), my = real(*call(0x11E65974A982637C, 0, 240));      // GET_DISABLED_CONTROL_NORMAL: cursor
    float u = view_u + (mx - 0.5f) * view * aspect, v = view_v + (my - 0.5f) * view;
    float zoom = 1;
    if (*call(0xE2587F8CBBD87B1D, 0, 241) & 1 || key(0x21) || key(0xBB) || key(0x6B)) zoom = 0.8f;         // wheel, Page Up, +
    if (*call(0xE2587F8CBBD87B1D, 0, 242) & 1 || key(0x22) || key(0xBD) || key(0x6D)) zoom = 1.25f;
    if (zoom != 1) {                                                // the place under the cursor stays where it is
        float before = view;
        view *= zoom;
        keep_inside(aspect);
        float f = view / before;
        view_u = u + (view_u - u) * f; view_v = v + (view_v - v) * f;
    }
    float pan = view * 0.012f;
    if (down('W') || down(0x26)) view_v -= pan;
    if (down('S') || down(0x28)) view_v += pan;
    if (down('A') || down(0x25)) view_u -= pan;
    if (down('D') || down(0x27)) view_u += pan;
    bool button = down(1);
    if (button && !held) { down_x = last_x = mx; down_y = last_y = my; dragged = false; }
    if (button && held) {
        float dx = (mx - down_x) * aspect, dy = my - down_y;
        if (dx * dx + dy * dy > 0.0001f) dragged = true;
        if (dragged) { view_u -= (mx - last_x) * view * aspect; view_v -= (my - last_y) * view; }
        last_x = mx; last_y = my;
    }
    if (!button && held && !dragged) {
        float x = chart[0] + u * chart[2], y = chart[1] - v * chart[2];
        if (on_chart(x, y)) { set_goal(x, y, true); click("WAYPOINT_SET"); }
    }
    held = button;
    if (key(2) && have_goal) { clear_goal(); click("BACK"); }
    if (key(0x20)) { view_u = to_u(me[0]); view_v = to_v(me[1]); }  // space: back to the player
    keep_inside(aspect);

    call(0x61BB1D9B3A95D802, 7);                                    // SET_SCRIPT_GFX_DRAW_ORDER: above the radar
    rect(0.5f, 0.5f, 1, 1, 24, 255);
    Window m = {0.5f, 0.5f, 1, 1, view_u, view_v, view * aspect / 2, view / 2};
    draw_picture(m);
    draw_route(m, aspect, 0.012f);
    shape("arrow", m.at_x(to_u(me[0])), m.at_y(to_v(me[1])), 0.034f, aspect, -heading, WHITE);
    rect(0.5f, 0.03f, 1, 0.06f, 8, 200);
    label(0.5f, 0.008f, 0.55f, place);
    rect(0.5f, 0.975f, 1, 0.05f, 8, 200);
    label(0.33f, 0.958f, 0.36f, "Click: set waypoint     Right click: remove it     Wheel: zoom");       // 99 letters at most in one text
    label(0.67f, 0.958f, 0.36f, "Drag or WASD: move     Space: your position     F10: close");
    if (have_goal) {
        Writer t;
        if (routed) t.add("Waypoint: ").distance(route::along[route::length - 1] - travelled).add(" by road");
        else t.add("Waypoint: no road leads there");
        label(0.5f, 0.07f, 0.42f, t.to, true, GOAL);
    }
    call(0x61BB1D9B3A95D802, 4);
}

static void draw_minimap(float aspect, const float* me, float heading) {
    if (*call(0x157F93B036700462) & 1) return;                      // IS_RADAR_HIDDEN
    call(0x61BB1D9B3A95D802, 7);
    float edge = (1 - real(*call(0xBAF107B6BB2C97F0))) / 2;         // the radar keeps to the safe zone
    float w = 0.25f / aspect, h = 0.1585f, x = edge + w / 2, y = 1 - edge - 0.1762f + h / 2;
    bool driving = *call(0x997ABD671D25CA0B, *call(0xD80958FC74E988A6), 0) & 1;
    float dv = (driving ? 130.0f : 75.0f) / chart[2], du = dv * w * aspect / h;
    rect(x, y, w, h, 40, 255);
    Window m = {x, y, w, h, to_u(me[0]), to_v(me[1]), du, dv};
    draw_picture(m);
    draw_route(m, aspect, 0.008f);
    shape("arrow", x, y, 0.022f, aspect, -heading, WHITE);
    draw_directions(aspect);
    call(0x61BB1D9B3A95D802, 4);
}

// Called every frame.
static void draw_chart() {
    static int closing = 0;
    if (chart[2] < 1) return;
    float me[2]; player(me);
    bool near = on_chart(me[0], me[1], chart[2] * 0.1f);
    if (*call(0xB0034A223497FFCB) & 1 || *call(0xB16FCE9DDC7BA182) & 1) { map_open = false; return; }      // pause menu, faded out
    if (key(0x79)) {                                                // F10
        if (map_open || near) map_open = !map_open;
        else tell("The town map works while you are there. Press F9 first.");
        if (map_open) { view_u = to_u(me[0]); view_v = to_v(me[1]); view = 700 / chart[2]; key(1); key(2); }
        closing = 15;
    } else if (map_open && key(0x1B)) { map_open = false; closing = 15; }                                   // Esc
    if (!near) { map_open = false; return; }
    if (!map_open && closing) { closing--; call(0x5F4B6931816E599B, 0); }                                   // or Esc opens the pause menu
    if (!ready()) return;
    float aspect = real(*call(0xF1307EF624A80D87, 0)), heading = real(*call(0xE83D4F9BA2A38914, *call(0xD80958FC74E988A6)));
    if (map_open) draw_big_map(aspect, me, heading);
    else draw_minimap(aspect, me, heading);
}

// Rivers and lakes of the map are the game's ocean, whose waves would wash over the banks. It lies still while the player
// is near the map and gets its waves back when they leave.
static void calm_water() {
    static bool still = false;
    static int quad = -1;
    if (chart[2] < 1) return;
    u64* q = call(0x3FEF770D40960D5A, *call(0xD80958FC74E988A6), 1);            // GET_ENTITY_COORDS
    const float margin = 600;
    float x = real(q[0]), y = real(q[1]);
    bool here = x > chart[0] - margin && x < chart[0] + chart[2] + margin && y < chart[1] + margin && y > chart[1] - chart[2] - margin;
    if (here) call(0xB96B00E976BE977F, 0.0f);                                   // SET_DEEP_OCEAN_SCALER
    static int frame = 0;
    if (here && ++frame % 60 == 0) {                                            // the story starts its phone again and again, and Simeon calls
        const char* phone = "cellphone_controller";
        if ((int)*call(0x2C83A9DA6BFFC4F9, (int)4069707824u) > 0) {                           // GET_NUMBER_OF_THREADS_RUNNING_THE_SCRIPT_WITH_THIS_HASH
            call(0x9DC711BC69C548DF, phone);                                    // TERMINATE_ALL_SCRIPTS_WITH_THIS_NAME
            call(0x3BC861DF703E5097);                                           // DESTROY_MOBILE_PHONE
        }
    }
    if (here == still) return;
    still = here;
    if (here) {
        quad = (int)*call(0xFDBF4CDBC07E1706, chart[0] - margin, chart[1] - chart[2] - margin,
                          chart[0] + chart[2] + margin, chart[1] + margin, 0.0f);         // ADD_EXTRA_CALMING_QUAD
        static const u64 waves[] = {0xB8F87EAD7533B176, 0xC3EAD29AB273ECE8, 0xA7A1127490312C36, 0x31727907B2C43C55,
                                    0x405591EC8FD9096D, 0xF751B16FB32ABC1D, 0xB3E6360DDE733E82};
        for (u64 native : waves) call(native, 0.0f);                            // WATER_OVERRIDE_SET_...: shore and ocean waves
        call(0x7C9C0B1EEB1F9072, 0.3f);                                         // ... and small ripples, or it is a mirror
        call(0x6216B116083A7CB4, 0.07f);
        call(0x9F5E6BB6B34540DA, 0.3f);
        call(0xB9854DFDE0D833D6, 0.1f);
        call(0xC54A08C85AE4D410, 1.0f);                                         // WATER_OVERRIDE_SET_STRENGTH
        if (weather) call(0xA43D5C6FE51ADBEF, weather);                         // SET_OVERRIDE_WEATHER
    } else {
        call(0xC54A08C85AE4D410, 0.0f);
        if (weather) call(0x338D2E3477711050);                                  // CLEAR_OVERRIDE_WEATHER
        call(0x5E5E99285AE812DB);                                               // RESET_DEEP_OCEAN_SCALER
        if (quad >= 0) call(0xB1252E3E59A82AAF, quad);                          // REMOVE_EXTRA_CALMING_QUAD
        quad = -1;
    }
}

// The game's sun does not reach into rooms, and their own lamps are only pictures: this lights what stands inside.
static void light_rooms() {
    if (!rooms) return;
    u64* q = call(0x3FEF770D40960D5A, *call(0xD80958FC74E988A6), 1);            // GET_ENTITY_COORDS
    float me[2] = {real(q[0]), real(q[1])};
    int lit = 0;
    for (int i = 0; i < rooms && lit < 8; i++) {
        if (route::gap(me, room[i]) > 45) continue;
        call(0xF2A1B2771A01DBD4, room[i][0], room[i][1], room[i][2], 255, 214, 170, room[i][3], 2.0f);       // DRAW_LIGHT_WITH_RANGE
        lit++;
    }
}

static bool playing() {
    return !(*call(0xD9D2CFFF49FAB35F) & 1) && (*call(0x5A859503B0C08678) & 1)              // IS_PLAYER_SWITCH_IN_PROGRESS, IS_SCREEN_FADED_IN
        && (*call(0x5E9564D8246B909A, *call(0x4F8644AF03D0E0D6)) & 1);                      // IS_PLAYER_PLAYING, PLAYER_ID
}

// The story puts its people into houses that are not there any more: held in the air until the game has started, then taken to the map.
static void arrive() {
    for (int i = 0; i < 1200; i++) {
        call(0x428CA6DBD1094446, *call(0xD80958FC74E988A6), 1);     // FREEZE_ENTITY_POSITION
        if (i > 50 && playing()) break;
        scriptWait(100);
    }
    u64 ped = *call(0xD80958FC74E988A6);
    go(target);
    call(0x428CA6DBD1094446, ped, 0);
}

// Every frame on a map in the place of Los Santos. After a death or an arrest the game wakes the player at a hospital that is gone.
static void stay_on_map() {
    static bool gone = false;
    call(0x7A556143A1C03898, 0.0f, 0.0f);                           // SET_SCENARIO_PED_DENSITY_MULTIPLIER_THIS_FRAME: benches of the old city
    call(0xC9F98AC1884E73A2, 1);                                    // DISABLE_VEHICLE_DISTANTLIGHTS: red and white dots along the old roads at night
    static int frame = 0;
    if (frame++ % 300 == 0) {
        call(0xF796359A959DF65D, 0);                                // SET_DISTANT_CARS_ENABLED
        call(0x9133955F1A2DA957, 1);                                // SET_MINIMAP_IN_PROLOGUE: the game's map shows North Yankton far away instead of Los Santos
        call(0x80D9F74197EA47D9, 0);                                // SET_RANDOM_TRAINS
        call(0x736A718577F39C7D);                                   // DELETE_ALL_TRAINS
    }
    if ((*call(0xD9D2CFFF49FAB35F) & 1) || !(*call(0x5E9564D8246B909A, *call(0x4F8644AF03D0E0D6)) & 1)) gone = true;      // switched, dead or arrested
    if (!playing()) return;                                         // a dark screen alone means nothing: go() makes one itself
    u64 ped = *call(0xD80958FC74E988A6);
    if (gone || real(call(0x3FEF770D40960D5A, ped, 1)[2]) < -40) { gone = false; go(target); }                    // fell through the ground
}

static void main_loop() {
    if (!load()) return;
    if (alone) arrive();
    else scriptWait(8000);
    char hello[300]; int n = 0;
    for (const char* p = (alone ? "RealWorld2GTA: welcome to " : "RealWorld2GTA: press F9 to visit "); *p; p++) hello[n++] = *p;
    for (const char* p = place; *p && n < 280; p++) hello[n++] = *p;
    hello[n] = 0;
    tell(hello);
    bool away = false;
    for (;;) {
        scriptWait(0);
        draw_chart();
        guide();
        calm_water();
        light_rooms();
        people::update();
        if (alone) stay_on_map();
        if (!key(0x78)) continue;
        if (alone) { go(target); continue; }
        if (!away) {
            u64* p = call(0x3FEF770D40960D5A, *call(0xD80958FC74E988A6), 1);         // GET_ENTITY_COORDS
            for (int i = 0; i < 3; i++) home[i] = real(p[i]);
        }
        go(away ? home : target);
        away = !away;
        tell(away ? "Press F9 to go back, F10 for the map with waypoints." : "Press F9 to visit the generated map.");
    }
}

extern "C" int __stdcall DllMain(HMODULE module, DWORD reason, void*) {
    if (reason == 1) {
        self = module;
        int n = (int)GetModuleFileNameA(module, dir, 512);
        while (n > 0 && dir[n - 1] != '\\') n--;
        dir[n] = 0;
        scriptRegister(module, main_loop);
    } else if (reason == 0) {
        scriptUnregister(module);
    }
    return 1;
}
