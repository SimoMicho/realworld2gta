// RealWorld2GTA in-game helper, a ScriptHookV plugin for single player.
// F9 takes the player (and the car they sit in) to the generated map, F9 again brings them back.
// While the player is there, a minimap of the town covers the game's empty radar, and F10 opens the whole map.
// Reads <GTA>\rw2gta.txt: "x y z heading", the name of the place, and "west north size" of the map picture.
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
int _fltused = 0;
void* memset(void* p, int v, unsigned long long n) { volatile char* c = (volatile char*)p; while (n--) *c++ = (char)v; return p; }
}

static HMODULE self;
static char dir[600], text[1024];
static const char* place = "the generated map";
static float target[4], home[4], chart[3];      // chart: west and north edge of the picture, its size in metres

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

static bool load() {
    char path[640]; int n = 0;
    for (const char* p = dir; *p; p++) path[n++] = *p;
    for (const char* p = "rw2gta.txt"; *p; p++) path[n++] = *p;
    path[n] = 0;
    HANDLE h = CreateFileA(path, 0x80000000, 7, 0, 3, 0, 0);
    if (h == (HANDLE)-1) return false;
    DWORD size = 0;
    ReadFile(h, text, sizeof(text) - 1, &size, 0);
    CloseHandle(h);
    text[size] = 0;
    char* p = numbers(text, target, 4);
    while (*p && *p != '\n') p++;
    if (*p && p[1]) place = p + 1;
    char* q = p + (*p != 0);
    while (*q && *q != '\n') { if (*q == '\r') *q = 0; q++; }
    if (*q) { *q = 0; numbers(q + 1, chart, 3); }
    return true;
}

// A mission would fail as soon as its player disappears, so its scripts end first. Nothing is saved by this.
static void pause_story() {
    static const char* scripts[] = {"replay_controller", "flow_controller", "mission_triggerer_a", "mission_triggerer_b",
                                    "mission_triggerer_c", "mission_triggerer_d", "armenian1", "respawn_controller"};
    if (*call(0xD3C2E180A40F031E) & 1) call(0xD220BDD222AC4A1E);    // STOP_CUTSCENE_IMMEDIATELY
    for (const char* s : scripts) call(0x9DC711BC69C548DF, s);      // TERMINATE_ALL_SCRIPTS_WITH_THIS_NAME
    scriptWait(1500);
    tell("Story missions are off until you restart the game. Do not save now.");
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
static const char* ARROW = "rw2gta_chart_arrow";

static void rect(float x, float y, float w, float h, int c, int a) {
    call(0x3A618A217E5154F0, x, y, w, h, c, c, c, a, 0);            // DRAW_RECT
}

static void arrow(float x, float y, float size, float aspect, float heading) {
    call(0xE7FFAE5EBF23D890, ARROW, "arrow", x, y, size / aspect, size, -heading, 255, 255, 255, 255, 0, 0);   // DRAW_SPRITE
}

// Called every frame. `whole` shows the full map, otherwise the minimap in the place of the radar.
static void draw_chart(bool whole) {
    if (chart[2] < 1) return;
    u64 ped = *call(0xD80958FC74E988A6);
    u64* q = call(0x3FEF770D40960D5A, ped, 1);                      // GET_ENTITY_COORDS
    float u = (real(q[0]) - chart[0]) / chart[2], v = (chart[1] - real(q[1])) / chart[2];
    if (u < -0.1f || u > 1.1f || v < -0.1f || v > 1.1f) return;
    if (*call(0xB0034A223497FFCB) & 1 || *call(0xB16FCE9DDC7BA182) & 1) return;      // pause menu, faded out
    bool ready = true;
    const char* needed[] = {PICTURE, ARROW};
    for (const char* d : needed)
        if (!(*call(0x0145F696AAAAD2E4, d) & 1)) { call(0xDFA2EF8E04127DD5, d, 0); ready = false; }
    if (!ready) return;
    float aspect = real(*call(0xF1307EF624A80D87, 0)), heading = real(*call(0xE83D4F9BA2A38914, ped));
    call(0x61BB1D9B3A95D802, 7);                                    // SET_SCRIPT_GFX_DRAW_ORDER: above the radar
    if (whole) {
        float h = 0.86f, w = h / aspect;
        rect(0.5f, 0.5f, w + 0.012f / aspect, h + 0.012f, 15, 235);
        call(0xE7FFAE5EBF23D890, PICTURE, "chart", 0.5f, 0.5f, w, h, 0.0f, 255, 255, 255, 255, 0, 0);
        arrow(0.5f + (u - 0.5f) * w, 0.5f + (v - 0.5f) * h, 0.035f, aspect, heading);
        call(0x66E0276CC5F6B9DA, 4);
        call(0x07C837F9A01C34C9, 1.0f, 0.5f);
        call(0xC02F4DBFB51D988B, 1);
        call(0x2513DFB0FB8400FE);
        call(0x25FBB336DF1804CB, "STRING");
        call(0x6C188BE134E074AA, place);
        call(0xCD015E5BB0D96A57, 0.5f, 0.025f, 0);
    } else if (!(*call(0x157F93B036700462) & 1)) {                  // IS_RADAR_HIDDEN
        float edge = (1 - real(*call(0xBAF107B6BB2C97F0))) / 2;     // the radar keeps to the safe zone
        float w = 0.25f / aspect, h = 0.1585f, x = edge + w / 2, y = 1 - edge - 0.1762f + h / 2;
        bool driving = *call(0x997ABD671D25CA0B, ped, 0) & 1;
        float dv = (driving ? 130.0f : 75.0f) / chart[2], du = dv * w * aspect / h;
        rect(x, y, w, h, 40, 255);
        // the part of the view that lies on the picture, so that nothing repeats beyond its edge
        float u0 = u - du, u1 = u + du, v0 = v - dv, v1 = v + dv;
        float a0 = u0 < 0 ? 0 : u0, a1 = u1 > 1 ? 1 : u1, b0 = v0 < 0 ? 0 : v0, b1 = v1 > 1 ? 1 : v1;
        if (a1 > a0 && b1 > b0) {
            float left = x - w / 2, top = y - h / 2, sx = w / (2 * du), sy = h / (2 * dv);
            call(0x95812F9B26074726, PICTURE, "chart", left + ((a0 + a1) / 2 - u0) * sx, top + ((b0 + b1) / 2 - v0) * sy,
                 (a1 - a0) * sx, (b1 - b0) * sy, a0, b0, a1, b1, 0.0f, 255, 255, 255, 255, 0);        // DRAW_SPRITE_ARX_WITH_UV
        }
        arrow(x, y, 0.022f, aspect, heading);
    }
    call(0x61BB1D9B3A95D802, 4);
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
    } else {
        call(0xC54A08C85AE4D410, 0.0f);
        call(0x5E5E99285AE812DB);                                               // RESET_DEEP_OCEAN_SCALER
        if (quad >= 0) call(0xB1252E3E59A82AAF, quad);                          // REMOVE_EXTRA_CALMING_QUAD
        quad = -1;
    }
}

static void main_loop() {
    if (!load()) return;
    scriptWait(8000);
    char hello[300]; int n = 0;
    for (const char* p = "RealWorld2GTA: press F9 to visit "; *p; p++) hello[n++] = *p;
    for (const char* p = place; *p && n < 280; p++) hello[n++] = *p;
    hello[n] = 0;
    tell(hello);
    bool away = false, whole = false;
    for (;;) {
        scriptWait(0);
        if (GetAsyncKeyState(0x79) & 1) whole = !whole;
        draw_chart(whole);
        calm_water();
        if (!(GetAsyncKeyState(0x78) & 1)) continue;
        if (!away) {
            u64* p = call(0x3FEF770D40960D5A, *call(0xD80958FC74E988A6), 1);         // GET_ENTITY_COORDS
            for (int i = 0; i < 3; i++) home[i] = real(p[i]);
        }
        go(away ? home : target);
        away = !away;
        tell(away ? "Press F9 to go back, F10 for the town map." : "Press F9 to visit the generated map.");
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
