// RealWorld2GTA in-game helper, a ScriptHookV plugin for single player.
// F9 takes the player (and the car they sit in) to the generated map, F9 again brings them back.
// Reads <GTA>\rw2gta.txt: "x y z heading" on the first line, the name of the place on the second.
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
static float target[4], home[4];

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
    char* p = text;
    for (int i = 0; i < 4; i++) {
        while (*p == ' ') p++;
        double sign = 1, v = 0, scale = 1;
        if (*p == '-') { sign = -1; p++; }
        for (; *p >= '0' && *p <= '9'; p++) v = v * 10 + (*p - '0');
        if (*p == '.') for (p++; *p >= '0' && *p <= '9'; p++) { scale /= 10; v += (*p - '0') * scale; }
        target[i] = (float)(sign * v);
    }
    while (*p && *p != '\n') p++;
    if (*p && p[1]) place = p + 1;
    for (char* q = p + (*p != 0); *q; q++) if (*q == '\r' || *q == '\n') { *q = 0; break; }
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

static void main_loop() {
    if (!load()) return;
    scriptWait(8000);
    char hello[300]; int n = 0;
    for (const char* p = "RealWorld2GTA: press F9 to visit "; *p; p++) hello[n++] = *p;
    for (const char* p = place; *p && n < 280; p++) hello[n++] = *p;
    hello[n] = 0;
    tell(hello);
    bool away = false;
    for (;;) {
        scriptWait(0);
        if (!(GetAsyncKeyState(0x78) & 1)) continue;
        if (!away) {
            u64* p = call(0x3FEF770D40960D5A, *call(0xD80958FC74E988A6), 1);         // GET_ENTITY_COORDS
            for (int i = 0; i < 3; i++) home[i] = real(p[i]);
        }
        go(away ? home : target);
        away = !away;
        tell(away ? "Press F9 to go back." : "Press F9 to visit the generated map.");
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
