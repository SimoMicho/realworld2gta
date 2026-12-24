// rw2gta developer console: a ScriptHookV plugin for single player.
// Reads native calls from <GTA>\rw2gta_dev\in.txt and writes the results to out.txt, so
// automated tests can teleport, move the camera and query the world without a keyboard.
//
// in.txt:  first line is a run id; a file with a new id is run once. Then one command a line:
//   wait <ms>
//   n <hash hex> [args]     i<int> f<float> s<text without spaces> p (player ped) r (last result) o<k> (out slot k)
//   peds | vehicles         counts of what is alive around the player
//   list                    every vehicle: handle, position, speed
//   quit                    ends the game at once, nothing is saved
// out.txt: "<line> <hex result> <x> <y> <z> | <out slot floats>", ending with "done <id>".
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
__declspec(dllimport) int worldGetAllPeds(int*, int);
__declspec(dllimport) int worldGetAllVehicles(int*, int);

extern "C" {
__declspec(dllimport) HANDLE CreateFileA(const char*, DWORD, DWORD, void*, DWORD, DWORD, HANDLE);
__declspec(dllimport) int ReadFile(HANDLE, void*, DWORD, DWORD*, void*);
__declspec(dllimport) int WriteFile(HANDLE, const void*, DWORD, DWORD*, void*);
__declspec(dllimport) int CloseHandle(HANDLE);
__declspec(dllimport) HANDLE GetCurrentProcess();
__declspec(dllimport) int TerminateProcess(HANDLE, unsigned);
__declspec(dllimport) DWORD GetModuleFileNameA(HMODULE, char*, DWORD);
int _fltused = 0;
void* memset(void* p, int v, unsigned long long n) { volatile char* c = (volatile char*)p; while (n--) *c++ = (char)v; return p; }
}

static HMODULE self;
static char in[65536], out[262144], dir[600], path[700], last_id[64];
static int n_out;
static u64 slots[8][4];

static void put(char c) { if (n_out < (int)sizeof(out) - 1) out[n_out++] = c; }
static void puts_(const char* s) { while (*s) put(*s++); }
static void put_hex(u64 v) { for (int i = 60; i >= 0; i -= 4) put("0123456789abcdef"[(v >> i) & 15]); }
static void put_int(long long v) {
    char b[24]; int k = 0;
    if (v < 0) { put('-'); v = -v; }
    do { b[k++] = (char)('0' + v % 10); v /= 10; } while (v);
    while (k) put(b[--k]);
}
static void put_float(float f) {
    if (!(f > -1e9f && f < 1e9f)) { puts_("nan"); return; }
    if (f < 0) { put('-'); f = -f; }
    long long m = (long long)((double)f * 1000.0 + 0.5);
    put_int(m / 1000); put('.');
    put((char)('0' + m / 100 % 10)); put((char)('0' + m / 10 % 10)); put((char)('0' + m % 10));
}
static float as_float(u64 v) { unsigned x = (unsigned)v; return *(float*)&x; }
static bool same(const char* a, const char* b) { while (*a && *a == *b) { a++; b++; } return *a == *b; }
static double number(const char* s) {
    double sign = 1, v = 0, scale = 1;
    if (*s == '-') { sign = -1; s++; }
    for (; *s >= '0' && *s <= '9'; s++) v = v * 10 + (*s - '0');
    if (*s == '.') for (s++; *s >= '0' && *s <= '9'; s++) { scale /= 10; v += (*s - '0') * scale; }
    return sign * v;
}
static u64 hex(const char* s) {
    u64 v = 0;
    for (; *s; s++) v = v * 16 + (*s <= '9' ? *s - '0' : (*s | 32) - 'a' + 10);
    return v;
}
static const char* file(const char* name) {
    int n = 0;
    for (const char* p = dir; *p; p++) path[n++] = *p;
    for (const char* p = name; *p; p++) path[n++] = *p;
    path[n] = 0;
    return path;
}
static int read_input() {
    HANDLE h = CreateFileA(file("in.txt"), 0x80000000, 7, 0, 3, 0, 0);
    if (h == (HANDLE)-1) return 0;
    DWORD n = 0;
    ReadFile(h, in, sizeof(in) - 1, &n, 0);
    CloseHandle(h);
    in[n] = 0;
    return (int)n;
}
static void write_output() {
    HANDLE h = CreateFileA(file("out.txt"), 0x40000000, 1, 0, 2, 0, 0);
    if (h == (HANDLE)-1) return;
    DWORD n = 0;
    WriteFile(h, out, (DWORD)n_out, &n, 0);
    CloseHandle(h);
}

static void run() {
    static int handles[2048];
    static char* words[40];
    u64 result = 0;
    int line_no = 0;
    char* p = in;
    n_out = 0;
    while (*p) {
        int n = 0;
        while (*p && *p != '\n') {
            while (*p == ' ' || *p == '\r') *p++ = 0;
            if (!*p || *p == '\n') break;
            if (n < 40) words[n++] = p;
            while (*p && *p != ' ' && *p != '\r' && *p != '\n') p++;
        }
        if (*p) *p++ = 0;
        line_no++;
        if (line_no == 1 || !n) continue;
        put_int(line_no); put(' ');
        if (same(words[0], "wait") && n > 1) {
            scriptWait((DWORD)number(words[1])); puts_("ok");
        } else if (same(words[0], "quit")) {
            puts_("ok\n"); write_output(); TerminateProcess(GetCurrentProcess(), 0);
        } else if (same(words[0], "peds")) {
            put_int(worldGetAllPeds(handles, 2048));
        } else if (same(words[0], "vehicles")) {
            put_int(worldGetAllVehicles(handles, 2048));
        } else if (same(words[0], "list")) {
            int found = worldGetAllVehicles(handles, 2048);
            for (int i = 0; i < found; i++) {
                nativeInit(0x3FEF770D40960D5Aull); nativePush64((u64)handles[i]); nativePush64(1);  // GET_ENTITY_COORDS
                u64* r = nativeCall();
                float at[3] = {as_float(r[0]), as_float(r[1]), as_float(r[2])};
                nativeInit(0xD5037BA82E12416Full); nativePush64((u64)handles[i]);                   // GET_ENTITY_SPEED
                float speed = as_float(*nativeCall());
                put('\n'); put_int(handles[i]);
                for (int k = 0; k < 3; k++) { put(' '); put_float(at[k]); }
                put(' '); put_float(speed);
            }
        } else if (same(words[0], "n") && n > 1) {
            u64 args[32]; int used[8]; int outs = 0;
            for (int i = 2; i < n && i < 34; i++) {
                char* a = words[i];
                u64 v = 0;
                if (a[0] == 'i') v = (u64)(long long)number(a + 1);
                else if (a[0] == 'f') { float f = (float)number(a + 1); v = *(unsigned*)&f; }
                else if (a[0] == 's') v = (u64)(a + 1);
                else if (a[0] == 'r') v = result;
                else if (a[0] == 'o') { int k = (a[1] - '0') & 7; v = (u64)slots[k]; if (outs < 8) used[outs++] = k; }
                else if (a[0] == 'p') { nativeInit(0xD80958FC74E988A6ull); v = *nativeCall(); }
                args[i - 2] = v;
            }
            nativeInit(hex(words[1]));
            for (int i = 0; i < n - 2 && i < 32; i++) nativePush64(args[i]);
            u64* r = nativeCall();
            if (r) {
                u64 a = r[0], b = r[1], c = r[2];
                result = a;
                put_hex(a); put(' '); put_float(as_float(a)); put(' '); put_float(as_float(b)); put(' '); put_float(as_float(c));
            }
            for (int i = 0; i < outs; i++) {
                puts_(" | ");
                for (int j = 0; j < 3; j++) { put_float(as_float(slots[used[i]][j])); put(' '); }
            }
        } else puts_("unknown command");
        put('\n');
        write_output();
    }
}

static void main_loop() {
    n_out = 0; puts_("ready\n"); write_output();
    for (bool first = true;; first = false) {
        scriptWait(200);
        if (!read_input()) continue;
        char id[64]; int k = 0;
        while (k < 63 && in[k] && in[k] != '\r' && in[k] != '\n') { id[k] = in[k]; k++; }
        id[k] = 0;
        if (!k || same(id, last_id)) continue;
        for (int i = 0; i <= k; i++) last_id[i] = id[i];
        if (first) continue;  // left over from an earlier session
        run();
        puts_("done "); puts_(id); put('\n');
        write_output();
    }
}

extern "C" int __stdcall DllMain(HMODULE module, DWORD reason, void*) {
    if (reason == 1) {
        self = module;
        int n = (int)GetModuleFileNameA(module, dir, 512);
        while (n > 0 && dir[n - 1] != '\\') n--;
        const char* sub = "rw2gta_dev\\";
        while (*sub) dir[n++] = *sub++;
        dir[n] = 0;
        scriptRegister(module, main_loop);
    } else if (reason == 0) {
        scriptUnregister(module);
    }
    return 1;
}
