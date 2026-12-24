// RealWorld2GTA.exe: starts the bundled Python without a console window.
// Built without a Windows SDK: see tools/build_windows.py.
typedef unsigned long DWORD;
typedef void* HANDLE;
typedef wchar_t W;
struct Startup { DWORD cb; W *a, *b, *c; DWORD d[8]; unsigned short e, f; void* g; HANDLE h[3]; };
struct Process { HANDLE process, thread; DWORD pid, tid; };
extern "C" {
__declspec(dllimport) DWORD GetModuleFileNameW(void*, W*, DWORD);
__declspec(dllimport) int CreateProcessW(const W*, W*, void*, void*, int, DWORD, void*, const W*, Startup*, Process*);
__declspec(dllimport) void ExitProcess(unsigned);
__declspec(dllimport) int MessageBoxW(void*, const W*, const W*, unsigned);
void* memset(void* p, int v, unsigned long long n) { volatile char* c = (volatile char*)p; while (n--) *c++ = (char)v; return p; }
}
static W dir[2048], command[2300];
static Startup startup;
static Process process;

extern "C" void start() {
    int n = (int)GetModuleFileNameW(0, dir, 2000), k = 0;
    while (n > 0 && dir[n - 1] != L'\\') n--;
    dir[n] = 0;
    command[k++] = L'"';
    for (int i = 0; i < n; i++) command[k++] = dir[i];
    for (const W* p = L"python\\pythonw.exe\" -m rw2gta.app"; *p; p++) command[k++] = *p;
    startup.cb = sizeof startup;
    if (!CreateProcessW(0, command, 0, 0, 0, 0, 0, dir, &startup, &process)) {
        MessageBoxW(0, L"The \"python\" folder is missing. Unpack the whole ZIP file and start RealWorld2GTA.exe from there.", L"RealWorld2GTA", 16);
        ExitProcess(1);
    }
    ExitProcess(0);
}
