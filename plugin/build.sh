#!/bin/sh
# usage: build.sh SOURCE.cpp OUTPUT.asi    builds a ScriptHookV plugin on Linux with clang and lld only
# Import libraries come from the .def files below, so no Windows SDK is needed.
set -e
o=$(mktemp -d); trap 'rm -r "$o"' EXIT
BIN=$(dirname "$(readlink -f "$(command -v clang)")")
cat > $o/shv.def <<'D'
LIBRARY ScriptHookV.dll
EXPORTS
?scriptWait@@YAXK@Z
?scriptRegister@@YAXPEAUHINSTANCE__@@P6AXXZ@Z
?scriptUnregister@@YAXPEAUHINSTANCE__@@@Z
?nativeInit@@YAX_K@Z
?nativePush64@@YAX_K@Z
?nativeCall@@YAPEA_KXZ
?worldGetAllPeds@@YAHPEAHH@Z
?worldGetAllVehicles@@YAHPEAHH@Z
D
printf 'LIBRARY KERNEL32.dll\nEXPORTS\nCreateFileA\nReadFile\nWriteFile\nCloseHandle\nGetCurrentProcess\nTerminateProcess\nGetModuleFileNameA\nGetCurrentProcessId\n' > $o/k32.def
printf 'LIBRARY USER32.dll\nEXPORTS\nGetAsyncKeyState\nGetForegroundWindow\nGetWindowThreadProcessId\n' > $o/u32.def
for l in shv k32 u32; do "$BIN/llvm-dlltool" -m i386:x86-64 -d $o/$l.def -l $o/$l.lib; done
clang++ --target=x86_64-pc-windows-msvc -std=c++17 -O1 -ffreestanding -fno-exceptions -fno-rtti -fno-threadsafe-statics -fno-math-errno \
  -mno-stack-arg-probe -fno-stack-protector -c "$1" -o $o/a.obj
lld-link /dll /nodefaultlib /entry:DllMain /implib:$o/a.lib "/out:$2" $o/a.obj $o/shv.lib $o/k32.lib $o/u32.lib
