#!/bin/sh
# Builds rw2gta_dev.asi on Linux with clang and lld only; import libraries come from the .def files.
set -e
cd "$(dirname "$0")"
mkdir -p ../../out/console && o=../../out/console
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
printf 'LIBRARY KERNEL32.dll\nEXPORTS\nCreateFileA\nReadFile\nWriteFile\nCloseHandle\nGetCurrentProcess\nTerminateProcess\nGetModuleFileNameA\n' > $o/k32.def
"$BIN/llvm-dlltool" -m i386:x86-64 -d $o/shv.def -l $o/shv.lib
"$BIN/llvm-dlltool" -m i386:x86-64 -d $o/k32.def -l $o/k32.lib
clang++ --target=x86_64-pc-windows-msvc -O1 -ffreestanding -fno-exceptions -fno-rtti -fno-threadsafe-statics \
  -mno-stack-arg-probe -fno-stack-protector -c console.cpp -o $o/console.obj
lld-link /dll /nodefaultlib /entry:DllMain /out:$o/rw2gta_dev.asi $o/console.obj $o/shv.lib $o/k32.lib
