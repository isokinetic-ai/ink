#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
out=.build/head-probe
mkdir -p "$out"
clang -O2 -fPIC -I Sources/Ink/include -c Sources/Ink/gguf.c -o "$out/gguf.o"
clang -O2 -fPIC -I Sources/Ink/include -c Sources/Ink/tokenizer.c -o "$out/tokenizer.o"
clang++ -dynamiclib -std=c++17 -O2 -fobjc-arc -DINK_HEAD_PROBE -I Sources/Ink/include \
    Sources/Ink/ink_engine.mm Sources/Ink/ink_suffix.cpp "$out/tokenizer.o" "$out/gguf.o" \
    -framework Metal -framework Foundation -framework IOSurface -o "$out/libprobe.dylib"
