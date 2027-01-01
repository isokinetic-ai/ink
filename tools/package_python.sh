#!/bin/bash
# Build the optional Apple Silicon runtime next to the Ink executable.
set -euo pipefail
cd "$(dirname "$0")/.."
dest=".build/${1:-release}/InkPython"
cache=.build/python-wasi
mkdir -p "$dest" "$cache"
fetch() {
    local path="$cache/$1"
    if ! test -f "$path"; then
        curl --fail --location --retry 2 "$2" -o "$path.part"
        mv "$path.part" "$path"
    fi
    echo "$3  $path" | shasum -a 256 -c -
}
fetch python.zip https://github.com/brettcannon/cpython-wasi-build/releases/download/v3.12.12/python-3.12.12-wasi_sdk-20.zip e40dac3ae68c988b9dcbf2ff6a1fb1b84435aa05b20defcd155801339f35feb2
fetch runtime.tar.xz https://github.com/bytecodealliance/wasmtime/releases/download/v52.0.1/wasmtime-v52.0.1-aarch64-macos.tar.xz 3b4db97627b6f58737f9fda994a861a49a38044382eaf357625233361fa57ef3
fetch LICENSE.python https://raw.githubusercontent.com/python/cpython/v3.12.12/LICENSE 3b2f81fe21d181c499c59a256c8e1968455d6689d269aa85373bfb6af41da3bf
stage=$(mktemp -d "$PWD/$cache/stage.XXXXXX")
trap 'rm -rf "$stage"' EXIT
unzip -q "$cache/python.zip" -d "$stage"
tar -xf "$cache/runtime.tar.xz" -C "$stage"
(cd "$stage/lib/python3.12" && /usr/bin/zip -0qr "$stage/python312.zip" . -x '*__pycache__*')
cp "$stage/python.wasm" "$stage/python312.zip" "$cache/LICENSE.python" "$dest/"
cp "$stage"/wasmtime-*/LICENSE "$dest/LICENSE.wasmtime"
install -m 755 "$stage"/wasmtime-*/wasmtime "$dest/wasmtime"
# Compile Python once here. Otherwise every session compiles all 28 MB again (over a second on a MacBook Neo).
"$dest/wasmtime" compile "$dest/python.wasm" -o "$dest/python.cwasm.part"
mv "$dest/python.cwasm.part" "$dest/python.cwasm"
