#!/bin/bash
# License: GPLv3 (metal/iphone/ios/Linux/COPYING), like the ios-linuxkit it builds.
# Builds the Linux sandbox for the app (run from Xcode as a pre-build step; a no-op
# once everything exists):
#   lib/iphoneos/libLinuxKit.a, lib/iphonesimulator/libLinuxKit.a
#       ios-linuxkit's userspace kernel + ARM64 interpreter + fakefs, plus sandbox.c
#   rootfs/  Alpine Linux (aarch64) as a fakefs (data/ + meta.db), bundled in the app
#
# Sources: ios-linuxkit at a pinned commit (GPLv3 + LICENSE.IOS; derived from iSH)
# and Alpine's minirootfs, checked against a pinned SHA-256.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REV=d23ae89c0c3302e175879d20bbcc4136ff16021d
ALPINE_URL=https://dl-cdn.alpinelinux.org/alpine/v3.24/releases/aarch64/alpine-minirootfs-3.24.2-aarch64.tar.gz
ALPINE_SHA=9bf70a7f18ea44094cbb5f70c58f9af129c8214745743db0e68e5502cc2ce773
MIN_IOS=17.0

WORK=$HERE/.build
SRC=$WORK/ios-linuxkit
mkdir -p "$WORK"

need_lib() { [[ ! -f $HERE/lib/$1/libLinuxKit.a || $HERE/sandbox.c -nt $HERE/lib/$1/libLinuxKit.a ]]; }
if ! need_lib iphoneos && ! need_lib iphonesimulator && [[ -f $HERE/rootfs/meta.db ]]; then
    exit 0
fi

# Xcode runs scripts with a minimal environment.
export PATH="$WORK/tools/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
unset SDKROOT IPHONEOS_DEPLOYMENT_TARGET LLVM_TARGET_TRIPLE_SUFFIX 2>/dev/null || true

if [[ ! -d $SRC/.git ]]; then
    rm -rf "$SRC"
    git init -q "$SRC"
    git -C "$SRC" remote add origin https://github.com/rcarmo/ios-linuxkit
fi
if [[ $(git -C "$SRC" rev-parse HEAD 2>/dev/null) != "$REV" ]]; then
    git -C "$SRC" fetch -q --depth 1 origin "$REV"
    git -C "$SRC" checkout -q FETCH_HEAD
fi

if [[ ! -x $WORK/tools/bin/meson ]]; then
    python3 -m venv "$WORK/tools"
    "$WORK/tools/bin/pip" install -q "meson==1.12.1" ninja
fi

flags() {  # the defines libish is built with (see its meson.build)
    echo -std=gnu11 -O2 -D_XOPEN_SOURCE=700 -D_DARWIN_C_SOURCE -DLOG_HANDLER_DPRINTF=1 \
         -DENGINE_ASBESTOS=1 -DGUEST_ARM64=1 -Wno-switch
}

build_sdk() {
    local sdk=$1 min
    [[ $sdk == iphoneos ]] && min=-mios-version-min=$MIN_IOS || min=-mios-simulator-version-min=$MIN_IOS
    local sysroot dir=$WORK/$sdk
    sysroot=$(xcrun --sdk "$sdk" --show-sdk-path)
    if [[ ! -f $dir/build.ninja ]]; then
        mkdir -p "$dir"
        cat > "$WORK/cross-$sdk.txt" <<EOF
[binaries]
c = ['xcrun', '--sdk', '$sdk', 'clang']
ar = ['xcrun', '--sdk', '$sdk', 'ar']
strip = ['xcrun', '--sdk', '$sdk', 'strip']

[host_machine]
system = 'darwin'
cpu_family = 'aarch64'
cpu = 'aarch64'
endian = 'little'

[built-in options]
c_args = ['-arch', 'arm64', '-isysroot', '$sysroot', '$min']
c_link_args = ['-arch', 'arm64', '-isysroot', '$sysroot', '$min']

[properties]
needs_exe_wrapper = true
EOF
        meson setup "$dir" "$SRC" --cross-file "$WORK/cross-$sdk.txt" -Dbuildtype=release \
            -Djit=false -Djit_emit=false -Dcli_aot= >/dev/null
    fi
    ninja -C "$dir" libish.a libish_emu.a libfakefs.a >/dev/null
    xcrun --sdk "$sdk" clang -arch arm64 -isysroot "$sysroot" $min $(flags) \
        -I"$dir" -I"$SRC" -I"$SRC/vdso/arm64" -I"$dir/vdso/arm64" \
        -c "$HERE/sandbox.c" -o "$dir/sandbox.o"
    mkdir -p "$HERE/lib/$sdk"
    xcrun libtool -static -no_warning_for_no_symbols -o "$HERE/lib/$sdk/libLinuxKit.a" \
        "$dir/libish.a" "$dir/libish_emu.a" "$dir/libfakefs.a" "$dir/sandbox.o"
    echo "built lib/$sdk/libLinuxKit.a"
}

need_lib iphoneos && build_sdk iphoneos
need_lib iphonesimulator && build_sdk iphonesimulator

if [[ ! -f $HERE/rootfs/meta.db ]]; then
    # fakefsify runs on the Mac (it needs libarchive, which iOS does not expose).
    if [[ ! -x $WORK/host/tools/fakefsify ]]; then
        meson setup "$WORK/host" "$SRC" -Dbuildtype=release -Djit=false -Djit_emit=false -Dcli_aot= >/dev/null
        ninja -C "$WORK/host" tools/fakefsify >/dev/null
    fi
    tarball=$WORK/$(basename "$ALPINE_URL")
    [[ -f $tarball ]] || curl -fsSL -o "$tarball" "$ALPINE_URL"
    echo "$ALPINE_SHA  $tarball" | shasum -a 256 -c - >/dev/null
    # The Mac's filesystem ignores case; the tarball must not rely on it.
    dups=$(tar -tzf "$tarball" | tr 'A-Z' 'a-z' | sort | uniq -d)
    [[ -z $dups ]] || { echo "case-colliding paths in rootfs: $dups" >&2; exit 1; }
    rm -rf "$WORK/rootfs"
    "$WORK/host/tools/fakefsify" "$tarball" "$WORK/rootfs"
    sqlite3 "$WORK/rootfs/meta.db" "PRAGMA journal_mode=DELETE;" >/dev/null
    rm -f "$WORK/rootfs/meta.db-shm" "$WORK/rootfs/meta.db-wal"
    rm -rf "$HERE/rootfs"
    mv "$WORK/rootfs" "$HERE/rootfs"
    echo "built rootfs ($(du -sh "$HERE/rootfs" | cut -f1))"
fi
