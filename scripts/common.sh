# scripts/common.sh: shared helpers for setup-mac.sh and setup-iphone.sh (sourced, not run).
# Tools this repo needs and the Mac may lack (cmake, XcodeGen) go into .tools/ inside the repo:
# nothing is installed system-wide, and deleting .tools/ removes them.

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TOOLS=$ROOT/.tools
export PATH="$TOOLS/bin:$PATH"
YES=${YES:-0}

if [[ -t 1 ]]; then B=$'\e[1m'; G=$'\e[32m'; Y=$'\e[33m'; R=$'\e[31m'; D=$'\e[2m'; N=$'\e[0m'; else B= G= Y= R= D= N=; fi
title() { echo; echo "${B}$*${N}"; echo; }
step()  { echo; echo "${B}==> $*${N}"; }
ok()    { echo "    ${G}✓${N} $*"; }
info()  { echo "    $*"; }
warn()  { echo "    ${Y}!${N} $*"; }
die()   { echo; echo "${R}✗ $*${N}"; echo; exit 1; }

# ask "question" → true for yes. With -y (YES=1) every answer is yes.
ask() {
    [[ $YES == 1 ]] && { echo "    $1 [Y/n] y"; return 0; }
    local a; read -r -p "    $1 [Y/n] " a </dev/tty || true
    [[ -z $a || $a == [yY]* ]]
}

free_gb() { df -k "$1" | awk 'NR==2 {printf "%d", $4/1024/1024}'; }

need_apple_silicon() {
    [[ $(uname -s) == Darwin && $(uname -m) == arm64 ]] || die "This needs a Mac with Apple Silicon (M1 or newer)."
    ok "Apple Silicon Mac ($(sysctl -n machdep.cpu.brand_string), $(( $(sysctl -n hw.memsize) / 1073741824 )) GB RAM)"
}

# Xcode's command line tools: compilers, git, python3, curl
need_clt() {
    if ! xcode-select -p >/dev/null 2>&1 || ! xcrun --find clang >/dev/null 2>&1; then
        warn "Apple's command line tools are missing (compilers, git)."
        xcode-select --install 2>/dev/null || true
        die "A window to install them has opened. When it finishes, run this script again."
    fi
    ok "command line tools ($(xcode-select -p))"
}

# the full Xcode app (needed to build for iPhone), selected, first-launch done, iOS platform present
need_xcode() {
    local dev; dev=$(xcode-select -p 2>/dev/null || true)
    if [[ $dev != *Xcode*.app* ]]; then
        local app; app=$(ls -d /Applications/Xcode*.app 2>/dev/null | head -1 || true)
        [[ -n $app ]] || die "Xcode is not installed. Install it from the App Store (free), open it once, then run this script again."
        warn "Xcode is installed but not selected (the command line tools are)."
        ask "Select $app? (asks for your Mac password)" || die "Run: sudo xcode-select -s $app"
        sudo xcode-select -s "$app/Contents/Developer"
    fi
    if ! xcodebuild -checkFirstLaunchStatus >/dev/null 2>&1; then
        warn "Xcode needs to finish its first-launch setup (license and components)."
        ask "Run it now? (asks for your Mac password)" || die "Open Xcode once, then run this script again."
        sudo xcodebuild -license accept && sudo xcodebuild -runFirstLaunch
    fi
    if ! xcrun --sdk iphoneos --show-sdk-path >/dev/null 2>&1; then
        warn "Xcode's iOS platform is not downloaded yet (several GB)."
        ask "Download it now?" || die "Open Xcode → Settings → Components and get iOS, then run this script again."
        xcodebuild -downloadPlatform iOS
    fi
    ok "$(xcodebuild -version | head -1)"
}

# cmake: the system's if there is one, else a private copy from pip in .tools/
need_cmake() {
    if ! command -v cmake >/dev/null 2>&1; then
        info "cmake is not installed; putting a private copy in .tools/ (no admin rights needed)…"
        python3 -m venv "$TOOLS" >/dev/null && "$TOOLS/bin/pip" install -q --disable-pip-version-check cmake || die "Could not install cmake."
    fi
    ok "$(cmake --version | head -1)"
}

# XcodeGen (makes the Xcode project from metal/iphone/ios/project.yml): a pinned release in .tools/
need_xcodegen() {
    if ! command -v xcodegen >/dev/null 2>&1; then
        info "XcodeGen is not installed; downloading it into .tools/…"
        local tmp; tmp=$(mktemp -d)
        curl -fsSL -o "$tmp/xcodegen.zip" https://github.com/yonaskolb/XcodeGen/releases/download/2.45.4/xcodegen.zip \
            || die "Could not download XcodeGen."
        unzip -q "$tmp/xcodegen.zip" -d "$tmp"
        mkdir -p "$TOOLS/bin" "$TOOLS/share"
        rm -rf "$TOOLS/share/xcodegen"; cp -R "$tmp/xcodegen/share/xcodegen" "$TOOLS/share/"
        cp "$tmp/xcodegen/bin/xcodegen" "$TOOLS/bin/"; rm -rf "$tmp"
    fi
    ok "XcodeGen $(xcodegen --version 2>/dev/null | awk '{print $2}')"
}
