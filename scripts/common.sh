# scripts/common.sh: shared helpers for setup-mac.sh (sourced, not run).
# Tools this repo needs and the Mac may lack (cmake) go into .tools/ inside the repo:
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

# cmake: the system's if there is one, else a private copy from pip in .tools/
need_cmake() {
    if ! command -v cmake >/dev/null 2>&1; then
        info "cmake is not installed; putting a private copy in .tools/ (no admin rights needed)…"
        python3 -m venv "$TOOLS" >/dev/null && "$TOOLS/bin/pip" install -q --disable-pip-version-check cmake || die "Could not install cmake."
    fi
    ok "$(cmake --version | head -1)"
}
