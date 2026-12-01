#!/bin/bash
# setup-iphone.sh: Big Model Small Phone, a 35B model on your iPhone, in one command.
#
#   ./setup-iphone.sh                   check the tools, make the model (~20 GB), build the app, install it on
#                                       your connected iPhone and copy the model onto it
#   ./setup-iphone.sh --model FILE      use a .glms model you already have
#   ./setup-iphone.sh --hf ORG/REPO     convert another Hugging Face model (default: Qwen/Qwen3.6-35B-A3B)
#   ./setup-iphone.sh --team ID         your Apple developer team ID (found automatically when possible)
#   ./setup-iphone.sh --simulator       install in an iPhone simulator on this Mac instead (for trying it out)
#   ./setup-iphone.sh -y                answer yes to every question
#
# You need: a Mac with Apple Silicon, Xcode (free, App Store) signed in with your Apple ID
# (Xcode → Settings → Accounts), and an iPhone with 12 GB of RAM (iPhone 17 Pro) and ~25 GB free.
# Safe to run again: finished steps are skipped and the model conversion resumes.
set -euo pipefail
source "$(dirname "$0")/scripts/common.sh"

MODEL="" HFREPO=Qwen/Qwen3.6-35B-A3B TEAM=${TEAM:-} SIM=0
while [[ $# -gt 0 ]]; do
    case $1 in
        --model) MODEL=$2; shift 2 ;;
        --hf) HFREPO=$2; shift 2 ;;
        --team) TEAM=$2; shift 2 ;;
        --simulator) SIM=1; shift ;;
        -y|--yes) YES=1; shift ;;
        -h|--help) sed -n 2,14p "$0"; exit 0 ;;
        *) die "Unknown option: $1 (see ./setup-iphone.sh --help)" ;;
    esac
done

title "Big Model Small Phone: a big language model on your iPhone"

step "1/6  Checking your Mac"
need_apple_silicon
need_clt
need_xcode
need_cmake
need_xcodegen

step "2/6  The model"
if [[ -n $MODEL ]]; then
    [[ -f $MODEL ]] || die "No such file: $MODEL"
    MODEL=$(cd "$(dirname "$MODEL")" && pwd)/$(basename "$MODEL")
    ok "using $MODEL"
else
    MODEL=$ROOT/models/$(basename "$HFREPO")-q4.glms
    # a finished .glms starts with "GLMS"; the converter writes that header last
    if [[ -f $MODEL && "$(head -c 4 "$MODEL" | tr -d '\0')" == GLMS ]]; then
        ok "already converted: $MODEL"
    else
        info "The app reads its own streaming format (.glms). The converter downloads $HFREPO from"
        info "Hugging Face and rewrites it in 4-bit as it goes: for the 35B model ~70 GB through the network,"
        info "~20 GB written here, usually 1-3 hours. You can stop it (Ctrl-C) and rerun; it resumes."
        mkdir -p "$ROOT/models"
        (( $(free_gb "$ROOT/models") >= 25 )) || die "Need about 25 GB free on this disk (have $(free_gb "$ROOT/models") GB)."
        ask "Convert it now?" || die "No model. Rerun later, or pass --model FILE.glms."
        info "building the converter…"
        cmake -S "$ROOT" -B "$ROOT/build" -DCMAKE_BUILD_TYPE=Release >/dev/null \
            && cmake --build "$ROOT/build" -j --target glmconvert >/dev/null || die "Could not build the converter."
        "$ROOT/build/glmconvert" --hf "$HFREPO" --out "$MODEL" || die "Conversion stopped. Run ./setup-iphone.sh again to resume."
        ok "converted: $MODEL ($(( $(stat -f%z "$MODEL") / 1000000000 )) GB)"
    fi
fi

cd "$ROOT/metal/iphone/ios"
xcodegen generate --quiet >/dev/null || die "XcodeGen could not make the Xcode project."
DD=$ROOT/build/ios

if [[ $SIM == 1 ]]; then
    BUNDLE=dev.bigllmsmallphone.app
    step "3/6  Building the app for the simulator (the first build also builds its Linux sandbox: ~10 min)"
    xcodebuild -project BigModelSmallPhone.xcodeproj -scheme BigModelSmallPhone -configuration Release \
        -sdk iphonesimulator -destination 'generic/platform=iOS Simulator' -derivedDataPath "$DD" \
        CODE_SIGNING_ALLOWED=NO build > "$DD.log" 2>&1 || die "The build failed. Details: build/ios.log"
    APP=$DD/Build/Products/Release-iphonesimulator/BigModelSmallPhone.app
    ok "built"

    step "4/6  A simulator"
    SIMID=$(xcrun simctl list devices available | grep "Big Model Small Phone" | grep -oE '[0-9A-F-]{36}' | head -1 || true)
    if [[ -z $SIMID ]]; then
        RT=$(xcrun simctl list runtimes available | grep -oE 'com\.apple\.CoreSimulator\.SimRuntime\.iOS-[0-9-]+' | tail -1)
        [[ -n $RT ]] || die "No iOS simulator runtime. Open Xcode → Settings → Components and get one."
        SIMID=$(xcrun simctl create "Big Model Small Phone" com.apple.CoreSimulator.SimDeviceType.iPhone-17-Pro "$RT")
    fi
    xcrun simctl boot "$SIMID" 2>/dev/null || true
    # the window: Simulator.app (older Xcode) or DeviceHub.app (Xcode 27)
    XDEV=$(xcode-select -p)
    open "$XDEV/Applications/Simulator.app" 2>/dev/null || open "${XDEV%/Developer}/Applications/DeviceHub.app" 2>/dev/null \
        || warn "Could not open the simulator window; open Xcode → Window → Devices and Simulators."
    ok "simulator $SIMID (delete it any time: xcrun simctl delete $SIMID)"

    step "5/6  Installing the app and the model"
    xcrun simctl install "$SIMID" "$APP"
    DOCS=$(xcrun simctl get_app_container "$SIMID" "$BUNDLE" data)/Documents
    mkdir -p "$DOCS"
    # a link, not a copy: the simulator's app reads the file in place
    ln -sf "$MODEL" "$DOCS/$(basename "$MODEL")"
    ok "installed; the model is in the app's files"

    step "6/6  Starting it"
    xcrun simctl launch "$SIMID" "$BUNDLE" >/dev/null
    ok "running in the simulator"
    NEXT="In the app, tap ${B}$(basename "$MODEL" .glms | sed 's/-q4$//')${N} on the start screen to load the model."
else
    step "3/6  Your Apple developer team"
    if [[ -z $TEAM ]]; then
        TEAMS=$(security find-certificate -a -c "Apple Development" -p 2>/dev/null \
            | awk '/BEGIN/{c=""} {c=c $0 "\n"} /END/{print c | "openssl x509 -noout -subject"; close("openssl x509 -noout -subject")}' \
            | grep -oE 'OU=[A-Z0-9]{10}' | cut -d= -f2 | sort -u || true)
        n=$(echo "$TEAMS" | grep -c . || true)
        if (( n == 1 )); then
            TEAM=$TEAMS
        elif (( n > 1 )); then
            info "This Mac has certificates for several teams:"; echo "$TEAMS" | sed 's/^/      /'
            read -r -p "    Which team ID? " TEAM </dev/tty
        else
            warn "No Apple Development certificate on this Mac yet."
            info "Open Xcode → Settings → Accounts, add your Apple ID (a free one works), select the team and"
            info "click Manage Certificates → + → Apple Development. Then run this script again."
            info "(Or pass --team YOURTEAMID; it is on developer.apple.com → Account → Membership.)"
            die "No signing team."
        fi
    fi
    [[ $TEAM =~ ^[A-Z0-9]{10}$ ]] || die "\"$TEAM\" does not look like a team ID (10 letters and digits)."
    # app IDs are unique per Apple account, so each team gets its own
    BUNDLE=${BUNDLE_ID:-dev.bigllmsmallphone.$(echo "$TEAM" | tr 'A-Z' 'a-z')}
    ok "team $TEAM, app ID $BUNDLE"

    step "4/6  Your iPhone"
    JSON=$(mktemp)
    xcrun devicectl list devices --json-output "$JSON" >/dev/null 2>&1 || true
    PICK=$(python3 - "$JSON" <<'EOF'
import json, sys
try: devs = json.load(open(sys.argv[1]))["result"]["devices"]
except Exception: devs = []
phones = [d for d in devs if d["hardwareProperties"].get("platform") == "iOS"
          and d["hardwareProperties"].get("reality") == "physical"]
ready = [d for d in phones if d["connectionProperties"].get("tunnelState") == "connected"] or \
        [d for d in phones if d["connectionProperties"].get("pairingState") == "paired"]
for d in ready[:1]:
    print(d["identifier"], d["deviceProperties"].get("developerModeStatus", "?"), d["deviceProperties"].get("name", "iPhone"), sep="\t")
EOF
)
    rm -f "$JSON"
    if [[ -z $PICK ]]; then
        info "No iPhone found. Connect it with a cable, unlock it and tap ${B}Trust${N} if it asks, then run this again."
        die "No iPhone."
    fi
    DEV=$(cut -f1 <<<"$PICK"); DEVMODE=$(cut -f2 <<<"$PICK"); DEVNAME=$(cut -f3 <<<"$PICK")
    if [[ $DEVMODE != enabled ]]; then
        warn "Developer Mode is off on $DEVNAME. Turn it on: Settings → Privacy & Security → Developer Mode"
        info "(the iPhone restarts). If the switch is not there yet, it appears after this script's first install try."
    fi
    ok "$DEVNAME"

    step "5/6  Building and installing the app (the first build also builds its Linux sandbox: ~10 min)"
    xcodebuild -project BigModelSmallPhone.xcodeproj -scheme BigModelSmallPhone -configuration Release \
        -destination "generic/platform=iOS" -derivedDataPath "$DD" -allowProvisioningUpdates \
        DEVELOPMENT_TEAM="$TEAM" PRODUCT_BUNDLE_IDENTIFIER="$BUNDLE" CODE_SIGN_STYLE=Automatic \
        build > "$DD.log" 2>&1 || { grep -E "error:" "$DD.log" | head -5 | sed 's/^/    /'
        die "The build failed (details: build/ios.log). If it is about signing: open Xcode → Settings → Accounts and sign in."; }
    APP=$DD/Build/Products/Release-iphoneos/BigModelSmallPhone.app
    xcrun devicectl device install app --device "$DEV" "$APP" >/dev/null \
        || die "Installing failed. Unlock the iPhone, check Developer Mode is on, and run this again."
    ok "installed on $DEVNAME"

    step "6/6  Copying the model to the iPhone ($(( $(stat -f%z "$MODEL") / 1000000000 )) GB, a few minutes over USB)"
    xcrun devicectl device copy to --device "$DEV" --domain-type appDataContainer --domain-identifier "$BUNDLE" \
        --source "$MODEL" --destination "Documents/$(basename "$MODEL")" >/dev/null \
        || die "Copying failed (is there ~25 GB free on the iPhone?). Run this again; finished steps are skipped."
    ok "copied"
    xcrun devicectl device process launch --device "$DEV" "$BUNDLE" >/dev/null 2>&1 \
        && ok "started" \
        || warn "Not started: the first time, trust the developer on the iPhone (Settings → General → VPN & Device Management)."
    NEXT="On the iPhone, open ${B}Big Model Small Phone${N} and tap ${B}$(basename "$MODEL" .glms | sed 's/-q4$//')${N} on the start screen."
fi

cat <<EOF

${B}Done.${N} $NEXT
  • Type in ${B}Message${N} to chat. The ring at the top right opens ${B}Info${N}: tools (web search, Linux shell, …),
    speed, heat and energy per token.
  • A free Apple ID signs apps for 7 days; after that, run ./setup-iphone.sh again (the model stays on the phone).

EOF
