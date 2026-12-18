#!/bin/zsh
# build-app.sh: builds "Flash Engine.app" (menu bar app running DeepSeek-V4.1 in-process) and installs it
# in /Applications.
#
#   metal/mac/build-app.sh            # build + install (quits a running copy first)
#   NO_INSTALL=1 metal/mac/build-app.sh   # build only: build_app/Flash Engine.app
#   MODEL=/path/to/first-split.gguf metal/mac/build-app.sh   # default model (else models/dsv41/UD-IQ1_S/... in this repo)
#
# 1. libflashengine.dylib: the vendored llama.cpp server + metal/mac/FlashEngine/Engine/flash_engine.cpp, static
#    llama/ggml inside, Metal shaders embedded, the llama.cpp web chat UI embedded (build b12431 = our
#    llama.cpp commit a946eb5; downloaded once from llama.cpp's public Hugging Face bucket).
# 2. the Swift app (metal/mac/FlashEngine/App), 3. the icon (drawn by the app: --make-icon), 4. bundle + ad-hoc sign.
set -e
R=${0:A:h:h:h}   # the repository root
B=$R/build_app
APP="$B/Flash Engine.app"

HF_UI_VERSION=b12431 cmake -S $R -B $B -DCMAKE_BUILD_TYPE=Release -DBIGLLM_LLAMACPP=ON -DBIGLLM_APP=ON \
    -DBUILD_SHARED_LIBS=OFF -DGGML_METAL_EMBED_LIBRARY=ON -DLLAMA_OPENSSL=OFF > $B.configure.log 2>&1 \
    || { cat $B.configure.log; exit 1; }
mv $B.configure.log $B/configure.log
cmake --build $B -j 8 --target flashengine > $B/build.log 2>&1 || { tail -40 $B/build.log; exit 1; }

S=$R/metal/mac/FlashEngine
mkdir -p $B/swift
swiftc -O -target arm64-apple-macos14.0 \
    -import-objc-header $S/Engine/flash_engine.h \
    $S/App/*.swift \
    -L $B -lflashengine -Xlinker -rpath -Xlinker @executable_path/../Frameworks \
    -module-cache-path $B/swift/cache \
    -o $B/swift/FlashEngine

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Frameworks" "$APP/Contents/Resources"
cp $B/swift/FlashEngine "$APP/Contents/MacOS/FlashEngine"
cp $B/libflashengine.dylib "$APP/Contents/Frameworks/"
cp $S/Info.plist "$APP/Contents/Info.plist"
# the model the app loads until you pick another (right-click → Choose Model File…)
/usr/libexec/PlistBuddy -c "Add :FlashEngineDefaultModel string ${MODEL:-$R/models/dsv41/UD-IQ1_S/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00001-of-00005.gguf}" "$APP/Contents/Info.plist"

# icon: the app draws it
rm -rf $B/AppIcon.iconset
DYLD_LIBRARY_PATH=$B $B/swift/FlashEngine --make-icon $B/AppIcon.iconset
iconutil -c icns $B/AppIcon.iconset -o "$APP/Contents/Resources/AppIcon.icns"

codesign --force --sign - "$APP/Contents/Frameworks/libflashengine.dylib"
codesign --force --sign - --identifier local.bigllm.flashengine "$APP"
echo "built: $APP"

if [ -z "$NO_INSTALL" ]; then
    osascript -e 'quit app "Flash Engine"' 2>/dev/null || true
    for i in {1..50}; do pgrep -xq FlashEngine || break; sleep 0.2; done
    rm -rf "/Applications/Flash Engine.app"
    cp -R "$APP" /Applications/
    echo "installed: /Applications/Flash Engine.app"
fi
