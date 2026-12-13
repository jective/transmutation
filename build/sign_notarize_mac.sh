#!/bin/bash
# Sign, package and notarise dist/Transmutation.app. Usage: build/sign_notarize_mac.sh <identity> <notary-profile>
set -euo pipefail
ID="$1"; PROFILE="$2"
cd "$(dirname "$0")/.."
APP="dist/Transmutation.app"; ENTS="build/entitlements.mac.plist"
VER="$(venv/bin/python -c 'import engine.config as c; print(c.APP_VERSION)' 2>/dev/null || echo 0.95-beta)"
DMG="dist/transmutation-v${VER}-mac.dmg"
xattr -cr "$APP"
n=0
while IFS= read -r -d '' f; do
  if file -b "$f" | grep -q 'Mach-O'; then
    codesign --force --options runtime --timestamp -s "$ID" "$f" >/dev/null 2>&1 || { echo "sign failed: $f"; exit 1; }
    n=$((n+1))
  fi
done < <(find "$APP" -type f -print0)
echo "signed $n binaries"
codesign --force --deep --options runtime --timestamp --entitlements "$ENTS" -s "$ID" "$APP"
codesign --verify --deep --strict "$APP" && echo "app verifies"
STAGE="$(mktemp -d)"; trap 'rm -rf "$STAGE"' EXIT
ditto "$APP" "$STAGE/Transmutation.app"; ln -s /Applications "$STAGE/Applications"
rm -f "$DMG"
hdiutil create -volname "Transmutation" -srcfolder "$STAGE" -ov -format UDZO "$DMG" >/dev/null
codesign --force --timestamp -s "$ID" "$DMG"
xcrun notarytool submit "$DMG" --keychain-profile "$PROFILE" --wait 2>&1 | tail -8
xcrun stapler staple "$DMG"
spctl -a -t open --context context:primary-signature -vv "$DMG" 2>&1 | head -3
ls -l "$DMG" | awk '{print $5}'; shasum -a 256 "$DMG"
echo SIGN-NOTARIZE-DONE
