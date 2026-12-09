#!/usr/bin/env bash
# Download the g-xTB build of xtb. It is not on conda-forge (conda-forge xtb
# has no --gxtb), so neither pixi nor conda can install it as a package.
#   pixi run install-gxtb          -> .pixi/gxtb, which pyproject.toml puts on PATH
#   bash scripts/install-gxtb.sh   -> .gxtb, for the conda setup; add .gxtb/bin to PATH
# Set GXTB_DIR to install somewhere else. Peregrine skips any xtb whose path
# contains "conda" or "miniforge", so do not put it inside a conda folder.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

release=v2.0.1
build=xtb-6.7.1-gxtb-140526

# Checksums are pinned here instead of downloading the release's .sha256 files,
# so a changed upstream asset is rejected rather than trusted.
case "$(uname -s)-$(uname -m)" in
    Linux-x86_64)
        asset=$build-linux-x86_64.tar.xz
        sha=cdfb81164f8d3300fc451dbbf2414528b533e71f7a30ec824b564cd30d6d9e5c ;;
    Darwin-arm64)
        asset=$build-macos-arm64.tar.gz
        sha=035a37f241a24067eb854177ea0dd3e1d1b48aca2155cf934aae315351e098af ;;
    Darwin-x86_64)
        asset=$build-macos-x86_64.tar.gz
        sha=3f5f7ee80a66bce911cd51dcca894fa087e7039b51e8c2e036ba74208a8e3b62 ;;
    *)
        echo "No g-xTB $release build for $(uname -s)-$(uname -m)" >&2
        exit 1 ;;
esac

if [ -n "${GXTB_DIR:-}" ]; then
    dest="$GXTB_DIR"
elif [ -n "${PIXI_PROJECT_ROOT:-}" ]; then
    dest="$PIXI_PROJECT_ROOT/.pixi/gxtb"
else
    dest="$repo_root/.gxtb"
fi
# `pixi run test` calls this every time, so do nothing once this release is
# in place. (pixi's own task caching cannot see files under .pixi.)
if [ -x "$dest/bin/xtb" ] && [ "$(cat "$dest/RELEASE" 2>/dev/null)" = "$release" ]; then
    exit 0
fi

echo "Downloading g-xTB $release ($asset)"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

curl -fsSL --retry 3 -o "$tmp/$asset" \
    "https://github.com/grimme-lab/g-xtb/releases/download/$release/$asset"
# shasum ships with macOS, sha256sum with Linux; both read "<hash>  <file>".
if command -v sha256sum >/dev/null; then
    (cd "$tmp" && echo "$sha  $asset" | sha256sum -c -)
else
    (cd "$tmp" && echo "$sha  $asset" | shasum -a 256 -c -)
fi

# Replace any earlier install so files from an older release do not linger.
# The archive has a single top-level xtb-6.7.1/ folder, stripped so the
# path in pyproject.toml does not depend on the version.
rm -rf "$dest"
mkdir -p "$dest"
tar -xf "$tmp/$asset" -C "$dest" --strip-components=1

# Fails here, not mid-test, if the binary cannot run on this machine.
# grep without -q reads all the output, so xtb is not killed by SIGPIPE,
# which pipefail would report as a failure.
"$dest/bin/xtb" --help 2>&1 | grep -- --gxtb >/dev/null
echo "$release" > "$dest/RELEASE"
echo "g-xTB $release installed in $dest"
