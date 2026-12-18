#!/bin/sh
# sh repro/build.sh <fast|slow> <out>: then run `<out> x bench` and read the first line.
cd "$(dirname "$0")/.." && rm -rf node_modules/.cache
T="$PWD/node_modules/three"
RUSTUP_TOOLCHAIN=nightly-2026-11-15 PERRY_ALLOW_PERRY_FEATURES=1 \
  ~/projects/toolchain/perry/target/release/perry compile "repro/$1.ts" -o "$2" --module-alias="three=$T/build/three.module.js"
