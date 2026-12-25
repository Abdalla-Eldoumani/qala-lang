#!/usr/bin/env bash
# builds every program in tests/programs for AArch64, runs it under QEMU, and
# holds it to the same files as the VM. a program that uses something the ARM64
# backend can't do yet is skipped, and counted.
#
#   sudo apt-get install gcc-aarch64-linux-gnu qemu-user
#   bash crates/qala-compiler/tests/arm64-roundtrip/verify.sh
#
# an argument is the path of a qala binary to use. without one it builds its own.

set -u
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
programs=$root/tests/programs

for tool in aarch64-linux-gnu-gcc qemu-aarch64; do
    if ! command -v $tool > /dev/null; then
        echo "$tool is missing"
        exit 2
    fi
done

qala=${1:-}
if [ -z "$qala" ]; then
    (cd "$root" && cargo build --quiet --package qala-cli) || exit 2
    qala=$root/target/debug/qala
fi

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
same=0 skipped=0 different=0

for program in "$programs"/*.qala; do
    name=$(basename "$program" .qala)
    # the VM allows 1024 calls inside each other. here the limit is the size of
    # the machine's stack, and running into it is a crash.
    if [ "$name" = stops_when_calls_go_too_deep ]; then
        continue
    fi
    if ! "$qala" build --target arm64 "$program" -o "$work/$name.s" > /dev/null 2> "$work/build"; then
        if grep -q "^error: the arm64 backend doesn't support" "$work/build"; then
            skipped=$((skipped + 1))
        fi
        continue
    fi
    if ! aarch64-linux-gnu-gcc -static "$work/$name.s" -o "$work/$name"; then
        echo "$name doesn't assemble"
        different=$((different + 1))
        continue
    fi
    qemu-aarch64 "$work/$name" > "$work/out" 2> "$work/err"
    code=$?

    touch "$work/wanted_out" "$work/wanted_err"
    cp "$programs/$name.out" "$work/wanted_out" 2> /dev/null || : > "$work/wanted_out"
    # there is no source to point at any more, so only the message counts.
    grep "^error:" "$programs/$name.err" > "$work/wanted_err" 2> /dev/null
    wanted_code=0
    if [ -s "$work/wanted_err" ]; then
        wanted_code=1
    fi
    if cmp -s "$work/out" "$work/wanted_out" && cmp -s "$work/err" "$work/wanted_err" \
        && [ $code = $wanted_code ]; then
        same=$((same + 1))
    else
        echo "$name is different: exit code $code, and"
        diff "$work/wanted_out" "$work/out"
        diff "$work/wanted_err" "$work/err"
        different=$((different + 1))
    fi
done

echo "$same programs do the same on AArch64, $different don't, $skipped need something it can't do yet"
[ $different = 0 ] && [ $same -gt 0 ]
