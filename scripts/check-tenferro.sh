#!/usr/bin/env bash
set -Eeuo pipefail

root_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root_dir"
export BINDGEN_EXTRA_CLANG_ARGS=${BINDGEN_EXTRA_CLANG_ARGS:-"-I$(gcc -print-file-name=include)"}

# Every stage runs in its own process group under a short watchdog. A cold
# tenferro dependency build does not fit one window, so `bounded` re-runs the
# same command: cargo resumes from its own cache, each attempt is independently
# bounded, and the number of attempts is fixed. A genuine failure therefore
# costs at most these bounded attempts and still fails the gate.
run() { local seconds=$1; shift; setsid timeout --signal=TERM --kill-after=2s "$seconds" "$@"; }

bounded() {
    local seconds=$1
    shift
    local attempts=${HATAORI_TENFERRO_BUILD_ATTEMPTS:-12}
    local attempt=1
    while true; do
        if run "$seconds" "$@"; then
            return 0
        fi
        if ((attempt >= attempts)); then
            echo "check-tenferro: $* did not finish within $attempts bounded attempts" >&2
            return 1
        fi
        attempt=$((attempt + 1))
    done
}

bounded 30 cargo fmt --all -- --check

bounded 30 cargo test --profile ci -p hataori-tenferro --all-targets --no-run
run 30 cargo test --profile ci -p hataori-tenferro --all-targets
bounded 30 cargo test --profile ci -p hataori-tenferro --doc
bounded 30 cargo test --profile ci -p hataori --no-default-features --features rayon --doc
bounded 30 cargo clippy -p hataori-tenferro --all-targets -- -D warnings
bounded 30 env RUSTDOCFLAGS="-D warnings" cargo doc -p hataori-tenferro --no-deps

bounded 30 cargo +1.85.0 check -p hataori --no-default-features
bounded 30 cargo +1.85.0 check -p hataori --no-default-features --features rayon

for features in "" rayon; do
    bounded 30 cargo tree -p hataori --no-default-features ${features:+--features "$features"} >/dev/null
    tree=$(bounded 30 cargo tree -p hataori --no-default-features ${features:+--features "$features"})
    if grep -Eq '(^|[[:space:]])(hataori-tenferro|tenferro-(cpu|tensor)|tensor4all)([[:space:]]|$)' <<<"$tree"; then
        echo "check-tenferro: core tree unexpectedly contains adapter/tensor dependencies" >&2
        exit 1
    fi
done

# Check the release and source for the entire resolved tenferro family.
metadata=$(mktemp)
trap 'rm -f "$metadata"' EXIT
bounded 30 cargo metadata --format-version 1 >"$metadata"
python3 - "$metadata" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    packages = json.load(stream)["packages"]

required = {"hataori-tenferro", "tenferro-cpu", "tenferro-tensor"}
missing = required - {package["name"] for package in packages}
if missing:
    raise SystemExit(f"check-tenferro: missing packages: {', '.join(sorted(missing))}")

seen = set()
for package in packages:
    name = package["name"]
    if name != "tenferro" and not name.startswith("tenferro-"):
        continue
    if name in seen:
        raise SystemExit(f"check-tenferro: multiple resolutions of {name}")
    seen.add(name)
    version = tuple(int(part) for part in package["version"].split("."))
    if package["source"] != "registry+https://github.com/rust-lang/crates.io-index" or not (
        version[0] == 0 and version[1] == 19 and version[2] >= 1
    ):
        raise SystemExit(
            f"check-tenferro: expected {name} 0.19.x (>= 0.19.1) from crates.io: {package['id']}"
        )

for package in packages:
    if package["name"] == "tensor4all" or package["name"].startswith("tensor4all-"):
        raise SystemExit(
            f"check-tenferro: adapter unexpectedly includes {package['name']}"
        )
PY

# `pmap_lanes` over caller-held tenferro engines at world size one. The lane
# count is explicit, not inferred from the launcher's core binding: one lane
# exercises the coordinator against a single lane, and two lanes exercise it
# against a pair.
launcher=${MPIEXEC:-mpiexec}
if command -v "$launcher" >/dev/null 2>&1 && command -v mpicc >/dev/null 2>&1; then
    bounded 30 cargo build --profile ci -p hataori-tenferro --features mpi --example pmap_lanes_smoke
    bounded 30 cargo clippy -p hataori-tenferro --features mpi --all-targets -- -D warnings
    mpi_flags=(--oversubscribe)
    if ((EUID == 0)); then
        mpi_flags+=(--allow-run-as-root)
    fi
    # Bounded, like every other query in this file: a site wrapper whose
    # `--version` hangs must not sit outside a deadline (`run` is this script's
    # own `setsid timeout`; the shared helper's `bounded` is replaced by the
    # retrying build wrapper below it, so it cannot be imported here). The family
    # match also covers the PRRTE runtime Open MPI 5 reports.
    if run 10 "$launcher" --version 2>&1 | grep -Eqi 'open[ -]?mpi|openrte|prrte|prte'; then
        # Let the rank see every online CPU; the lanes are the rank's own
        # threads.
        mpi_flags+=(--bind-to none)
    fi
    run 60 env -u DISPLAY "$launcher" "${mpi_flags[@]}" -n 1 \
        target/ci/examples/pmap_lanes_smoke --lanes 1
    # A lane is a thread the adapter starts, not a pool worker the launcher
    # pins, so two lanes need no second CPU and no unbinding launcher.
    run 60 env -u DISPLAY "$launcher" "${mpi_flags[@]}" -n 1 \
        target/ci/examples/pmap_lanes_smoke --lanes 2
else
    echo "check-tenferro: MPI toolchain unavailable; skipped the pmap_lanes world-size-1 smoke" >&2
fi

bounded 30 git diff --check
echo "Hataori tenferro engine lane adapter checks passed"
