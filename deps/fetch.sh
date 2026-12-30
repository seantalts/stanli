#!/usr/bin/env bash
# Fetch pinned dependencies into deps/. Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")"

source ./pins.env

fetch() { # name url sha sparse-paths...
  local name=$1 url=$2 sha=$3
  shift 3
  if [ ! -d "$name/.git" ]; then
    ../tools/with_retry.sh git clone --filter=blob:none --no-checkout "$url" "$name"
    git -C "$name" sparse-checkout init --cone
  fi
  git -C "$name" sparse-checkout set "$@"
  ../tools/with_retry.sh git -C "$name" fetch -q origin "$sha"
  git -C "$name" checkout -q -f "$sha"
}

fetch math https://github.com/stan-dev/math.git "$MATH_SHA" stan lib
fetch stan https://github.com/stan-dev/stan.git "$STAN_SHA" src/stan lib/rapidjson_1.1.0
fetch fmt https://github.com/fmtlib/fmt.git "$FMT_SHA" include

# grad() reloads the thread-local stack pointer after every virtual chain()
# call. In a Linux shared library each reload is a TLS lookup. Load it once.
git -C math apply <<'EOF'
--- a/stan/math/rev/core/grad.hpp
+++ b/stan/math/rev/core/grad.hpp
@@ -26,8 +26,9 @@ namespace math {
 static inline void grad() {
   size_t end = ChainableStack::instance_->var_stack_.size();
   size_t beginning = empty_nested() ? 0 : end - nested_size();
+  auto* const stack = ChainableStack::instance_;
   for (size_t i = end; i-- > beginning;) {
-    ChainableStack::instance_->var_stack_[i]->chain();
+    stack->var_stack_[i]->chain();
   }
 }

EOF

# Do not fetch stanc3's moving `nightly` release here. It is replaced in
# place, so its URL cannot identify the compiler bytes a release used.
# tools/dev_setup.sh builds the native compiler from STANC3_SRC_SHA when a
# requested mode needs it; the wheel workflow does the corresponding source
# build for Windows.
if [ -e stanc3/stanc ] &&
   { [ ! -x stanc3/stanc ] ||
     [ "$(cat stanc3/stanc.src 2>/dev/null || true)" != "$STANC3_SRC_SHA" ];
   }; then
  echo "discarding stanc without $STANC3_SRC_SHA provenance"
  rm -f stanc3/stanc stanc3/stanc.src
fi

echo "deps ready: math@$MATH_SHA stan@$STAN_SHA fmt@$FMT_SHA"
