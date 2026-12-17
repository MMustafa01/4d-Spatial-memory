#!/bin/bash
# Prints one section of container/daaam.def, so the Docker image runs the same %post,
# %environment and %test as the Apptainer image (the def stays the single source of truth).
#   def_section.sh <post|environment|test> [def file]
# {{ NAME }} build arguments are replaced by the value of the environment variable NAME
# (REPO_COMMIT, DAAAM_COMMIT); an unset one is an error. The section ends at the next
# line starting with %. The %post header's "-c /bin/bash" is dropped (the caller runs bash).
set -euo pipefail
SECTION=${1:?usage: def_section.sh <post|environment|test> [def file]}
DEF=${2:-$(dirname "$0")/../daaam.def}

BODY=$(awk -v s="%$SECTION" '
    $1 == s { on = 1; next }
    /^%/    { on = 0 }
    on      { print }' "$DEF")
[ -n "$(echo "$BODY" | tr -d '[:space:]')" ] || { echo "def_section.sh: no %$SECTION section in $DEF" >&2; exit 1; }

# Substitute {{ NAME }} with $NAME.
while [[ $BODY =~ \{\{\ *([A-Z_]+)\ *\}\} ]]; do
    NAME=${BASH_REMATCH[1]}
    [ -n "${!NAME+x}" ] || { echo "def_section.sh: build argument $NAME not set" >&2; exit 1; }
    BODY=${BODY//"${BASH_REMATCH[0]}"/${!NAME}}
done
printf '%s\n' "$BODY"
