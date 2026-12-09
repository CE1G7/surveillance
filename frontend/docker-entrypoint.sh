#!/bin/sh
# Writes the runtime config the app reads in the browser, then starts Caddy.
#   API_URL  e.g. https://api.example.com  (empty: same origin, i.e. behind the proxy)
set -eu

# JSON-encode a value so quotes or backslashes can't break out of the string.
json() { printf '"%s"' "$(printf '%s' "$1" | tr -d '\r\n' | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g')"; }

printf 'window.__CONFIG__ = { apiUrl: %s };\n' "$(json "${API_URL:-}")" > /srv/config.js

exec caddy file-server --root /srv --listen :80
