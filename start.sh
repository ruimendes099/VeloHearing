#!/usr/bin/env bash
# Start the test web app in a GitHub Codespace, make port 8000 public, print URL and password.
cd "$(dirname "$0")"
pkill -f "velohearing\.webapp" && sleep 2
export VH_PASSWORD="${VH_PASSWORD:-$(openssl rand -hex 8)}"
nohup python -m velohearing.webapp >/tmp/vh.log 2>&1 &
pid=$!
sleep 8
if ! kill -0 "$pid" 2>/dev/null; then
    echo "A app não arrancou:"
    cat /tmp/vh.log
    exit 1
fi
if [[ -n "${CODESPACE_NAME:-}" ]]; then
    gh codespace ports visibility 8000:public -c "$CODESPACE_NAME" ||
        echo "Torna a porta 8000 Public no separador Ports."
    echo "URL: https://$CODESPACE_NAME-8000.$GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN"
else
    echo "URL: http://127.0.0.1:8000"
fi
echo "Password: $VH_PASSWORD"
