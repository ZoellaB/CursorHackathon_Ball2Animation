#!/bin/bash
# Optional: SSH loop to set up all 4 Pis
# Run from project root. Requires ssh key auth to each Pi.

PI_IPS=("192.168.1.11" "192.168.1.12" "192.168.1.13" "192.168.1.14")
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONCERN_DIR="$(dirname "$SCRIPT_DIR")"

for i in "${!PI_IPS[@]}"; do
    IP="${PI_IPS[$i]}"
    N=$((i + 1))
    echo "=== Deploying to Pi $N at $IP ==="

    # Copy configs and scripts to Pi
    scp -r "$CONCERN_DIR/configs" "pi@${IP}:/tmp/concern01_configs"
    scp "$CONCERN_DIR/scripts/setup_pi_base.sh" "$CONCERN_DIR/scripts/install_mediamtx.sh" "$CONCERN_DIR/scripts/enable_service.sh" "pi@${IP}:/tmp/"

    # Run setup (assumes default user 'pi', adjust if needed)
    ssh "pi@${IP}" "PI_NUMBER=$N /tmp/setup_pi_base.sh"
    ssh "pi@${IP}" "/tmp/install_mediamtx.sh"
    ssh "pi@${IP}" "cd /tmp && mkdir -p configs && cp -r concern01_configs/* configs/ && /tmp/enable_service.sh"

    echo "  Done Pi $N"
done

echo "Deploy complete. Run verify_streams.sh from central server to test."
