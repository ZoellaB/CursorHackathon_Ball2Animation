#!/bin/bash
# Verify all 4 RTSP streams are accessible

PI_IPS=("192.168.1.11" "192.168.1.12" "192.168.1.13" "192.168.1.14")

for i in "${!PI_IPS[@]}"; do
    IP="${PI_IPS[$i]}"
    STREAM="rtsp://${IP}:8554/cam"
    echo "Testing Pi $((i+1)) at ${STREAM}..."

    # Use ffprobe to check stream health
    timeout 10 ffprobe -v quiet -show_streams -i "$STREAM" 2>/dev/null
    if [ $? -eq 0 ]; then
        echo "  ✓ Pi $((i+1)) OK"
    else
        echo "  ✗ Pi $((i+1)) FAILED"
    fi
done
