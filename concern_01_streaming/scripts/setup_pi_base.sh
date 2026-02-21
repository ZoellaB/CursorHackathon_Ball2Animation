#!/bin/bash
# Run on each Pi after fresh OS install

sudo apt update && sudo apt upgrade -y
sudo apt install -y libfreetype6 libcamera0 rpicam-apps ntp

# Verify camera is detected
rpicam-still -n -o /tmp/test.jpg
ls -la /tmp/test.jpg  # Should be non-zero

# Set unique hostname
# Pass PI_NUMBER=1|2|3|4 as env var
sudo hostnamectl set-hostname "pi-cam-${PI_NUMBER}"
