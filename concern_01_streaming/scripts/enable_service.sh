#!/bin/bash
sudo cp configs/mediamtx.yml /opt/mediamtx/mediamtx.yml
sudo cp configs/mediamtx.service /etc/systemd/system/mediamtx.service
sudo systemctl daemon-reload
sudo systemctl enable mediamtx
sudo systemctl start mediamtx
sudo systemctl status mediamtx
