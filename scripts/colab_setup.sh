#!/usr/bin/env bash
set -euo pipefail

SESSION_NAME="${1:-vtts-t4}"

echo "[1/3] Creating Colab T4 session: ${SESSION_NAME}"
colab new --gpu T4 -s "${SESSION_NAME}"

echo "[2/3] Mounting Google Drive at /content/drive"
colab drivemount -s "${SESSION_NAME}" /content/drive

echo "[3/3] Uploading configs and python scripts"
colab upload -s "${SESSION_NAME}" /root/viet-tts-c99/configs /content/viet-tts-c99/configs
colab upload -s "${SESSION_NAME}" /root/viet-tts-c99/python /content/viet-tts-c99/python

echo "Ready. Checkpoints will auto-save to /content/drive/MyDrive/viet-tts-c99/checkpoints"
