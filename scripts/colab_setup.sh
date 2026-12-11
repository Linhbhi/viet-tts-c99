#!/usr/bin/env bash
set -euo pipefail

SESSION_NAME="${1:-vtts-t4}"

echo "[1/3] Creating Colab T4 session: ${SESSION_NAME}"
colab new --gpu T4 -s "${SESSION_NAME}"

echo "[2/3] Mounting Google Drive at /content/drive"
colab drivemount -s "${SESSION_NAME}" /content/drive

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "[3/3] Uploading python and training modules"
colab upload -s "${SESSION_NAME}" "${REPO_ROOT}/python" /content/viet-tts-c99/python
colab upload -s "${SESSION_NAME}" "${REPO_ROOT}/piper_vits" /content/viet-tts-c99/piper_vits

echo "Ready. Checkpoints will auto-save to /content/drive/MyDrive/viet-tts-c99/checkpoints"
