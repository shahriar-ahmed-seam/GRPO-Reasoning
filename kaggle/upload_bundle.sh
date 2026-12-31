#!/usr/bin/env bash
set -euo pipefail

# Upload data/bundle as a Kaggle Dataset mounted at /kaggle/input/verisql-sqlite-bundle
BUNDLE_DIR="${1:-data/bundle}"
SLUG="${2:-verisql-sqlite-bundle}"
KAGGLE_USER="${3:-}"
PUBLIC_FLAG="${4:-}"
KAGGLE_JSON="${HOME}/.kaggle/kaggle.json"

if [[ ! -f "${KAGGLE_JSON}" ]]; then
  echo "ERROR: ${KAGGLE_JSON} not found."
  echo "Download your Kaggle API token from https://www.kaggle.com/settings -> API -> Create New Token"
  echo "Then save it to ~/.kaggle/kaggle.json and run: chmod 600 ~/.kaggle/kaggle.json"
  exit 1
fi

if [[ -z "${KAGGLE_USER}" ]]; then
  KAGGLE_USER="$(python3 -c "import json; print(json.load(open('${KAGGLE_JSON}'))['username'])")"
fi
META_FILE="${BUNDLE_DIR}/dataset-metadata.json"

cat > "${META_FILE}" <<EOF
{
  "title": "VeriSQL SQLite Execution Bundle",
  "id": "${KAGGLE_USER}/${SLUG}",
  "licenses": [{"name": "CC-BY-SA-4.0"}]
}
EOF

echo "Uploading ${BUNDLE_DIR} -> https://www.kaggle.com/datasets/${KAGGLE_USER}/${SLUG}"
if kaggle datasets status "${KAGGLE_USER}/${SLUG}" >/dev/null 2>&1; then
  kaggle datasets version -p "${BUNDLE_DIR}" -m "Update VeriSQL SQLite bundle" --dir-mode zip
else
  kaggle datasets create -p "${BUNDLE_DIR}" --dir-mode zip ${PUBLIC_FLAG}
fi
