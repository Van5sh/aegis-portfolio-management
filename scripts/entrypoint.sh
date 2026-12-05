#!/bin/sh
set -e
case "$1" in
  dashboard) exec streamlit run src/dashboard/app.py --server.address=0.0.0.0 --server.port=8501 --server.headless=true ;;
  api)       exec uvicorn src.api.main:app --host 0.0.0.0 --port 8000 ;;
  simulate)  shift; exec python -m src.cli simulate "$@" ;;
  test)      exec pytest ;;
  *)         exec "$@" ;;
esac
