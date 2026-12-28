#!/usr/bin/env bash
set -euo pipefail

# TSPS (solver_server.py) - macOS セットアップスクリプト
# ダブルクリック、またはターミナルから実行できます。
# 配置先: リポジトリ直下 (README.md / ps フォルダと同じ階層) 推奨
#         (ps フォルダ直下に置いた場合も自動認識します)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Apple Silicon / Intel Mac の Homebrew パスを反映
if [ -x /opt/homebrew/bin/brew ]; then
  eval "$(/opt/homebrew/bin/brew shellenv)"
elif [ -x /usr/local/bin/brew ]; then
  eval "$(/usr/local/bin/brew shellenv)"
fi

if [ -f "$SCRIPT_DIR/ps/solver_server.py" ]; then
  APP_DIR="$SCRIPT_DIR/ps"
elif [ -f "$SCRIPT_DIR/solver_server.py" ]; then
  APP_DIR="$SCRIPT_DIR"
else
  echo "[エラー] solver_server.py が見つかりません。"
  echo "このスクリプトは TSPS リポジトリ直下 (ps フォルダと同じ階層)、または ps フォルダ内に置いて実行してください。"
  exit 1
fi

VENV_DIR="$APP_DIR/.venv"
LAUNCHER_PATH="$SCRIPT_DIR/start-tsps.command"

echo "========================================"
echo " TSPS macOS セットアップ"
echo " アプリフォルダ: $APP_DIR"
echo "========================================"

has_python_venv() {
  if ! command -v python3 >/dev/null 2>&1; then
    return 1
  fi
  python3 -c "import venv, ensurepip" >/dev/null 2>&1
}

if has_python_venv; then
  echo "[確認] $(python3 --version) (venv 利用可能) が見つかりました。"
else
  echo "[情報] Python 3 または venv が不足しているため、Homebrew で導入します..."
  if ! command -v brew >/dev/null 2>&1; then
    echo "[情報] Homebrew が見つかりません。公式インストーラを実行します（パスワード入力を求められる場合があります）。"
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
    if [ -x /opt/homebrew/bin/brew ]; then
      eval "$(/opt/homebrew/bin/brew shellenv)"
    elif [ -x /usr/local/bin/brew ]; then
      eval "$(/usr/local/bin/brew shellenv)"
    fi
  fi

  if ! command -v brew >/dev/null 2>&1; then
    echo "[エラー] Homebrew の導入を確認できませんでした。"
    echo "手動で Python 3 をインストールしてから再実行してください。"
    exit 1
  fi

  brew install python || brew upgrade python || true

  if ! has_python_venv; then
    echo "[エラー] Python 3 / venv の導入を確認できませんでした。"
    exit 1
  fi
  echo "[完了] $(python3 --version) を利用できるようになりました。"
fi

echo ""
echo "[1/4] データベースファイル (astro_db.zip) を確認しています..."
if [ -f "$APP_DIR/astro_db.zip" ] && { [ ! -f "$APP_DIR/astro_db.sqlite" ] || [ ! -f "$APP_DIR/astro_db.json" ]; }; then
  echo "[情報] astro_db.zip から不足している astro_db.sqlite / astro_db.json を展開します..."
  python3 - "$APP_DIR" <<'PYEOF'
import os
import sys
import zipfile

app_dir = sys.argv[1]
zip_path = os.path.join(app_dir, "astro_db.zip")
targets = {"astro_db.sqlite", "astro_db.json"}

with zipfile.ZipFile(zip_path, "r") as zf:
    for info in zf.infolist():
        if info.is_dir():
            continue
        base = os.path.basename(info.filename)
        if base in targets:
            dest = os.path.join(app_dir, base)
            if os.path.exists(dest):
                print(f"[スキップ] {base} は既に存在します。")
                continue
            with zf.open(info, "r") as src, open(dest, "wb") as dst:
                while True:
                    chunk = src.read(1024 * 1024)
                    if not chunk:
                        break
                    dst.write(chunk)
            print(f"[展開完了] {base}")
PYEOF
else
  echo "[確認] 追加の展開は不要です。"
fi

echo ""
echo "[2/4] Python 仮想環境 (.venv) を作成しています..."
if [ ! -x "$VENV_DIR/bin/python" ]; then
  python3 -m venv "$VENV_DIR"
else
  echo "[確認] 既存の仮想環境を使用します: $VENV_DIR"
fi

echo ""
echo "[3/4] 必要な Python パッケージをインストールしています..."
"$VENV_DIR/bin/python" -m pip install --upgrade pip
"$VENV_DIR/bin/python" -m pip install \
  fastapi \
  uvicorn \
  python-multipart \
  pillow \
  gdown \
  numpy \
  onnxruntime \
  onnx

echo ""
echo "[4/4] 起動スクリプトを作成しています..."
APP_DIR_REL="${APP_DIR#"$SCRIPT_DIR"}"
if [ -z "$APP_DIR_REL" ]; then
  cat > "$LAUNCHER_PATH" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

if [ -x /opt/homebrew/bin/brew ]; then
  eval "$(/opt/homebrew/bin/brew shellenv)"
elif [ -x /usr/local/bin/brew ]; then
  eval "$(/usr/local/bin/brew shellenv)"
fi

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$APP_DIR"

echo "TSPS (solver_server.py) を起動します..."
echo "接続先URL: http://localhost:6001"
echo "停止する場合は Ctrl+C を押してください。"

(sleep 2 && open "http://localhost:6001" >/dev/null 2>&1 || true) &
exec "$APP_DIR/.venv/bin/python" solver_server.py
EOF
else
  cat > "$LAUNCHER_PATH" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

if [ -x /opt/homebrew/bin/brew ]; then
  eval "$(/opt/homebrew/bin/brew shellenv)"
elif [ -x /usr/local/bin/brew ]; then
  eval "$(/usr/local/bin/brew shellenv)"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$SCRIPT_DIR/ps"
cd "$APP_DIR"

echo "TSPS (solver_server.py) を起動します..."
echo "接続先URL: http://localhost:6001"
echo "停止する場合は Ctrl+C を押してください。"

(sleep 2 && open "http://localhost:6001" >/dev/null 2>&1 || true) &
exec "$APP_DIR/.venv/bin/python" solver_server.py
EOF
fi
chmod +x "$LAUNCHER_PATH"

echo ""
echo "========================================"
echo " TSPS のセットアップが完了しました"
echo " 起動方法: start-tsps.command をダブルクリック"
echo " 接続先URL: http://localhost:6001"
echo " ※ASTAP / astrometry.net / Asterion Web 等の"
echo "   外部ソルバーは必要に応じて別途導入してください。"
echo "========================================"

if [ -t 0 ]; then
  read -r -p "今すぐ TSPS を起動しますか？ [y/N]: " ans
  case "${ans:-N}" in
    [yY]|[yY][eE][sS])
      exec "$LAUNCHER_PATH"
      ;;
  esac
fi
