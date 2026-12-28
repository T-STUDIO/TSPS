@echo off
chcp 65001 >nul
setlocal EnableExtensions

REM TSPS (solver_server.py) - Windows セットアップスクリプト
REM 配置先: リポジトリ直下 (README.md / ps フォルダと同じ階層) 推奨
REM         (ps フォルダ直下に置いた場合も自動認識します)

set "SCRIPT_DIR=%~dp0"
set "APP_SUBDIR="

if exist "%SCRIPT_DIR%ps\solver_server.py" (
    set "APP_DIR=%SCRIPT_DIR%ps"
    set "APP_SUBDIR=ps"
    goto found_app
)
if exist "%SCRIPT_DIR%solver_server.py" (
    set "APP_DIR=%SCRIPT_DIR%"
    if "%APP_DIR:~-1%"=="\" set "APP_DIR=%APP_DIR:~0,-1%"
    goto found_app
)

echo [エラー] solver_server.py が見つかりません。
echo このスクリプトは TSPS リポジトリ直下 (ps フォルダと同じ階層)、または ps フォルダ内に置いて実行してください。
pause
exit /b 1

:found_app
set "VENV_DIR=%APP_DIR%\.venv"
set "LAUNCHER_PATH=%SCRIPT_DIR%start-tsps.bat"

echo ========================================
echo  TSPS Windows セットアップ
echo  アプリフォルダ: %APP_DIR%
echo ========================================

call :find_python
if not errorlevel 1 goto python_ok

echo [情報] Python 3 (venv 利用可能) が見つからないため、winget で Python 3.12 を導入します...
where winget >nul 2>&1
if errorlevel 1 goto no_winget

winget install --id Python.Python.3.12 -e --accept-source-agreements --accept-package-agreements
call :find_python
if not errorlevel 1 goto python_ok

echo [案内] Python の導入処理を実行しましたが、反映に再起動が必要な場合があります。
echo このウィンドウを閉じて、もう一度 install-windows.bat を実行してください。
pause
exit /b 1

:no_winget
echo [エラー] winget が利用できません。
echo https://www.python.org/downloads/ から Python 3.12 をインストール後、再実行してください。
pause
exit /b 1

:python_ok
for /f "delims=" %%v in ('%PYTHON_CMD% --version 2^>^&1') do set "PY_VER=%%v"
echo [確認] %PY_VER% (venv 利用可能) が見つかりました。

echo.
echo [1/4] データベースファイル (astro_db.zip) を確認しています...
if not exist "%APP_DIR%\astro_db.zip" goto skip_unzip
set "NEED_UNZIP=0"
if not exist "%APP_DIR%\astro_db.sqlite" set "NEED_UNZIP=1"
if not exist "%APP_DIR%\astro_db.json" set "NEED_UNZIP=1"
if "%NEED_UNZIP%"=="0" goto skip_unzip

echo [情報] astro_db.zip から不足している astro_db.sqlite / astro_db.json を展開します...
%PYTHON_CMD% -c "import os,sys,zipfile; d=sys.argv[1]; targets={'astro_db.sqlite','astro_db.json'}; z=zipfile.ZipFile(os.path.join(d,'astro_db.zip'),'r'); [None if (info.is_dir() or os.path.basename(info.filename) not in targets or os.path.exists(os.path.join(d,os.path.basename(info.filename)))) else (open(os.path.join(d,os.path.basename(info.filename)),'wb').write(z.read(info)), print('[展開完了]', os.path.basename(info.filename))) for info in z.infolist()]; z.close()" "%APP_DIR%"
if errorlevel 1 goto step_error
goto after_unzip

:skip_unzip
echo [確認] 追加の展開は不要です。

:after_unzip
echo.
echo [2/4] Python 仮想環境 (.venv) を作成しています...
if exist "%VENV_DIR%\Scripts\python.exe" (
    echo [確認] 既存の仮想環境を使用します: %VENV_DIR%
) else (
    %PYTHON_CMD% -m venv "%VENV_DIR%"
    if errorlevel 1 goto step_error
)

echo.
echo [3/4] 必要な Python パッケージをインストールしています...
"%VENV_DIR%\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto step_error
"%VENV_DIR%\Scripts\python.exe" -m pip install fastapi uvicorn python-multipart pillow gdown numpy onnxruntime onnx
if errorlevel 1 goto step_error

echo.
echo [4/4] 起動スクリプト (start-tsps.bat) を作成しています...
if "%APP_SUBDIR%"=="ps" goto make_launcher_ps
(
    echo @echo off
    echo chcp 65001 ^>nul
    echo setlocal EnableExtensions
    echo cd /d "%%~dp0"
    echo echo TSPS solver_server.py を起動します...
    echo echo 接続先URL: http://localhost:6001
    echo echo 停止する場合はこのウィンドウを閉じるか Ctrl+C を押してください。
    echo start "" /min cmd /c "timeout /t 2 /nobreak >nul & start http://localhost:6001"
    echo ".venv\Scripts\python.exe" solver_server.py
    echo pause
) > "%LAUNCHER_PATH%"
goto launcher_done

:make_launcher_ps
(
    echo @echo off
    echo chcp 65001 ^>nul
    echo setlocal EnableExtensions
    echo cd /d "%%~dp0ps"
    echo echo TSPS solver_server.py を起動します...
    echo echo 接続先URL: http://localhost:6001
    echo echo 停止する場合はこのウィンドウを閉じるか Ctrl+C を押してください。
    echo start "" /min cmd /c "timeout /t 2 /nobreak >nul & start http://localhost:6001"
    echo ".venv\Scripts\python.exe" solver_server.py
    echo pause
) > "%LAUNCHER_PATH%"

:launcher_done

echo.
echo ========================================
echo  TSPS のセットアップが完了しました
echo  起動方法: start-tsps.bat をダブルクリック
echo  接続先URL: http://localhost:6001
echo  ※ASTAP / astrometry.net / Asterion Web 等の
echo    外部ソルバーは必要に応じて別途導入してください。
echo ========================================
echo.

choice /c YN /n /m "今すぐ TSPS を起動しますか？ [Y/N]: "
if errorlevel 2 exit /b 0
call "%LAUNCHER_PATH%"
exit /b 0

:step_error
echo.
echo [エラー] セットアップ途中でエラーが発生しました。上のメッセージを確認してください。
pause
exit /b 1

:find_python
set "PYTHON_CMD="
py -3.12 -c "import sys,venv,ensurepip; assert sys.version_info[0]==3" >nul 2>&1
if not errorlevel 1 (
    set "PYTHON_CMD=py -3.12"
    exit /b 0
)
py -3 -c "import sys,venv,ensurepip; assert sys.version_info[0]==3" >nul 2>&1
if not errorlevel 1 (
    set "PYTHON_CMD=py -3"
    exit /b 0
)
python -c "import sys,venv,ensurepip; assert sys.version_info[0]==3" >nul 2>&1
if not errorlevel 1 (
    set "PYTHON_CMD=python"
    exit /b 0
)
exit /b 1
