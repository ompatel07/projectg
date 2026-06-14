# build.spec — PyInstaller config for Project G
#
# Build command:
#   pyinstaller build.spec
#
# NOTE: Qt WebEngine requires --onedir (not --onefile) because
# QtWebEngineProcess.exe and its resource .pak files must sit next
# to the main executable. The output folder is dist/G/.
#
# Install deps first:
#   pip install PyQt6 PyQt6-WebEngine pyinstaller

import sys
import os
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

block_cipher = None

PROJECT = os.path.dirname(os.path.abspath(SPEC))

# ── Data files ────────────────────────────────────────────────
datas = [
    # UI assets (html, css, js)
    (os.path.join(PROJECT, "ui"),        "ui"),
    # Python source modules loaded at runtime
    (os.path.join(PROJECT, "brain.py"),      "."),
    (os.path.join(PROJECT, "memory.py"),     "."),
    (os.path.join(PROJECT, "voice.py"),      "."),
    (os.path.join(PROJECT, "ears.py"),       "."),
    (os.path.join(PROJECT, "extractor.py"),  "."),
    (os.path.join(PROJECT, "rollup.py"),     "."),
    (os.path.join(PROJECT, "intent.py"),     "."),
    (os.path.join(PROJECT, "tools.py"),      "."),
    (os.path.join(PROJECT, "agent.py"),      "."),
    (os.path.join(PROJECT, "vertex_llm.py"), "."),
    (os.path.join(PROJECT, "fs_tools.py"),   "."),
    (os.path.join(PROJECT, "control.py"),    "."),
    (os.path.join(PROJECT, "vision.py"),     "."),
    (os.path.join(PROJECT, "cursor.py"),     "."),
    (os.path.join(PROJECT, "som.py"),        "."),
    (os.path.join(PROJECT, "vision_brain.py"), "."),
    (os.path.join(PROJECT, "uia.py"),        "."),
    (os.path.join(PROJECT, "detect.py"),     "."),
    (os.path.join(PROJECT, "config.py"),     "."),
]

# Collect QtWebEngine resources automatically
datas += collect_data_files("PyQt6", include_py_files=False)

hiddenimports = [
    "PyQt6.QtWebEngineWidgets",
    "PyQt6.QtWebEngineCore",
    "PyQt6.QtWebChannel",
    "PyQt6.QtNetwork",
    "google.genai",
    "google.auth",
    "groq",
    "numpy",
    "sounddevice",
    "mss",
    "PIL",
    "pyautogui",
    "pynput",
    "openai",
    "cv2",
    "easyocr",
    "torch",
    "uiautomation",
    "comtypes",
]

# ── Analysis ──────────────────────────────────────────────────
a = Analysis(
    [os.path.join(PROJECT, "main.py")],
    pathex=[PROJECT],
    binaries=collect_dynamic_libs("PyQt6"),
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "PIL", "cv2"],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,         # onedir mode (required for WebEngine)
    name="G",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,                 # no console window
    disable_windowed_traceback=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,                     # add an .ico path here if you have one
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="G",
)
