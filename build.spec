# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec file – packages main.py + models/ + db/ into a single
Windows executable.

Usage
-----
    pip install pyinstaller
    pyinstaller build.spec

The resulting executable is placed in ``dist/``.

Bundle contents
---------------
- ``main.py``                     – FastAPI entrypoint
- ``config.py``                   – configuration (handles frozen paths)
- ``core/``                       – detection, recognition, pipeline, health
- ``db/``                         – SQLite helpers (schema.py, local_cache.py)
- ``models/detector.onnx``        – YuNet face-detection model  (~340 KB)
- ``models/recognizer.onnx``      – MobileFaceNet embedding model  (~4.5 MB)

The database file (``attendance.db``) is NOT bundled – it is created
fresh on first launch in a user-writable directory (see ``config.py``).
"""

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

# ---------------------------------------------------------------------------
# Collect onnxruntime native libraries so they are bundled correctly
# ---------------------------------------------------------------------------
ort_datas, ort_binaries = collect_data_files("onnxruntime"), collect_dynamic_libs("onnxruntime")

# ---------------------------------------------------------------------------
# Analysis – discover every import and resource
# ---------------------------------------------------------------------------
a = Analysis(
    # Entry-point script
    ["main.py"],

    # Additional paths to search for imports (project root)
    pathex=["."],

    # Data files bundled into the exe (source → dest inside bundle)
    datas=[
        ("models/detector.onnx", "models"),     # YuNet ONNX model
        ("models/recognizer.onnx", "models"),   # MobileFaceNet ONNX model
    ] + ort_datas,

    # Native binaries
    binaries=ort_binaries,

    # Ensure these packages are fully collected
    hiddenimports=[
        "onnxruntime",
        "onnxruntime.capi._ld_preload",
        "cv2",
        "numpy",
        "numpy.core._methods",
        "numpy.lib.format",
        "fastapi",
        "uvicorn",
        "uvicorn.loops",
        "uvicorn.loops.auto",
        "uvicorn.protocols",
        "uvicorn.protocols.http",
        "uvicorn.protocols.http.auto",
        "uvicorn.protocols.websockets",
        "uvicorn.protocols.websockets.auto",
        "uvicorn.lifespan",
        "uvicorn.lifespan.on",
        "starlette",
        "pydantic",
        "pydantic.deprecated",
        "PIL",
        "PIL.Image",
        "multiprocessing",
        "sqlite3",
        "anyio",
        "anyio._backends",
        "anyio._backends._asyncio",
    ],

    # Exclude unnecessary modules to reduce binary size
    exclude_binaries=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter",
        "matplotlib",
        "scipy",
        "pandas",
        "jupyter",
        "IPython",
        "notebook",
        "tensorflow",
        "torch",
    ],

    # Do not follow imports in the venv site-packages outside the project
    noarchive=False,
)

# ---------------------------------------------------------------------------
# Remove duplicated binaries (PyInstaller may collect them twice)
# ---------------------------------------------------------------------------
a.binaries = list(set(a.binaries))

# ---------------------------------------------------------------------------
# PYZ – compress pure-Python modules into a single archive
# ---------------------------------------------------------------------------
pyz = PYZ(a.pure)

# ---------------------------------------------------------------------------
# EXE – single-file Windows executable
# ---------------------------------------------------------------------------
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    name="face_attendance_service",
    icon=None,                          # Set to an .ico path to add a custom icon
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,                           # Compress with UPX if installed
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,                       # Show console window (set False for GUI-only)
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
