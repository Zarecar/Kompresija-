#!/usr/bin/env python3
"""
STEP 2: Automatically patch comfy/model_management.py to force-evict
VAE and other secondary models before loading a large (>8GB) model.

Usage:
  cd /home/zarecare/AI/ComfyUI
  ./venv/bin/python3 /path/to/step2_apply.py

Creates a backup at comfy/model_management.py.bak_step2
"""
import os
import sys
import shutil
import re

TARGET = "/home/zarecare/AI/ComfyUI/comfy/model_management.py"
BACKUP = TARGET + ".bak_step2"

PATCH_MARKER = "# --- VRAM pressure relief"

PATCH_CODE = '''
    # --- VRAM pressure relief: evict secondary models for large loads ---
    _estimated_size = 0
    for _x in models:
        _m = getattr(_x, "model", None) or _x
        if hasattr(_m, "model_size"):
            _estimated_size = max(_estimated_size, _m.model_size())
        elif hasattr(_m, "size"):
            _estimated_size = max(_estimated_size, _m.size())

    if _estimated_size > 8_000_000_000:  # > 8 GB
        logging.info(f"[vram-relief] Large model incoming ({_estimated_size / 1e9:.1f} GB), evicting non-essential models")
        _to_evict = []
        for _loaded in list(current_loaded_models):
            if _loaded not in models:
                _to_evict.append(_loaded)

        for _loaded in _to_evict:
            try:
                logging.info(f"[vram-relief] Evicting: {type(_loaded).__name__}")
                _loaded.model_unload()
            except Exception as _e:
                logging.warning(f"[vram-relief] Eviction failed: {_e}")

        if _to_evict:
            import gc
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
            free_mem = get_free_memory()
            logging.info(f"[vram-relief] After eviction: {free_mem / 1e9:.2f} GB free")
    # --- END VRAM pressure relief ---
'''

def main():
    if not os.path.isfile(TARGET):
        print(f"ERROR: {TARGET} not found")
        sys.exit(1)

    with open(TARGET, "r") as f:
        src = f.read()

    if PATCH_MARKER in src:
        print("Already patched. Remove the patch block first to re-apply.")
        sys.exit(0)

    # Find: def load_models_gpu(models
    pattern = r'(def load_models_gpu\(models[^)]*\)[^:]*:[ \t]*\n)'
    match = re.search(pattern, src)
    if not match:
        print("ERROR: Could not find 'def load_models_gpu(models...)' in the file.")
        print("The function may have been renamed or removed.")
        sys.exit(1)

    insert_pos = match.end()

    # Detect indentation from the next non-empty line
    rest = src[insert_pos:]
    for line in rest.split("\n"):
        stripped = line.lstrip()
        if stripped and not stripped.startswith("#"):
            indent = len(line) - len(stripped)
            break
    else:
        indent = 4

    # Re-indent the patch code
    indented_patch = ""
    for line in PATCH_CODE.strip("\n").split("\n"):
        if line.strip():
            # Remove the 4-space indent from the template, add actual indent
            dedented = line[4:] if line.startswith("    ") else line
            indented_patch += " " * indent + dedented + "\n"
        else:
            indented_patch += "\n"
    indented_patch += "\n"

    # Create backup
    shutil.copy2(TARGET, BACKUP)
    print(f"Backup: {BACKUP}")

    # Insert patch
    new_src = src[:insert_pos] + indented_patch + src[insert_pos:]

    with open(TARGET, "w") as f:
        f.write(new_src)

    print(f"PATCHED: {TARGET}")
    print()
    print("The patch will force-evict VAE and other models when a >8GB model loads.")
    print()
    print("Now restart ComfyUI:")
    print("  pkill -f 'python3.*main.py.*8188'")
    print("  sleep 2")
    print("  cd /home/zarecare/AI/ComfyUI")
    print("  PYTHONPATH= PYTORCH_HIP_ALLOC_CONF='max_split_size_mb:512' \\")
    print("    nohup ./venv/bin/python3 -u main.py --disable-pinned-memory --port 8188 >> /tmp/comfyui_h3_step2.log 2>&1 &")

if __name__ == "__main__":
    main()
