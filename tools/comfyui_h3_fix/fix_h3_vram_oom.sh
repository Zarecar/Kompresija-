#!/bin/bash
set -e

# ============================================================
# MiniMax H3 VRAM OOM Fix — Master Script
# ============================================================
# Run steps in order. After each step, submit the workflow.
# If video appears in output/, you're done.
#
# Usage: bash fix_h3_vram_oom.sh [step_number]
#   step_number: 0 (diagnose), 1, 2, 3, or "all" (default: 1)
# ============================================================

COMFY="/home/zarecare/AI/ComfyUI"
WORKFLOW="$COMFY/h3_cevap_ref2va.json"
SUBMIT_URL="http://127.0.0.1:8188/api/prompt"

step=${1:-1}

kill_comfy() {
    echo ">>> Stopping existing ComfyUI..."
    pkill -f "python3.*main.py.*8188" 2>/dev/null || true
    sleep 3
}

start_comfy() {
    local extra_args="$1"
    local logfile="$2"
    echo ">>> Starting ComfyUI (log: $logfile)..."
    cd "$COMFY"
    PYTHONPATH= \
    PYTORCH_HIP_ALLOC_CONF="max_split_size_mb:512" \
    nohup ./venv/bin/python3 -u main.py \
        --disable-pinned-memory \
        --port 8188 \
        $extra_args \
        >> "$logfile" 2>&1 &
    local pid=$!
    echo "    PID: $pid"

    # Wait for startup
    echo "    Waiting for server..."
    for i in $(seq 1 30); do
        if curl -s http://127.0.0.1:8188/ > /dev/null 2>&1; then
            echo "    Server ready!"
            return 0
        fi
        sleep 2
    done
    echo "    WARNING: Server may not be ready yet. Check log."
}

submit_workflow() {
    echo ">>> Submitting H3 workflow..."
    if [ ! -f "$WORKFLOW" ]; then
        echo "    ERROR: Workflow not found at $WORKFLOW"
        return 1
    fi
    local resp
    resp=$(curl -s -X POST "$SUBMIT_URL" -H "Content-Type: application/json" -d @"$WORKFLOW" 2>&1)
    echo "    Response: $resp"
    echo ""
    echo ">>> Watch for completion:"
    echo "    tail -f /tmp/comfyui_h3_*.log | grep -E '(OOM|Error|output|Saved|VRAM|vram-relief)'"
    echo "    ls -la $COMFY/output/"
}

# ----- STEP 0: Diagnose -----
if [ "$step" = "0" ] || [ "$step" = "all" ]; then
    echo ""
    echo "===== STEP 0: Diagnose VRAM ====="
    cd "$COMFY"

    # GPU memory
    echo "--- rocm-smi ---"
    rocm-smi --showmeminfo vram 2>/dev/null || echo "(rocm-smi not available)"

    # PyTorch memory
    echo ""
    echo "--- PyTorch HIP memory ---"
    ./venv/bin/python3 -c "
import torch
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f'Device {i}: {props.name}')
        print(f'  Total: {props.total_mem / 1024**3:.2f} GB')
        print(f'  Allocated: {torch.cuda.memory_allocated(i) / 1024**3:.2f} GB')
        print(f'  Reserved: {torch.cuda.memory_reserved(i) / 1024**3:.2f} GB')
else:
    print('CUDA/HIP not available')
" 2>&1

    # Find GGUF files
    echo ""
    echo "--- GGUF model files ---"
    find "$COMFY/models" -name "*.gguf" -exec ls -lh {} \; 2>/dev/null || echo "No GGUF files found"

    echo ""
    echo "--- VAE files ---"
    find "$COMFY/models/vae" -type f -exec ls -lh {} \; 2>/dev/null || echo "No VAE directory"

    if [ "$step" = "0" ]; then
        echo ""
        echo "Diagnosis complete. Run with step 1 to begin fixes."
        exit 0
    fi
fi

# ----- STEP 1: max_split_size_mb:512 -----
if [ "$step" = "1" ] || [ "$step" = "all" ]; then
    echo ""
    echo "===== STEP 1: max_split_size_mb:512 ====="
    echo "This reduces memory fragmentation by capping allocation block size."
    echo ""

    kill_comfy
    start_comfy "" "/tmp/comfyui_h3_step1.log"
    echo ""
    echo ">>> Ready. Submit the workflow and watch for OOM:"
    echo "    cd $COMFY && curl -s -X POST $SUBMIT_URL -H 'Content-Type: application/json' -d @h3_cevap_ref2va.json"
    echo "    tail -f /tmp/comfyui_h3_step1.log"
    echo ""
    echo "If OOM persists, run: bash fix_h3_vram_oom.sh 2"

    if [ "$step" != "all" ]; then exit 0; fi
fi

# ----- STEP 2: Force VAE unload + max_split_size_mb -----
if [ "$step" = "2" ] || [ "$step" = "all" ]; then
    echo ""
    echo "===== STEP 2: Force VAE unload before GGUF load ====="
    echo "Patches model_management.py to evict VAE when large model loads."
    echo ""

    kill_comfy

    cd "$COMFY"

    # Check if already patched
    if grep -q "VRAM pressure relief" comfy/model_management.py 2>/dev/null; then
        echo "    Already patched (step 2 marker found)."
    else
        # Backup
        cp comfy/model_management.py comfy/model_management.py.bak_step2
        echo "    Backup: comfy/model_management.py.bak_step2"

        # Apply patch using Python
        ./venv/bin/python3 -c "
import re

TARGET = 'comfy/model_management.py'
with open(TARGET) as f:
    src = f.read()

PATCH = '''
    # --- VRAM pressure relief: evict secondary models for large loads ---
    _estimated_size = 0
    for _x in models:
        _m = getattr(_x, \"model\", None) or _x
        if hasattr(_m, \"model_size\"):
            _estimated_size = max(_estimated_size, _m.model_size())
        elif hasattr(_m, \"size\"):
            _estimated_size = max(_estimated_size, _m.size())

    if _estimated_size > 8_000_000_000:
        logging.info(f\"[vram-relief] Large model incoming ({_estimated_size / 1e9:.1f} GB), evicting non-essential models\")
        _to_evict = []
        for _loaded in list(current_loaded_models):
            if _loaded not in models:
                _to_evict.append(_loaded)

        for _loaded in _to_evict:
            try:
                logging.info(f\"[vram-relief] Evicting: {type(_loaded).__name__}\")
                _loaded.model_unload()
            except Exception as _e:
                logging.warning(f\"[vram-relief] Eviction failed: {_e}\")

        if _to_evict:
            import gc
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
            free_mem = get_free_memory()
            logging.info(f\"[vram-relief] After eviction: {free_mem / 1e9:.2f} GB free\")
    # --- END VRAM pressure relief ---

'''

match = re.search(r'(def load_models_gpu\(models[^)]*\)[^:]*:[ \t]*\n)', src)
if not match:
    raise RuntimeError('Could not find load_models_gpu function')

insert_pos = match.end()
new_src = src[:insert_pos] + PATCH + src[insert_pos:]

with open(TARGET, 'w') as f:
    f.write(new_src)

print('    Patch applied successfully.')
"
    fi

    start_comfy "" "/tmp/comfyui_h3_step2.log"
    echo ""
    echo ">>> Ready. Submit the workflow:"
    echo "    cd $COMFY && curl -s -X POST $SUBMIT_URL -H 'Content-Type: application/json' -d @h3_cevap_ref2va.json"
    echo "    tail -f /tmp/comfyui_h3_step2.log | grep -E '(OOM|Error|vram-relief|output|Saved)'"
    echo ""
    echo "If OOM persists, run: bash fix_h3_vram_oom.sh 3"

    if [ "$step" != "all" ]; then exit 0; fi
fi

# ----- STEP 3: --lowvram mode -----
if [ "$step" = "3" ] || [ "$step" = "all" ]; then
    echo ""
    echo "===== STEP 3: --lowvram (layer-by-layer GPU loading) ====="
    echo "WARNING: This will be SIGNIFICANTLY slower but uses much less VRAM."
    echo ""

    kill_comfy
    start_comfy "--lowvram" "/tmp/comfyui_h3_step3.log"
    echo ""
    echo ">>> Ready. Submit the workflow:"
    echo "    cd $COMFY && curl -s -X POST $SUBMIT_URL -H 'Content-Type: application/json' -d @h3_cevap_ref2va.json"
    echo "    tail -f /tmp/comfyui_h3_step3.log"

    if [ "$step" != "all" ]; then exit 0; fi
fi

echo ""
echo "===== Done ====="
echo "Check for video output: ls -la $COMFY/output/"
