# MiniMax H3 VRAM OOM Fix za ComfyUI

**Problem:** GGUF difuzijski model (~11 GB na disku) + VAE (3.3 GB) + fragmentacija + dequant buferi = prelazi 24 GB VRAM na RX 7900 XTX.

**Ključni nalaz:** ComfyUI-GGUF *već* drži GGUF težine kvantizirane na GPU-u (ne dekompresuje ih u fp16 pri učitavanju). Ekspanzija na ~18 GB dolazi od: kvantiziranog modela (~11 GB) + VAE na GPU-u (~3.3 GB) + privremeni dequant buffer za najveći sloj + aktivacije + PyTorch overhead.

## Koraci (probati redom)

### Step 0: Dijagnostika (opciono)
```bash
cd /home/zarecare/AI/ComfyUI
./venv/bin/python3 /path/to/step0_diagnose_vram.py
```

### Step 1: max_split_size_mb:512
```bash
bash fix_h3_vram_oom.sh 1
```
Smanjuje fragmentaciju ograničavanjem veličine pojedinačnih alokacija.

### Step 2: Forsiran unload VAE-a (najvjerovatniji fix)
```bash
bash fix_h3_vram_oom.sh 2
```
Patchuje `comfy/model_management.py` da istjera VAE i ostale sekundarne modele sa GPU-a prije učitavanja velikog (>8 GB) modela. Pravi backup.

### Step 3: --lowvram (sigurni fallback)
```bash
bash fix_h3_vram_oom.sh 3
```
Učitava slojeve na GPU pojedinačno. Radi sigurno ali je **znatno sporiji**.

## Provjera
```bash
curl -s -X POST http://127.0.0.1:8188/api/prompt -H "Content-Type: application/json" -d @h3_cevap_ref2va.json
ls -la /home/zarecare/AI/ComfyUI/output/
```
Uspjeh = video fajl u output/ direktoriju.

## Rollback
```bash
cp comfy/model_management.py.bak_step2 comfy/model_management.py
```
