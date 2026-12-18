"""
STEP 0 (optional): Diagnostic — run BEFORE any fix to baseline VRAM usage.

Place this file in /home/zarecare/AI/ComfyUI/ and run:
  cd /home/zarecare/AI/ComfyUI && ./venv/bin/python3 step0_diagnose_vram.py

It will show:
- GPU total/free/used VRAM
- PyTorch allocator stats (allocated vs reserved vs fragmentation)
- The GGUF file's actual quantization types per tensor
"""
import subprocess
import sys
import os

def show_gpu_mem():
    """Show AMD GPU memory via rocm-smi"""
    print("=== GPU Memory (rocm-smi) ===")
    try:
        out = subprocess.check_output(["rocm-smi", "--showmeminfo", "vram"], text=True)
        print(out)
    except FileNotFoundError:
        print("rocm-smi not found, trying amdgpu_top...")
        try:
            out = subprocess.check_output(["amdgpu_top", "-d"], text=True, timeout=5)
            print(out[:500])
        except Exception:
            print("No AMD GPU monitoring tool found.")
    print()

def show_pytorch_mem():
    """Show PyTorch HIP memory stats"""
    print("=== PyTorch HIP Memory ===")
    try:
        import torch
        if not torch.cuda.is_available():
            print("CUDA/HIP not available to PyTorch")
            return
        for i in range(torch.cuda.device_count()):
            print(f"Device {i}: {torch.cuda.get_device_name(i)}")
            alloc = torch.cuda.memory_allocated(i) / 1024**3
            reserved = torch.cuda.memory_reserved(i) / 1024**3
            total = torch.cuda.get_device_properties(i).total_mem / 1024**3
            print(f"  Allocated: {alloc:.2f} GB")
            print(f"  Reserved:  {reserved:.2f} GB")
            print(f"  Fragmentation (reserved-allocated): {reserved - alloc:.2f} GB")
            print(f"  Total:     {total:.2f} GB")
            print(f"  Free:      {total - reserved:.2f} GB")

            # Detailed stats if available
            try:
                stats = torch.cuda.memory_stats(i)
                print(f"  Peak allocated: {stats.get('allocated_bytes.all.peak', 0) / 1024**3:.2f} GB")
                print(f"  Peak reserved:  {stats.get('reserved_bytes.all.peak', 0) / 1024**3:.2f} GB")
                print(f"  Num alloc retries: {stats.get('num_alloc_retries', 0)}")
                print(f"  Num OOM: {stats.get('num_ooms', 0)}")
            except Exception:
                pass
    except ImportError:
        print("PyTorch not importable from this venv")
    print()

def inspect_gguf(path):
    """Show GGUF file tensor types and sizes"""
    print(f"=== GGUF Inspection: {os.path.basename(path)} ===")
    try:
        from gguf import GGUFReader
        reader = GGUFReader(path)

        type_sizes = {}
        total_params = 0
        total_bytes_quant = 0
        total_bytes_fp16 = 0

        for tensor in reader.tensors:
            ttype = str(tensor.tensor_type).split(".")[-1]
            numel = 1
            for d in tensor.shape:
                numel *= d

            # Approximate bytes in quantized form
            qbytes = tensor.n_bytes if hasattr(tensor, 'n_bytes') else len(tensor.data)
            # Bytes if dequantized to fp16
            fp16_bytes = numel * 2

            if ttype not in type_sizes:
                type_sizes[ttype] = {"count": 0, "params": 0, "qbytes": 0, "fp16_bytes": 0}
            type_sizes[ttype]["count"] += 1
            type_sizes[ttype]["params"] += numel
            type_sizes[ttype]["qbytes"] += qbytes
            type_sizes[ttype]["fp16_bytes"] += fp16_bytes

            total_params += numel
            total_bytes_quant += qbytes
            total_bytes_fp16 += fp16_bytes

        print(f"{'Type':<20} {'Layers':>6} {'Params':>14} {'Quant GB':>10} {'FP16 GB':>10} {'Ratio':>6}")
        print("-" * 70)
        for ttype, info in sorted(type_sizes.items()):
            qgb = info["qbytes"] / 1024**3
            fgb = info["fp16_bytes"] / 1024**3
            ratio = info["fp16_bytes"] / info["qbytes"] if info["qbytes"] > 0 else 0
            print(f"{ttype:<20} {info['count']:>6} {info['params']:>14,} {qgb:>10.2f} {fgb:>10.2f} {ratio:>6.1f}x")

        print("-" * 70)
        print(f"{'TOTAL':<20} {'':<6} {total_params:>14,} {total_bytes_quant/1024**3:>10.2f} {total_bytes_fp16/1024**3:>10.2f} {total_bytes_fp16/total_bytes_quant:>6.1f}x")
        print()
        print(f"If ALL tensors were dequantized to fp16 on GPU: {total_bytes_fp16/1024**3:.2f} GB")
        print(f"Quantized on-GPU footprint (ideal): {total_bytes_quant/1024**3:.2f} GB")
        print(f"Expansion factor: {total_bytes_fp16/total_bytes_quant:.1f}x")

    except ImportError:
        print("gguf package not installed. Install with: pip install gguf")
        print("Or inspect with: python3 -m gguf.gguf_reader <path>")
    except Exception as e:
        print(f"Error reading GGUF: {e}")
    print()

if __name__ == "__main__":
    show_gpu_mem()
    show_pytorch_mem()

    # Find GGUF files
    model_dirs = [
        "/home/zarecare/AI/ComfyUI/models/unet",
        "/home/zarecare/AI/ComfyUI/models/diffusion_models",
        "/home/zarecare/AI/ComfyUI/models/checkpoints",
    ]

    found = False
    for d in model_dirs:
        if os.path.isdir(d):
            for f in os.listdir(d):
                if f.endswith(".gguf"):
                    inspect_gguf(os.path.join(d, f))
                    found = True

    if not found:
        print("No .gguf files found in standard model directories.")
        print("Pass a path as argument: python3 step0_diagnose_vram.py /path/to/model.gguf")

    if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):
        inspect_gguf(sys.argv[1])
