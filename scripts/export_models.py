#!/usr/bin/env python3
"""Export YOLOv11n to ONNX and benchmark on NVIDIA CUDAExecutionProvider (WSL2 GTX 1650).

Compares FP32 vs FP16 graph throughput on TU117 (sm_75) and records the fastest
CUDA-accelerated model path in $FOREST_RUNTIME_DIR/models/active_model.json.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

RUNTIME_DIR = Path(os.environ.get("FOREST_RUNTIME_DIR", str(Path.home() / "forest_runtime")))
RUNTIME_MODELS = RUNTIME_DIR / "models"
PT_PATH = RUNTIME_MODELS / "yolo11n.pt"
ONNX_FP32_PATH = RUNTIME_MODELS / "yolo11n_fp32.onnx"
ONNX_FP16_PATH = RUNTIME_MODELS / "yolo11n_fp16.onnx"
ACTIVE_META_PATH = RUNTIME_MODELS / "active_model.json"


def ensure_wsl_cuda_env() -> None:
    """Ensure WSL2 CUDA shim library is visible before importing onnxruntime."""
    wsl_lib = "/usr/lib/wsl/lib"
    ld_path = os.environ.get("LD_LIBRARY_PATH", "")
    if wsl_lib not in ld_path.split(":"):
        os.environ["LD_LIBRARY_PATH"] = f"{wsl_lib}:{ld_path}" if ld_path else wsl_lib


def export_onnx_models(imgsz=(480, 640)) -> None:
    RUNTIME_MODELS.mkdir(parents=True, exist_ok=True)
    if not PT_PATH.exists():
        from ultralytics import YOLO
        print(f"[export] Downloading yolo11n.pt into {PT_PATH}...")
        YOLO(str(PT_PATH))

    from ultralytics import YOLO

    if not ONNX_FP32_PATH.exists():
        print(f"[export] Exporting FP32 ONNX {imgsz} -> {ONNX_FP32_PATH}")
        model = YOLO(str(PT_PATH))
        out = model.export(
            format="onnx",
            imgsz=list(imgsz),
            opset=17,
            simplify=True,
            dynamic=False,
            half=False,
        )
        shutil.move(str(out), str(ONNX_FP32_PATH))

    if not ONNX_FP16_PATH.exists():
        print(f"[export] Converting FP32 ONNX -> FP16 ONNX {ONNX_FP16_PATH}")
        try:
            import onnx
            from onnxruntime.transformers import float16

            model_fp32 = onnx.load(str(ONNX_FP32_PATH))
            model_fp16 = float16.convert_float_to_float16(
                model_fp32,
                keep_io_types=True,
                op_block_list=["Resize", "Softmax", "TopK"],
            )
            onnx.save(model_fp16, str(ONNX_FP16_PATH))
        except Exception as exc:
            print(f"[export] FP16 conversion warning ({exc}); trying Ultralytics direct FP16 export...")
            try:
                model = YOLO(str(PT_PATH))
                out = model.export(
                    format="onnx",
                    imgsz=list(imgsz),
                    opset=17,
                    simplify=True,
                    dynamic=False,
                    half=True,
                    device=0,
                )
                shutil.move(str(out), str(ONNX_FP16_PATH))
            except Exception as exc2:
                print(f"[export] Direct FP16 export skipped: {exc2}")


def get_vram_usage_mib() -> int:
    try:
        smi = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
        out = subprocess.check_output(
            [smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return -1


def benchmark_model(model_path: Path, warmup: int = 15, iters: int = 60):
    import onnxruntime as ort

    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls(cuda=True, cudnn=True)

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    providers = [
        (
            "CUDAExecutionProvider",
            {
                "device_id": 0,
                "arena_extend_strategy": "kSameAsRequested",
                "gpu_mem_limit": 512 * 1024 * 1024,
                "cudnn_conv_algo_search": "HEURISTIC",
                "do_copy_in_default_stream": True,
            },
        ),
        "CPUExecutionProvider",
    ]
    sess = ort.InferenceSession(str(model_path), sess_options=so, providers=providers)
    active_providers = sess.get_providers()
    if "CUDAExecutionProvider" not in active_providers:
        raise RuntimeError(
            f"CUDAExecutionProvider failed to activate for {model_path}! Got: {active_providers}"
        )

    inp = sess.get_inputs()[0]
    shape = inp.shape
    dtype = np.float16 if "float16" in inp.type else np.float32
    dummy = np.random.rand(*shape).astype(dtype)

    for _ in range(warmup):
        sess.run(None, {inp.name: dummy})

    times_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        sess.run(None, {inp.name: dummy})
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    vram_mib = get_vram_usage_mib()
    arr = np.array(times_ms)
    result = {
        "model_path": str(model_path),
        "input_name": inp.name,
        "input_shape": shape,
        "input_dtype": str(dtype),
        "active_provider": active_providers[0],
        "mean_ms": float(arr.mean()),
        "p95_ms": float(np.percentile(arr, 95)),
        "fps": float(1000.0 / arr.mean()),
        "gpu_mem_used_mib": vram_mib,
    }
    print(
        f"[bench] {model_path.name}: provider={result['active_provider']} "
        f"mean={result['mean_ms']:.2f} ms p95={result['p95_ms']:.2f} ms "
        f"fps={result['fps']:.1f} total_gpu_mem={vram_mib} MiB"
    )
    del sess
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--imgsz", type=int, nargs=2, default=[480, 640], help="H W")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--iters", type=int, default=60)
    args = parser.parse_args()

    ensure_wsl_cuda_env()
    export_onnx_models(tuple(args.imgsz))

    if args.benchmark:
        candidates = []
        for p in (ONNX_FP32_PATH, ONNX_FP16_PATH):
            if p.exists():
                try:
                    candidates.append(benchmark_model(p, iters=args.iters))
                except Exception as exc:
                    print(f"[bench] Failed on {p.name}: {exc}")
        if not candidates:
            print("[bench] ERROR: No ONNX model ran on CUDAExecutionProvider!", file=sys.stderr)
            return 1

        best = min(candidates, key=lambda r: r["mean_ms"])
        ACTIVE_META_PATH.write_text(json.dumps(best, indent=2) + "\n")
        print(f"[bench] Selected active model: {best['model_path']} ({best['mean_ms']:.2f} ms, {best['fps']:.1f} FPS)")
        print(f"[bench] Active Provider: {best['active_provider']}")
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
