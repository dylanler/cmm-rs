"""Run cmm-rs GPU tests and CPU-vs-GPU benchmarks on a live NVIDIA GPU via Modal."""
import pathlib
import subprocess
import modal

app = modal.App("cmm-rs-gpu-eval")

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "curl",
        "build-essential",
        "pkg-config",
        "libvulkan1",
        "vulkan-tools",
        "libx11-6",
        "libxext6",
        "libegl1",
        "libgl1",
        "libgles2",
        "ca-certificates",
    )
    .run_commands(
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable",
    )
    .env({
        "PATH": "/root/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "NVIDIA_DRIVER_CAPABILITIES": "all",
        "VK_ICD_FILENAMES": "/etc/vulkan/icd.d/nvidia_icd.json",
    })
    .add_local_dir(
        str(REPO_ROOT),
        remote_path="/workspace/cmm-rs",
        ignore=["target", ".git", "docs/charts"],
    )
)


@app.function(image=image, gpu="L4", timeout=600)
def run_gpu_tests_and_evals() -> dict:
    ws = "/workspace/cmm-rs"

    def run(cmd: str) -> str:
        print(f"\n$ {cmd}", flush=True)
        res = subprocess.run(
            cmd,
            shell=True,
            cwd=ws,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        print(res.stdout, flush=True)
        if res.returncode != 0:
            raise RuntimeError(f"Command failed ({res.returncode}): {cmd}\n{res.stdout[-2000:]}")
        return res.stdout

    nvidia_out = run("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader")
    run("vulkaninfo --summary || true")
    run("cargo test --workspace --features gpu")
    device_out = run(
        'RUSTFLAGS="-C target-cpu=native" cargo run --release --features gpu --bin cmm -- --device auto device'
    )
    eval_out = run(
        'RUSTFLAGS="-C target-cpu=native" cargo run --release --features gpu --bin cmm-eval'
    )
    results_json = (pathlib.Path(ws) / "eval_results" / "results.json").read_text()

    return {
        "nvidia_smi": nvidia_out.strip(),
        "device_json": device_out.strip(),
        "eval_stdout": eval_out,
        "results_json": results_json,
    }


@app.local_entrypoint()
def main():
    out = run_gpu_tests_and_evals.remote()
    print("\n=== MODAL GPU SUMMARY ===")
    print("GPU:", out["nvidia_smi"])
    print("Device:", out["device_json"])
    results_path = REPO_ROOT / "eval_results" / "results.json"
    results_path.write_text(out["results_json"])
    print(f"Saved GPU eval results to {results_path}")
