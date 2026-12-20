"""Run from the fa3 environment. Replay uses the existing stock PyTorch build."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile


def design(smoke):
    return dict(lengths=[4096] if smoke else [16384,32768,65536],
                prompts=1 if smoke else 5, warmup=2 if smoke else 10,
                iterations=5 if smoke else 30, layer=32, tile=[32,32],
                kernels=["regular","tma_serial","tma_pipeline","tma_split_16k"],
                smoke=smoke, placement=[0,25,50,75,100])


def logged(stage, command, out, env=None):
    with (out / "run.txt").open("a", encoding="utf-8", buffering=1) as log:
        def report(line):
            print(line, file=log)
            print(line, flush=True)

        report(f"Starting {stage}")
        try:
            with sp.Popen(command, stdout=sp.PIPE, stderr=sp.STDOUT, text=True,
                          errors="replace", env=env) as proc:
                for line in proc.stdout:
                    report(line.rstrip("\n"))
                code = proc.wait()
                report(f"{stage} exit code {code}")
                if code:
                    raise sp.CalledProcessError(code, command)
        except BaseException as exc:
            (out / "FAILED").write_text(f"{stage}: {exc}\n")
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--profile", action="store_true", help="Nsight Compute with --smoke or --tma-audit")
    parser.add_argument("--tma-audit", action="store_true",
                        help="Run 1 only: compare old and revised kernels with matched controls")
    parser.add_argument("--root", type=Path, help="Existing thesis_host_malloc directory")
    args = parser.parse_args()
    if args.profile and not (args.smoke or args.tma_audit):
        parser.error("--profile requires --smoke or --tma-audit")
    plan = design(args.smoke)
    plan["profile"] = args.profile
    plan["kernel_revision"] = "split-kv-v3"
    plan["audit"] = args.tma_audit
    if args.tma_audit:
        if args.profile:
            plan.update(lengths=[4096 if args.smoke else 32768], prompts=1, iterations=1)
        plan["kernels"].extend(["serial_v1", "pipeline_v1", "serial_v1_padded", "pipeline_elect"])
        plan["placement"] = [0,100]
    print(json.dumps(plan, indent=2), flush=True)
    if args.plan:
        return
    import fcntl
    from torch_host_malloc_common import (REPO, TORCH_COMMIT, default_root, cuda_home,
                                          runtime_environment, write_json)
    thesis = REPO / "thesis"
    src = thesis / "microbenchmarks/qwen_dense"
    root = args.root or default_root()
    build = json.loads((root / "manifest.json").read_text())
    if (build["upstream"] != TORCH_COMMIT or
            json.loads((root / "build_status.json").read_text())["state"] != "complete"):
        raise RuntimeError("Need completed stock PyTorch build")
    python = Path(build["wheels"]["stock"]["python"]).resolve(strict=True)
    cuda = cuda_home(build["cuda_home"])
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ["THESIS_SWEEP_ROOT"] = str(REPO)
    env = runtime_environment(cuda)
    outputs = thesis / "outputs"
    outputs.mkdir(exist_ok=True)
    with (outputs / ".tma_sweep.lock").open("a") as lock, tempfile.TemporaryDirectory(
            prefix="qwen_dense_", dir=root) as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        work = Path(tmp)
        if sp.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],
                           text=True).strip():
            raise RuntimeError("GPU busy. Retry on idle grace2.")
        label = "profile" if args.profile else ("smoke" if args.smoke else "full")
        if args.tma_audit:
            label = "audit_" + label
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out = outputs / "after december" / f"qwen_dense_{label}_{stamp}"
        out.mkdir(parents=True)
        print("Results:", out, flush=True)
        plan["commit"] = sp.check_output(["git","rev-parse","HEAD"], cwd=REPO, text=True).strip()
        plan["cuda_home"] = str(cuda)
        write_json(out / "plan.json", plan)
        (out / "gpu.txt").write_bytes(sp.check_output(["nvidia-smi"]))
        # Private build copy: full 64K BF16 K+V needs 256 MiB plus allocator rounding.
        alloc = (thesis / "pytorch_custom_alloc/grace_allocator.cpp").read_text()
        old = "constexpr size_t budget = 128 * 1024 * 1024;"
        if alloc.count(old) != 1:
            raise RuntimeError("Review updated Grace allocator budget")
        (work / "alloc.cpp").write_text(alloc.replace(old, old.replace("128", "512")))
        flags = [cuda/"bin/nvcc","-std=c++17","-O3","--shared","--cudart=shared","-Xcompiler=-fPIC,-pthread"]
        logged("allocator build", [*flags,work/"alloc.cpp","-o",work/"grace.so"], out, env)
        logged("kernel build", [*flags,"-arch=sm_90a","-lineinfo","-diag-suppress=20054",src/"dense.cu",
                        "-lcuda","-o",work/"dense.so"], out, env)
        bind = ["numactl","--cpunodebind=0","--membind=0"]
        logged("capture", [*bind,sys.executable,"-u",src/"capture.py",out,work], out)
        profile = []
        if args.profile:
            profile = ["ncu", "--kernel-name-base", "demangled", "--set", "full",
                       "--export", str(out / "pipeline")]
            if args.tma_audit:
                profile += ["--nvtx", "--nvtx-include", "qwen_audit/",
                            "--kernel-name", "regex:attention<"]
            else:
                profile += ["--kernel-name", "regex:attention<7>", "--launch-count", "1"]
        logged("replay", [*bind,*profile,python,"-u",src/"replay.py",out,work], out, env)
        if args.profile and not (out / "pipeline.ncu-rep").is_file():
            raise RuntimeError("No Nsight Compute report produced")
        if args.tma_audit or args.profile:
            (out / "SUCCESS").write_text("profile\n" if args.profile else "audit\n")
        print("Completed:", out, flush=True)


if __name__ == "__main__":
    main()
