"""Print a JSON record of the Python stack, CUDA devices and an FP64 check per visible GPU.

Called by runtime_probe.sh inside a Slurm job. Reads the environment; writes only stdout.
"""

import json
import os
import platform
import sys


def main():
    out = {
        "executable": sys.executable,
        "version": sys.version,
        "prefix": sys.prefix,
        "base_prefix": sys.base_prefix,
        "platform": platform.platform(),
        "node": platform.node(),
        "path": sys.path,
        "pythonpath_env": os.environ.get("PYTHONPATH"),
    }
    versions = {}
    for name in (
        "numpy", "scipy", "torch", "astropy", "fitsio", "h5py", "pytest",
        "threadpoolctl", "yaml",
    ):
        try:
            mod = __import__(name)
            versions[name] = getattr(mod, "__version__", "?")
            versions[name + "_file"] = getattr(mod, "__file__", "?")
        except Exception as exc:  # record, never fail
            versions[name] = f"IMPORT FAILED: {exc!r}"
    out["packages"] = versions
    try:
        from threadpoolctl import threadpool_info

        out["threadpools"] = threadpool_info()
    except Exception as exc:
        out["threadpools"] = repr(exc)
    try:
        import numpy as np
        import torch

        out["torch"] = {
            "version": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version()
            if torch.backends.cudnn.is_available()
            else None,
            "cuda_available": torch.cuda.is_available(),
            "device_count": torch.cuda.device_count(),
            "num_threads": torch.get_num_threads(),
            "num_interop_threads": torch.get_num_interop_threads(),
            "default_dtype": str(torch.get_default_dtype()),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }
        rng = np.random.default_rng(12345)
        a = rng.standard_normal((512, 512))
        b = rng.standard_normal((512, 512))
        ref = a @ b
        devices = []
        for i in range(torch.cuda.device_count()):
            prop = torch.cuda.get_device_properties(i)
            ta = torch.from_numpy(a).to(f"cuda:{i}")
            tb = torch.from_numpy(b).to(f"cuda:{i}")
            tc = ta @ tb
            torch.cuda.synchronize(i)
            got = tc.cpu().numpy()
            diff = np.abs(got - ref)
            devices.append(
                {
                    "index": i,
                    "name": prop.name,
                    "uuid": str(getattr(prop, "uuid", "")),
                    "total_memory_bytes": prop.total_memory,
                    "capability": [prop.major, prop.minor],
                    "multi_processor_count": prop.multi_processor_count,
                    "fp64_matmul_dtype": str(tc.dtype),
                    "fp64_matmul_max_abs_diff_vs_numpy": float(diff.max()),
                    "fp64_matmul_max_rel_diff_vs_numpy": float(
                        (diff / np.maximum(np.abs(ref), 1e-300)).max()
                    ),
                }
            )
        out["cuda_devices"] = devices
    except Exception as exc:
        out["torch_error"] = repr(exc)
    json.dump(out, sys.stdout, indent=2, default=str)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
