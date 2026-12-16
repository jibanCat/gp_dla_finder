## GPU-native Voigt backend (`voigt_backend="torch"`): implementation and CPU-side evidence; not yet run on an A100

**Status** A torch float64 Voigt backend is implemented on a local branch based on `963b4fd` (one commit, patch attached below). On CPU it reproduces the NumPy backend's profiles to 2e-15 and passes the frozen 11-target replay inside every existing tolerance. It has **not** run on a GPU yet, so there is no speed number in this comment. The frozen `963b4fd` stays the numerical reference; nothing in it changes.

**Why** In both A100 benchmarks above, building absorber profiles one at a time on the host with `scipy.special.wofz` takes about 92% of each worker's time while the GPUs sit at 2–5% utilisation.

### What changed (742 added lines, 16 removed; 10 files)

- **`src/gp_dla_finder/_torch_voigt.py` (new, 318 lines).** Re w(x + iy) in torch float64, the transmission of a batch of absorbers, the 7-tap line-spread convolution, and `prepare_absorber_profiles`, which returns broadened profiles for a batch on the likelihood device.
- **`voigt.py`.** `get_backend("torch")` registers the backend on first request through the existing agreement gate (`_verify_against_numpy`) and records the measured agreement in provenance.
- **`gp/evidence.py`, `multi.py`.** The two scoring loops call the device builder when `config.voigt_backend == "torch"`. With any other backend the code path is the one in `963b4fd`.
- **`config.py`.** `voigt_backend="torch"` requires `likelihood_backend="torch"` and refuses `include_lyman_limit=True`. The backend name already enters the configuration digest.
- **`parity/*.py`.** `--voigt-backend {numpy,torch}`. With the default, the scripts issue exactly the commands of the frozen protocol.
- **`tests/test_torch_voigt.py` (new, 68 tests).**

### Forward model: what is identical, what is approximated

- **Identical by construction:** atomic data, velocity definition, sum over Lyman lines, the exponential, the line-spread kernel and its tap order, and the order of broadening and multiplication for several absorbers (each profile broadened then multiplied in the legacy mode; multiplied then broadened in the joint mode).
- **The one numerical substitution:** torch has no complex error function, so Re w(x + iy) is computed directly. Here y = γ / (√2 σ) ≤ 4.7e-4 for every Lyman line at the model's fixed Doppler width.
  - **|x| < 8:** Taylor series in y about the real axis through y⁶, built from exp(−x²) and the Dawson function (Rybicki's sampling series, step 0.25).
  - **|x| ≥ 8:** the asymptotic continued series in 1/z², 18 terms.
- **Accuracy needed:** relative, not absolute. The optical depth multiplies the profile by up to about 1e9, so an absolute error that looks small in the wing is not.

### Results (CPU only; Perlmutter login node, 2 threads, torch 2.13.0, float64)

| Check | Measured | Gate or tolerance |
|---|---:|---:|
| Re w against 50-digit arithmetic (mpmath), Doppler core | 5.4e-14 relative | none; SciPy on the same points: 2.5e-14 |
| Re w against 50-digit arithmetic, wings | 6.7e-16 relative | none; SciPy on the same points: 1e-14 |
| Re w against SciPy, all 31 Lyman lines | < 6.1e-14 relative | test asserts 5e-13 |
| Registration gate: unbroadened profiles vs NumPy backend | 1.7e-15 absolute | 1e-11 |
| Registration gate: broadened profiles | 2.1e-15 absolute | 1e-11 |
| Registration gate: decrement | 8.9e-16 relative | 1e-9 |
| Batched device builder vs host composition (1, 2, 4 absorbers; both modes) | passes | test asserts 1e-13 absolute |
| One-absorber evidence, 10,000-sample grid, exact mode: Δ log Z | 0.0 | 1e-6 |
| Same run: largest per-sample \|Δ log L\| | 9.1e-13 | 1e-8 |
| Frozen 11-target replay, Torch CPU, batch 256: largest \|Δ log Z\| against gold | 8.0e-12 | 1e-6 |
| Same replay: largest \|Δ posterior\| | 4.2e-13 | 1e-10 |
| Same replay: selection, catalogue or resampling differences | 0 | 0 |

- **Reference for the replay rows:** the stored gold results of the upstream code, the same ones the A100 backend is checked against. The A100 run with NumPy profiles gave 7.8e-12 and 4.2e-13 on the same two rows.
- **The replay's "fixed-work" sub-check does not exercise this backend:** it feeds stored profiles to the likelihood. Its value (7.5e-11) is therefore unchanged and says nothing about Voigt.
- **Tests:** `tests/test_torch_voigt.py` 68 passed, including an end-to-end ladder (FILTER, four absorber models) that must select the same model and candidates as the NumPy backend. The neighbouring modules (Voigt, config, likelihood backend, evidence, multi-absorber, FILTER, parity harness tests) pass unchanged. `ruff check` and `ruff format --check` are clean.

### A pitfall found and fixed

The first version disagreed with NumPy by 3e-13 in the profile, ten times worse than the Faddeeva function alone. Cause: the velocity `wavelength * multiplier − c` cancels strongly near a line centre, and torch evaluates some scalar divisions as a multiplication by the reciprocal, which moved the multiplier by one unit in the last place. The line multipliers are now formed on the host with the reference's own NumPy expression and only then moved to the device. Agreement is 2e-15.

### Reproduce (CPU)

```bash
git checkout 963b4fd && git am torch-voigt.patch       # the patch below
export PYTHONPATH=src:.
python -m pytest tests/test_torch_voigt.py -q
python -m parity.public_desi check --backend torch-cpu --batch-size 256 \
    --voigt-backend torch --out /tmp/parity-torch-voigt
```

### Limitations

- **No GPU evidence yet.** CUDA arithmetic can differ from CPU torch in the last place (fused multiply-add, reduction order). The registration gate and the replay must be repeated on an A100 before any claim about the device. That needs a GPU budget that is not yet approved.
- **No performance number.** The expected gain is large because the profile work moves off the host, but it is unmeasured. Device memory per batch grows (absorbers × batch × pixels float64), so the best batch size and workers per GPU will change.
- **Lyman-limit continuum not implemented.** `Config` refuses the combination. The production configuration does not use it.
- **Torch likelihood only.** The scalar reference path cannot use this backend.
- **A different configuration digest.** Results made with this backend are a different run definition from the qualified one and must be qualified separately; the comparison against NumPy profiles is the acceptance test, not an assumption.
- **Branch not pushed.** The patch below is the complete change.

<details>
<summary>torch-voigt.patch (git format-patch against 963b4fd)</summary>

```diff
From 85e0245c792a4367cee0b7730c374635153f32ca Mon Sep 17 00:00:00 2001
From: jibanCat <23435784+jibanCat@users.noreply.github.com>
Date: Tue, 15 Dec 2026 23:48:52 -0800
Subject: [PATCH] Add a torch Voigt backend that builds absorber profiles on
 the likelihood device

The torch likelihood scores batches on the device, but every absorber profile
was still built one at a time on the host with scipy.special.wofz. On an A100
node that host work is about 92% of each worker's time.

voigt_backend="torch" evaluates the same forward model as the NumPy backend
in torch float64: the same atomic data, velocity definition, line sum,
exponential and line-spread function, in the same order. torch has no complex
error function, so Re w(x + iy) is computed from a Taylor series in the
damping parameter in the Doppler core and the asymptotic series in the wings.
Its relative error is below 6e-14 against 50-digit arithmetic.

The backend is registered through the existing agreement gate on first
request, records its measured agreement in provenance, and enters the
configuration digest by name. It requires the torch likelihood and does not
implement the Lyman-limit continuum; Config refuses both combinations.

The line multipliers are formed on the host with the reference's NumPy
expression. The velocity wavelength * multiplier - c cancels strongly near a
line centre, and torch replaces some scalar divisions by a multiplication with
the reciprocal, which moved profiles by 3e-13. With host multipliers the
profiles agree with the NumPy backend to 2e-15.

The parity scripts take --voigt-backend. The default issues exactly the
commands of the frozen protocol.

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
---
 parity/a100_diagnostics.py        |  11 ++
 parity/a100_grid.py               |  30 ++-
 parity/public_desi.py             |  22 ++-
 parity/public_desi_benchmark.py   |   6 +-
 src/gp_dla_finder/_torch_voigt.py | 318 ++++++++++++++++++++++++++++++
 src/gp_dla_finder/config.py       |  15 +-
 src/gp_dla_finder/gp/evidence.py  |  40 +++-
 src/gp_dla_finder/multi.py        |  14 ++
 src/gp_dla_finder/voigt.py        |  50 ++++-
 tests/test_torch_voigt.py         | 252 +++++++++++++++++++++++
 10 files changed, 742 insertions(+), 16 deletions(-)
 create mode 100644 src/gp_dla_finder/_torch_voigt.py
 create mode 100644 tests/test_torch_voigt.py

diff --git a/parity/a100_diagnostics.py b/parity/a100_diagnostics.py
index cb643bf..f5b12c9 100644
--- a/parity/a100_diagnostics.py
+++ b/parity/a100_diagnostics.py
@@ -51,6 +51,17 @@ def install_worker_timers(out):
     voigt.voigt_absorption = evidence.voigt_absorption = timed(
         voigt.voigt_absorption, "voigt"
     )
+    # The torch Voigt backend builds batches on the device instead of calling
+    # voigt_absorption. Its builder carries the same label. On CUDA that is the
+    # host time spent launching kernels; their device time is in the Nsight trace.
+    torch_voigt = import_module("gp_dla_finder._torch_voigt")
+    prepare = torch_voigt.prepare_absorber_profiles
+
+    @wraps(prepare)
+    def prepare_timed(*args, **kwargs):
+        return timed(prepare(*args, **kwargs), "voigt")
+
+    torch_voigt.prepare_absorber_profiles = prepare_timed
     run = timed(Finder.run, "finder")
     path = out / f"worker-{os.getpid()}.json"
 
diff --git a/parity/a100_grid.py b/parity/a100_grid.py
index acb01f7..ff9e08b 100644
--- a/parity/a100_grid.py
+++ b/parity/a100_grid.py
@@ -28,7 +28,16 @@ def execute(cmd, log, env):
         )
 
 
-def run_cell(root, name, layout, repeats, env, *, profile=False):
+def voigt_option(voigt):
+    """Extra arguments for a non-default Voigt backend.
+
+    The default adds nothing, so a default run issues exactly the commands of
+    the protocol frozen before the option existed.
+    """
+    return [] if voigt == "numpy" else ["--voigt-backend", voigt]
+
+
+def run_cell(root, name, layout, repeats, env, *, voigt="numpy", profile=False):
     workers, batch = layout
     out = root / name
     cmd = [
@@ -46,6 +55,7 @@ def run_cell(root, name, layout, repeats, env, *, profile=False):
         str(repeats),
         "--out",
         str(out),
+        *voigt_option(voigt),
     ]
     if profile:
         trace = root / f"{name}-cuda"
@@ -129,6 +139,12 @@ def main(argv=None):
         help="Repetitions of eight blind targets per point",
     )
     parser.add_argument("--diagnostic-repeats", type=int, default=4)
+    parser.add_argument(
+        "--voigt-backend",
+        choices=("numpy", "torch"),
+        default="numpy",
+        help="Where absorber profiles are built: host NumPy or the A100 (torch)",
+    )
     args = parser.parse_args(argv)
     if (
         os.environ.get("NERSC_HOST") != "perlmutter"
@@ -168,6 +184,7 @@ def main(argv=None):
         ],
         "torch": str(torch.__version__),
         "cuda": torch.version.cuda,
+        "voigt_backend": args.voigt_backend,
         "nsys": subprocess.check_output(["nsys", "--version"], text=True).strip(),
     }
     grid_path = out / "grid.json"
@@ -215,11 +232,14 @@ def main(argv=None):
                 str(batch),
                 "--out",
                 str(out / name),
+                *voigt_option(args.voigt_backend),
             ],
             out / f"{name}.log",
             env,
         )
 
+    # Forwarded to run_cell only when it is not the default; see voigt_option.
+    voigt = {} if args.voigt_backend == "numpy" else {"voigt": args.voigt_backend}
     layouts = list(product(args.workers_per_gpu, args.batch_sizes))
     cells = {
         (w, b): {"workers_per_gpu": w, "batch_size": b, "trials": []}
@@ -234,7 +254,7 @@ def main(argv=None):
             name = f"trial-{trial}-w{workers}-b{batch}"
             try:
                 cells[layout]["trials"].append(
-                    run_cell(out, name, layout, args.repeats, env)
+                    run_cell(out, name, layout, args.repeats, env, **voigt)
                 )
             except (subprocess.SubprocessError, ValueError, RuntimeError) as exc:
                 failures.append({"trial": name, "error": str(exc)})
@@ -261,7 +281,9 @@ def main(argv=None):
     best = winner["workers_per_gpu"], winner["batch_size"]
     progress["fastest_observed"] = {"workers_per_gpu": best[0], "batch_size": best[1]}
     checkpoint()
-    progress["confirmation"] = run_cell(out, "confirmation", best, args.repeats, env)
+    progress["confirmation"] = run_cell(
+        out, "confirmation", best, args.repeats, env, **voigt
+    )
     checkpoint()
     baseline = (
         min(args.workers_per_gpu),
@@ -276,7 +298,7 @@ def main(argv=None):
         name = f"profile-w{workers}-b{batch}"
         try:
             path = run_cell(
-                out, name, layout, args.diagnostic_repeats, env, profile=True
+                out, name, layout, args.diagnostic_repeats, env, profile=True, **voigt
             )
         except Exception as exc:
             failures.append({"diagnostic": name, "error": str(exc)})
diff --git a/parity/public_desi.py b/parity/public_desi.py
index b41767d..aa43700 100644
--- a/parity/public_desi.py
+++ b/parity/public_desi.py
@@ -102,8 +102,17 @@ def read_spectrum(t):
         )
 
 
-def backend_config(config, backend, batch_size):
+def backend_config(config, backend, batch_size, voigt_backend="numpy"):
+    """The frozen science configuration on one likelihood and Voigt backend.
+
+    ``voigt_backend="torch"`` builds the absorber profiles on the likelihood
+    device. It is compared with the same frozen scalar outputs as every other
+    backend, so the report then bounds the likelihood and the Voigt changes
+    together.
+    """
     if backend == "scalar":
+        if voigt_backend != "numpy":
+            raise ValueError("the scalar backend uses the NumPy Voigt backend")
         return config
     if backend == "a100":
         import torch
@@ -114,11 +123,12 @@ def backend_config(config, backend, batch_size):
         likelihood_backend="torch",
         likelihood_device="cuda" if backend == "a100" else "cpu",
         likelihood_batch_size=batch_size,
+        voigt_backend=voigt_backend,
     )
 
 
-def verify(manifest, config, backend, batch_size, out):
-    cfg = backend_config(config, backend, batch_size)
+def verify(manifest, config, backend, batch_size, out, voigt_backend="numpy"):
+    cfg = backend_config(config, backend, batch_size, voigt_backend)
     finder = Finder(cfg)
     out.mkdir(parents=True, exist_ok=True)
     reports = []
@@ -136,6 +146,7 @@ def verify(manifest, config, backend, batch_size, out):
         "reference": manifest["upstream_commit"],
         "manifest_sha256": sha256(FIXTURE / "manifest.json"),
         "backend": backend,
+        "voigt_backend": voigt_backend,
         "config_digest": cfg.digest,
         "provenance": cfg.likelihood_provenance,
         "host": platform.platform(),
@@ -211,6 +222,7 @@ def main():
         "--backend", choices=("scalar", "torch-cpu", "a100"), required=True
     )
     check.add_argument("--batch-size", type=int, default=128)
+    check.add_argument("--voigt-backend", choices=("numpy", "torch"), default="numpy")
     old = sub.add_parser(
         "regenerate", help="Run the pinned old GP on the same public data"
     )
@@ -222,7 +234,9 @@ def main():
     if args.command == "regenerate":
         passed = regenerate(manifest, cfg, args.out, args.workers)
     else:
-        result = verify(manifest, cfg, args.backend, args.batch_size, args.out)
+        result = verify(
+            manifest, cfg, args.backend, args.batch_size, args.out, args.voigt_backend
+        )
         passed = result["passed"]
     print(f"{args.command}: {'PASS' if passed else 'FAIL'} ({args.out})")
     return 0 if passed else 1
diff --git a/parity/public_desi_benchmark.py b/parity/public_desi_benchmark.py
index fa90bf2..9883514 100644
--- a/parity/public_desi_benchmark.py
+++ b/parity/public_desi_benchmark.py
@@ -85,6 +85,7 @@ def main(argv=None):
     )
     parser.add_argument("--repeats", type=int, default=1)
     parser.add_argument("--batch-size", type=int, default=128)
+    parser.add_argument("--voigt-backend", choices=("numpy", "torch"), default="numpy")
     parser.add_argument(
         "--diagnostics",
         action="store_true",
@@ -128,7 +129,9 @@ def main(argv=None):
         parser.error("--workers-per-gpu and --diagnostics require the A100 backend")
     if not 1 <= workers <= len(jobs):
         parser.error("use at least one sightline per worker")
-    config = backend_config(cfg, args.backend, args.batch_size)
+    if args.backend == "scalar" and args.voigt_backend != "numpy":
+        parser.error("the scalar backend uses the NumPy Voigt backend")
+    config = backend_config(cfg, args.backend, args.batch_size, args.voigt_backend)
     args.out.mkdir(parents=True, exist_ok=False)
     expected = {}
     for t in targets:
@@ -202,6 +205,7 @@ def main(argv=None):
         "host": platform.platform(),
         "machine": platform.machine(),
         "backend": args.backend,
+        "voigt_backend": args.voigt_backend,
         "provenance": config.likelihood_provenance,
         "node_count": nodes,
         "workers": workers,
diff --git a/src/gp_dla_finder/_torch_voigt.py b/src/gp_dla_finder/_torch_voigt.py
new file mode 100644
index 0000000..185eed7
--- /dev/null
+++ b/src/gp_dla_finder/_torch_voigt.py
@@ -0,0 +1,318 @@
+"""Batched FP64 Voigt absorption profiles on the likelihood device.
+
+This is the forward model of :class:`gp_dla_finder.voigt.NumpyVoigtBackend`
+evaluated with torch tensors, so a whole batch of absorber profiles can be built
+on the device that scores them instead of one at a time on the host. It changes
+where the profile is computed and how the Faddeeva function is evaluated. It
+changes nothing else: the same atomic data, velocity definition, line sum,
+exponential and line-spread function, in the same order, in float64.
+
+Faddeeva function
+-----------------
+torch has no complex error function, so ``Re w(x + iy)`` is evaluated here. Only
+the real part on a narrow strip above the real axis is needed, because the
+Doppler width is fixed and the damping parameter of every Lyman line is small:
+``y = gamma / (sqrt(2) sigma)`` is 4.7e-4 for Lyman-alpha and smaller for every
+higher line. :func:`faddeeva_real` requires ``0 <= y <= FADDEEVA_MAX_Y`` and uses
+two expansions.
+
+``|x| < FADDEEVA_SWITCH`` (the Doppler core)
+    A Taylor series in ``y`` about the real axis,
+    ``w(x + iy) = sum_k (iy)^k w^(k)(x) / k!``, with
+    ``w(x) = exp(-x^2) + 2i F(x) / sqrt(pi)`` and Dawson's integral ``F``.
+    The derivatives follow from ``w' = -2 z w + 2i / sqrt(pi)``. This is the
+    classical expansion of the Voigt function in powers of the damping
+    parameter (Harris 1948, ApJ 108, 112). ``F`` uses Rybicki's exponentially
+    convergent sampling series (Rybicki 1989, Computers in Physics 3, 85).
+
+``|x| >= FADDEEVA_SWITCH`` (the damping wings)
+    The asymptotic series ``w(z) ~ i / (sqrt(pi) z) sum_k (2k-1)!! / (2 z^2)^k``
+    (Abramowitz & Stegun 7.1.23), summed in complex arithmetic. The real part
+    is a sum of same-signed terms, so it keeps its *relative* accuracy however
+    far into the wing the pixel lies. That is the property the profile needs:
+    the optical depth multiplies ``Re w`` by up to 1e9.
+
+Measured against 40-digit arithmetic for the first three and the last Lyman
+line, the relative error of ``Re w`` is at most 5.4e-14 in the core and 7e-16 in
+the wings. ``scipy.special.wofz`` measures 2.5e-14 and 1e-14 on the same points.
+An absorption profile ``exp(-tau)`` therefore differs from the NumPy backend's
+by far less than :data:`gp_dla_finder.voigt.BACKEND_AGREEMENT_ATOL`, which this
+backend must pass before it is registered, like any other.
+
+Scope
+-----
+The bound-free continuum (``include_lyman_limit``) is not implemented here, and
+:class:`gp_dla_finder.config.Config` refuses that combination.
+"""
+
+from __future__ import annotations
+
+import math
+from collections.abc import Callable
+from typing import TYPE_CHECKING
+
+import numpy as np
+
+from .voigt import (
+    C_CGS,
+    GAMMAS_CGS,
+    LEADING_CONSTANTS,
+    MAX_LYMAN_LINES,
+    PRODUCTION_KERNEL,
+    SIGMA_CGS,
+    TRANSITION_WAVELENGTHS,
+    lsf_kernel,
+)
+
+if TYPE_CHECKING:
+    from .config import Config
+    from .gp.spectrum import PreparedSpectrum
+
+try:
+    import torch
+except ModuleNotFoundError as exc:
+    if exc.name != "torch":
+        raise
+    raise ImportError("The torch Voigt backend requires gp_dla_finder[torch]") from exc
+
+#: ``|x|`` at which the evaluation changes from the Taylor series to the
+#: asymptotic series. At 8 the two errors are balanced: below it the asymptotic
+#: series cannot reach 1e-13 at any order, and above it the Taylor series loses
+#: digits to the cancellation in ``1 - 2 x F(x)``, which grows as ``x^3``.
+FADDEEVA_SWITCH: float = 8.0
+
+#: Largest damping parameter the truncated Taylor series is valid for. The
+#: neglected term is of relative order ``(2 |x| y)^7 / 7!``, below 1e-16 at
+#: ``y = 1e-3``. Every Lyman line at the fixed Doppler width is below 5e-4.
+FADDEEVA_MAX_Y: float = 1e-3
+
+#: Terms of the asymptotic series. At ``|z| = 8`` the 18th term is 1e-18 of the
+#: first and the series is still converging (its smallest term is near k = 64).
+_ASYMPTOTIC_TERMS: int = 18
+
+#: Step of Rybicki's sampling series for Dawson's integral. Its truncation error
+#: is of order ``exp(-(pi / (2 h))^2)``, which is 7e-18 at h = 0.25.
+_DAWSON_STEP: float = 0.25
+
+_SQRT_PI: float = math.sqrt(math.pi)
+
+
+def _dawson(x: torch.Tensor) -> torch.Tensor:
+    """Dawson's integral ``F(x) = exp(-x^2) int_0^x exp(t^2) dt`` for ``|x| < 8``.
+
+    Rybicki's series ``F(x) = sum_{n odd} exp(-(x - n h)^2) / (n sqrt(pi))``.
+    The sum runs over every odd ``n`` whose Gaussian can exceed 1e-18 anywhere
+    in the core, so the node set is fixed and the result is a smooth function
+    of ``x`` with no branch on its value.
+    """
+    reach = FADDEEVA_SWITCH + 6.5  # exp(-6.5^2) = 4e-19
+    last = int(math.ceil(reach / _DAWSON_STEP)) | 1
+    nodes = torch.arange(-last, last + 1, 2, dtype=x.dtype, device=x.device)
+    terms = torch.exp(-((x.unsqueeze(-1) - nodes * _DAWSON_STEP) ** 2)) / nodes
+    return terms.sum(-1) / _SQRT_PI
+
+
+def _core(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
+    """``Re w(x + iy)`` from the Taylor series in ``y``, through ``y^6``.
+
+    With ``w = u + iv`` on the real axis, ``u = exp(-x^2)`` and
+    ``v = 2 F(x) / sqrt(pi)``, the real part of ``(iy)^k w^(k) / k!`` takes
+    ``u^(k)`` for even ``k`` and ``v^(k)`` for odd ``k``, with signs
+    ``+ - - + + - -``. Both families obey ``f_(k+1) = -2 x f_k - 2 k f_(k-1)``;
+    only ``v_1 = 2 / sqrt(pi) - 2 x v_0`` carries the inhomogeneous term.
+    """
+    u_previous, v_previous = torch.exp(-x * x), 2.0 / _SQRT_PI * _dawson(x)
+    u, v = -2.0 * x * u_previous, 2.0 / _SQRT_PI - 2.0 * x * v_previous
+    total = u_previous - y * v
+    power = y
+    for k, coefficient in enumerate((-1 / 2, 1 / 6, 1 / 24, -1 / 120, -1 / 720), 1):
+        u, u_previous = -2.0 * x * u - 2.0 * k * u_previous, u
+        v, v_previous = -2.0 * x * v - 2.0 * k * v_previous, v
+        power = power * y
+        total = total + coefficient * power * (v if k % 2 == 0 else u)
+    return total
+
+
+def _wing(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
+    """``Re w(x + iy)`` from the asymptotic series, by Horner's rule in ``1/z^2``."""
+    inverse = torch.complex(x, y).reciprocal()
+    inverse_squared = inverse * inverse
+    coefficients = [1.0]
+    for k in range(1, _ASYMPTOTIC_TERMS + 1):
+        coefficients.append(coefficients[-1] * (2 * k - 1) / 2)
+    series = torch.full_like(inverse, coefficients[-1])
+    for coefficient in coefficients[-2::-1]:
+        series = series.mul_(inverse_squared).add_(coefficient)
+    # Re(i q s / sqrt(pi)) = -Im(q s) / sqrt(pi)
+    return -(inverse * series).imag / _SQRT_PI
+
+
+def faddeeva_real(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
+    """Real part of the Faddeeva function, ``Re w(x + iy)``, in float64.
+
+    Parameters
+    ----------
+    x
+        Real part of the argument; any finite value.
+    y
+        Imaginary part, broadcastable to ``x``. Must lie in
+        ``[0, FADDEEVA_MAX_Y]``; the caller is responsible, because checking a
+        device tensor would force a synchronisation on every batch.
+
+    Returns
+    -------
+    torch.Tensor
+        ``Re w`` with the shape of ``x``. Relative error at most ~6e-14.
+    """
+    y = y.expand_as(x)
+    result = _wing(x, y)
+    core = x.abs() < FADDEEVA_SWITCH
+    # A few pixels per line lie in the Doppler core, so the costlier series is
+    # evaluated on that subset only.
+    result[core] = _core(x[core], y[core])
+    return result
+
+
+def _transmission(
+    wavelengths: torch.Tensor,
+    nhi: np.ndarray,
+    z_abs: np.ndarray,
+    num_lines: int,
+) -> torch.Tensor:
+    """Un-broadened ``exp(-tau)``: one row per absorber, one column per pixel.
+
+    ``nhi`` (linear, cm^-2) and ``z_abs`` are host vectors with one entry per
+    absorber; ``wavelengths`` are observed-frame angstroms on the target device.
+
+    The operations and their order are those of
+    :meth:`gp_dla_finder.voigt.NumpyVoigtBackend.absorption`. The velocity
+    ``wavelength * multiplier - c`` cancels to a few parts in 1e5 near a line
+    centre, so one unit in the last place of the multiplier moves the profile by
+    up to ~1e-12. The multipliers are therefore formed on the host with exactly
+    the reference's NumPy expression, and divisions by Python scalars are
+    avoided on the device, where torch may replace them by a multiplication
+    with the reciprocal.
+    """
+    if not 1 <= num_lines <= MAX_LYMAN_LINES:
+        raise ValueError(
+            f"num_lines must be in [1, {MAX_LYMAN_LINES}], got {num_lines}"
+        )
+
+    def on_device(array):
+        return torch.as_tensor(
+            np.array(array, dtype=np.float64), device=wavelengths.device
+        )
+
+    z_abs = np.asarray(z_abs, dtype=np.float64)
+    multipliers = on_device(
+        C_CGS / (TRANSITION_WAVELENGTHS[:num_lines] * (1 + z_abs[:, None])) / 1e8
+    )
+    # (absorber, line, pixel)
+    velocity = wavelengths * multipliers.unsqueeze(-1) - C_CGS
+    # NumPy divides the complex argument (velocity + i gamma) by the real width
+    # sqrt(2) sigma by multiplying both parts by its reciprocal. Do the same,
+    # so the Faddeeva arguments are bit-for-bit those of the NumPy backend.
+    scale = 1.0 / (math.sqrt(2) * SIGMA_CGS)
+    damping = on_device(GAMMAS_CGS[:num_lines] * scale).view(1, num_lines, 1)
+    norm = on_device(math.sqrt(2 * math.pi) * SIGMA_CGS)
+    voigt = faddeeva_real(velocity * scale, damping) / norm
+    total = -on_device(LEADING_CONSTANTS[:num_lines]).view(1, num_lines, 1) * voigt
+    return torch.exp(on_device(nhi).unsqueeze(-1) * total.sum(dim=1))
+
+
+def _broaden(transmission: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
+    """Correlate each row with the LSF, keeping fully overlapped pixels.
+
+    A fixed-order sum over the taps, like the reference C loop. The kernels are
+    symmetric, so this equals the ``np.convolve(..., "valid")`` of the NumPy
+    backend up to the order of seven additions.
+    """
+    width = transmission.shape[-1] - len(kernel) + 1
+    broadened = kernel[0] * transmission[..., :width]
+    for tap in range(1, len(kernel)):
+        broadened = broadened + kernel[tap] * transmission[..., tap : tap + width]
+    return broadened
+
+
+class TorchVoigtBackend:
+    """The NumPy backend's forward model with a torch Faddeeva function.
+
+    :meth:`absorption` is the per-profile interface every backend has; it runs on
+    the host and exists for the agreement gate and for callers that want one
+    profile. Inference uses :func:`prepare_absorber_profiles`, which builds
+    whole batches on the likelihood device.
+    """
+
+    name = "torch"
+
+    def absorption(
+        self,
+        wavelengths: np.ndarray,
+        nhi: float,
+        z_dla: float,
+        num_lines: int = 3,
+        kernel: str = PRODUCTION_KERNEL,
+        broadening: bool = True,
+    ) -> np.ndarray:
+        with torch.inference_mode():
+            profile = _transmission(
+                torch.as_tensor(np.array(wavelengths, dtype=np.float64)),
+                np.array([nhi], dtype=np.float64),
+                np.array([z_dla], dtype=np.float64),
+                num_lines,
+            )
+            if broadening:
+                taps = torch.as_tensor(np.array(lsf_kernel(kernel)))
+                profile = _broaden(profile, taps)
+        return profile[0].numpy()
+
+
+def prepare_absorber_profiles(
+    prepared: PreparedSpectrum, config: Config, *, joint: bool = False
+) -> Callable[[np.ndarray, np.ndarray], torch.Tensor]:
+    """Return a builder of likelihood-pixel transmissions for one spectrum.
+
+    The builder takes redshifts and linear column densities of shape
+    ``(absorbers, batch)`` and returns a ``(batch, pixels)`` float64 tensor on
+    ``config.likelihood_device``: the product of the absorbers' transmissions,
+    broadened by the LSF and reduced to the unmasked pixels of the search
+    window. It is the batched form of ``gp.evidence._absorber_profile`` and of
+    the composition in ``multi.multi_absorber_rungs``.
+
+    ``joint`` selects one LSF convolution of the product. The default convolves
+    each absorber separately and then multiplies, which is the historical
+    multi-absorber forward model. The two agree for a single absorber.
+    """
+    device = config.likelihood_device
+    if device == "cuda" and not torch.cuda.is_available():
+        raise RuntimeError("The requested torch CUDA Voigt device is unavailable")
+
+    def on_device(array, dtype=torch.float64):
+        return torch.as_tensor(np.array(array), dtype=dtype, device=device)
+
+    # Shared by every profile of the spectrum.
+    wavelengths = on_device(
+        prepared.padded_wavelength if config.broadening else prepared.window_wavelength
+    )
+    kept = on_device(np.flatnonzero(prepared.mask_in_window), torch.int64)
+    kernel = on_device(lsf_kernel(config.lsf_kernel)) if config.broadening else None
+    num_lines = config.num_lines
+
+    @torch.inference_mode()
+    def profiles(redshifts: np.ndarray, nhis: np.ndarray) -> torch.Tensor:
+        absorbers, batch = np.shape(redshifts)
+        components = _transmission(
+            wavelengths, np.ravel(nhis), np.ravel(redshifts), num_lines
+        )
+        if kernel is not None and not joint:
+            components = _broaden(components, kernel)
+        components = components.view(absorbers, batch, -1)
+        # Multiply in absorber order, as the scalar composition does.
+        total = components[0]
+        for component in components[1:]:
+            total = total * component
+        if kernel is not None and joint:
+            total = _broaden(total, kernel)
+        return total.index_select(1, kept)
+
+    return profiles
diff --git a/src/gp_dla_finder/config.py b/src/gp_dla_finder/config.py
index e8c5774..30daff1 100644
--- a/src/gp_dla_finder/config.py
+++ b/src/gp_dla_finder/config.py
@@ -168,7 +168,9 @@ class Config:
     #: Voigt backend name. ``"numpy"`` is the official backend and is always
     #: available; ``"libcerf"`` exists only where the optional compiled extension
     #: was built, and reproduces the Faddeeva implementation behind the deployed
-    #: catalogues. Naming a backend that was not built raises at construction
+    #: catalogues. ``"torch"`` builds the same profiles in batches on the
+    #: likelihood device; it needs the torch extra and ``likelihood_backend=
+    #: "torch"``. Naming a backend that was not built raises at construction
     #: time rather than silently falling back to a different forward model.
     voigt_backend: str = "numpy"
     #: Named line-spread function; see :mod:`gp_dla_finder.voigt`.
@@ -334,6 +336,17 @@ class Config:
             raise ValueError(f"unknown tau_eb_objective {self.tau_eb_objective!r}")
         lsf_kernel(self.lsf_kernel)  # raises on an unknown kernel
         get_backend(self.voigt_backend)  # raises on an unknown/unbuilt backend
+        if self.voigt_backend == "torch":
+            # The torch Voigt backend builds profiles on the likelihood device
+            # for the torch likelihood to score; it has no scalar consumer.
+            if self.likelihood_backend != "torch":
+                raise ValueError(
+                    "voigt_backend='torch' requires likelihood_backend='torch'"
+                )
+            if self.include_lyman_limit:
+                raise ValueError(
+                    "voigt_backend='torch' does not implement include_lyman_limit"
+                )
         compatibility_profile(self.compatibility)  # raises on an unknown profile
         if self.quality_policy is not None:
             quality_policy(self.quality_policy)  # raises on an unknown policy
diff --git a/src/gp_dla_finder/gp/evidence.py b/src/gp_dla_finder/gp/evidence.py
index ee69b57..6da473a 100644
--- a/src/gp_dla_finder/gp/evidence.py
+++ b/src/gp_dla_finder/gp/evidence.py
@@ -239,8 +239,17 @@ def coarse_scan_size(config: Config) -> int:
     )
 
 
-def _score_profiles(prepared, assembled, config, indices, profile_at, scores, shift):
-    """Fill only the requested positions. The caller owns sampling and normalization."""
+def _score_profiles(
+    prepared, assembled, config, indices, profile_at, scores, shift, *, profiles_at=None
+):
+    """Fill only the requested positions. The caller owns sampling and normalization.
+
+    ``profile_at(i)`` returns the transmission of sample ``i`` on the host.
+    ``profiles_at(batch)``, when given, returns the transmissions of a whole
+    batch of sample indices as a ``(batch, pixels)`` tensor already on the
+    likelihood device (the torch Voigt backend); the torch likelihood then
+    scores it without a host round trip.
+    """
     if config.likelihood_backend == "torch" and len(indices):
         from ._torch_likelihood import prepare_profile_likelihood
 
@@ -250,7 +259,10 @@ def _score_profiles(prepared, assembled, config, indices, profile_at, scores, sh
         size = config.likelihood_batch_size
         for start in range(0, len(indices), size):
             batch = np.asarray(indices[start : start + size], dtype=np.intp)
-            profiles = np.stack([profile_at(i) for i in batch])
+            if profiles_at is None:
+                profiles = np.stack([profile_at(i) for i in batch])
+            else:
+                profiles = profiles_at(batch)
             scores[batch] = score(profiles) - shift
         return
 
@@ -280,7 +292,27 @@ def _score_one_absorber_samples(
     def profile_at(i):
         return _absorber_profile(prepared, config, redshifts[i], grid.nhi_samples[i])
 
-    _score_profiles(prepared, assembled, config, indices, profile_at, scores, shift)
+    if config.voigt_backend != "torch":
+        _score_profiles(prepared, assembled, config, indices, profile_at, scores, shift)
+        return
+
+    from .._torch_voigt import prepare_absorber_profiles
+
+    build = prepare_absorber_profiles(prepared, config)
+
+    def profiles_at(batch):
+        return build(redshifts[batch][None], grid.nhi_samples[batch][None])
+
+    _score_profiles(
+        prepared,
+        assembled,
+        config,
+        indices,
+        profile_at,
+        scores,
+        shift,
+        profiles_at=profiles_at,
+    )
 
 
 def one_absorber_log_evidence(
diff --git a/src/gp_dla_finder/multi.py b/src/gp_dla_finder/multi.py
index c578375..3856383 100644
--- a/src/gp_dla_finder/multi.py
+++ b/src/gp_dla_finder/multi.py
@@ -545,6 +545,14 @@ def multi_absorber_rungs(
             include_lyman_limit=config.include_lyman_limit,
         )
 
+    # The torch Voigt backend builds each batch of composed profiles on the
+    # likelihood device, from the same grid samples and in the same order.
+    build = None
+    if config.voigt_backend == "torch":
+        from ._torch_voigt import prepare_absorber_profiles
+
+        build = prepare_absorber_profiles(prepared, config, joint=joint)
+
     scores = np.asarray(one_absorber_samples)
     indices = np.arange(n)[None, :]
     log_norm = np.log(n) if config.compatibility_profile.log_norm_round_trip else 0.0
@@ -570,6 +578,9 @@ def multi_absorber_rungs(
                 (component(j) for j in tuples[:, i]), joint_kernel=kernel
             )[prepared.mask_in_window]
 
+        def profiles_at(batch, tuples=indices):
+            return build(zs[tuples[:, batch]], nhis[tuples[:, batch]])
+
         _score_profiles(
             prepared,
             assembled,
@@ -578,6 +589,9 @@ def multi_absorber_rungs(
             profile_at,
             scores,
             log_norm,
+            # Passed only when set: callers and harnesses that wrap the scorer
+            # with the historical seven arguments keep working unchanged.
+            **({} if build is None else {"profiles_at": profiles_at}),
         )
         evidence = combine_log_evidences(
             scores,
diff --git a/src/gp_dla_finder/voigt.py b/src/gp_dla_finder/voigt.py
index 6a33d97..20936ce 100644
--- a/src/gp_dla_finder/voigt.py
+++ b/src/gp_dla_finder/voigt.py
@@ -19,6 +19,12 @@ The numerics live behind :class:`VoigtBackend`. Two backends exist:
 ``numpy``
     :class:`NumpyVoigtBackend`, using ``scipy.special.wofz``. Always present, and
     the official v0.1 backend.
+``torch``
+    :class:`gp_dla_finder._torch_voigt.TorchVoigtBackend`, the same forward model
+    with the Faddeeva function evaluated in torch float64, so that batches of
+    profiles are built on the likelihood device. Present only where the optional
+    ``torch`` extra is installed, registered on first request, and for **speed**:
+    it is an accelerator for the torch likelihood backend.
 ``libcerf``
     :class:`LibcerfVoigtBackend`, a compiled extension using libcerf's Faddeeva
     function. Present only where the optional extension was built. It exists for
@@ -29,7 +35,7 @@ The numerics live behind :class:`VoigtBackend`. Two backends exist:
     NumPy's ``wofz`` ufunc is already a tight C loop).
 
 Backend selection is explicit. Requesting a backend that was not built raises
-an error. A compiled
+an error. A compiled or torch
 backend that disagrees with the NumPy backend beyond
 :data:`BACKEND_AGREEMENT_ATOL` is not registered at all.
 
@@ -832,11 +838,44 @@ def _register_compiled_backends() -> None:
 _register_compiled_backends()
 
 
+def _register_torch_backend() -> None:
+    """Register the torch backend on first request, if torch is installed.
+
+    Importing torch at package import would cost every user seconds and make an
+    optional dependency mandatory, so this runs from :func:`get_backend` instead
+    of at import. The backend passes through :func:`_verify_against_numpy` like a
+    compiled one, and a failure is recorded in :func:`backend_rejections`.
+
+    Raises
+    ------
+    ImportError
+        If torch is not installed. That is "not built", not "built and refused",
+        so it is not recorded as a rejection.
+    """
+    from ._torch_voigt import TorchVoigtBackend
+
+    backend = TorchVoigtBackend()
+    try:
+        measured = _verify_against_numpy(backend)
+    except BackendRejected as exc:
+        _BACKEND_REJECTIONS[backend.name] = str(exc)
+        return
+
+    _BACKENDS[backend.name] = backend
+    _BACKEND_PROVENANCE[backend.name] = {
+        "backend": backend.name,
+        "faddeeva_source": "gp_dla_finder._torch_voigt.faddeeva_real",
+        "compiled": False,
+        **measured,
+    }
+
+
 def available_backends() -> tuple[str, ...]:
     """Names of Voigt backends available in this installation.
 
     Always contains ``"numpy"``. Contains ``"libcerf"`` only where the optional
-    compiled extension was built and passed its agreement check at import.
+    compiled extension was built and passed its agreement check at import, and
+    ``"torch"`` only once it has been requested through :func:`get_backend`.
     """
     return tuple(sorted(_BACKENDS))
 
@@ -860,6 +899,13 @@ def get_backend(name: str = "numpy") -> VoigtBackend:
         compiled backend that is requested but unavailable raises here rather
         than falling back, so a run never silently changes forward model.
     """
+    if name == "torch" and name not in _BACKENDS and name not in _BACKEND_REJECTIONS:
+        try:
+            _register_torch_backend()
+        except ImportError as exc:
+            raise ValueError(
+                f"unknown or unavailable Voigt backend {name!r}: {exc}"
+            ) from exc
     try:
         return _BACKENDS[name]
     except KeyError:
diff --git a/tests/test_torch_voigt.py b/tests/test_torch_voigt.py
new file mode 100644
index 0000000..60b6ada
--- /dev/null
+++ b/tests/test_torch_voigt.py
@@ -0,0 +1,252 @@
+"""The torch Voigt backend: its Faddeeva function, its gate, and its batches.
+
+Three claims are tested, in increasing distance from the arithmetic:
+
+* :func:`gp_dla_finder._torch_voigt.faddeeva_real` computes ``Re w(x + iy)`` to
+  about 1e-13 relative, against 50-digit values and against SciPy, on both
+  sides of the point where its two expansions meet;
+* the backend is registered through the same agreement gate as a compiled
+  backend, and its profiles sit far inside that gate;
+* the batched profiles inference uses equal the host composition they replace,
+  and the evidence ladder built from them agrees with the NumPy backend.
+
+Set ``GPDLA_TEST_DEVICE=cuda`` to run the device-side tests on a GPU.
+"""
+
+from __future__ import annotations
+
+import os
+
+import numpy as np
+import pytest
+from scipy.special import wofz
+
+torch = pytest.importorskip("torch")
+
+from gp_dla_finder import voigt as V  # noqa: E402
+from gp_dla_finder._torch_voigt import (  # noqa: E402
+    FADDEEVA_MAX_Y,
+    FADDEEVA_SWITCH,
+    faddeeva_real,
+    prepare_absorber_profiles,
+)
+from gp_dla_finder.config import Config  # noqa: E402
+
+DEVICE = os.environ.get("GPDLA_TEST_DEVICE", "cpu")
+
+#: Damping parameters ``gamma / (sqrt(2) sigma)`` of the first and last Lyman
+#: line, and the largest value the series is specified for.
+Y_LYMAN_ALPHA = 0.000471703688149437
+Y_LYMAN_31 = 7.21813894177081e-08
+
+#: ``(x, y, Re w(x + iy))`` from ``exp(-z^2) erfc(-iz)`` in 50-digit arithmetic
+#: (mpmath), printed to 20 digits. The points straddle the switch at |x| = 8.
+FIFTY_DIGIT_VALUES = [
+    (0.0, Y_LYMAN_ALPHA, 0.99946796181069067612),
+    (0.3, Y_LYMAN_ALPHA, 0.9134893515758060633),
+    (1.0, Y_LYMAN_ALPHA, 0.36791989580264488264),
+    (2.5, Y_LYMAN_ALPHA, 0.0019918819735317159288),
+    (4.0, Y_LYMAN_ALPHA, 0.000018626692540089804409),
+    (6.0, Y_LYMAN_ALPHA, 7.7243084715818939832e-6),
+    (7.5, Y_LYMAN_ALPHA, 4.863358186091337864e-6),
+    (7.999999, Y_LYMAN_ALPHA, 4.2597782209687681002e-6),
+    (8.0, Y_LYMAN_ALPHA, 4.2597771295832271514e-6),
+    (8.000001, Y_LYMAN_ALPHA, 4.2597760381981102288e-6),
+    (12.0, Y_LYMAN_ALPHA, 1.8677210678153993385e-6),
+    (60.0, Y_LYMAN_ALPHA, 7.3955908907452828329e-8),
+    (4000.0, Y_LYMAN_ALPHA, 1.6633145770293004007e-11),
+    (-3.0, Y_LYMAN_ALPHA, 0.00016046861084701613309),
+    (0.0, Y_LYMAN_31, 0.9999999185520291392),
+    (1.0, Y_LYMAN_31, 0.36787944737443794054),
+    (4.0, Y_LYMAN_31, 1.1536826192425379351e-7),
+    (6.0, Y_LYMAN_31, 1.1819950638712802317e-9),
+    (7.999999, Y_LYMAN_31, 6.5184292482326161159e-10),
+    (8.000001, Y_LYMAN_31, 6.5184259080971877826e-10),
+    (4000.0, Y_LYMAN_31, 2.5452494908343519719e-15),
+    (0.0, FADDEEVA_MAX_Y, 0.9988726200811514086),
+    (4.0, FADDEEVA_MAX_Y, 0.000039362080505906571918),
+    (7.999999, FADDEEVA_MAX_Y, 9.0306229804131342001e-6),
+    (8.000001, FADDEEVA_MAX_Y, 9.0306183529941516104e-6),
+    (4000.0, FADDEEVA_MAX_Y, 3.5261852277531422433e-11),
+]
+
+GRID = [(z, n) for z in (2.0, 2.6, 3.4) for n in (17.2, 19.0, 20.3, 22.0, 23.0)]
+PROBE = np.linspace(3600.0, 6000.0, 512)
+
+
+def _faddeeva(x, y):
+    x = torch.as_tensor(np.atleast_1d(x), dtype=torch.float64, device=DEVICE)
+    return faddeeva_real(x, torch.tensor(y, dtype=torch.float64, device=DEVICE)).cpu()
+
+
+# --------------------------------------------------------------------------
+# The Faddeeva function
+# --------------------------------------------------------------------------
+
+
+@pytest.mark.parametrize(("x", "y", "expected"), FIFTY_DIGIT_VALUES)
+def test_faddeeva_real_matches_fifty_digit_arithmetic(x, y, expected):
+    """Relative, not absolute: the optical depth multiplies ``Re w`` by ~1e9."""
+    assert float(_faddeeva(x, y)[0]) == pytest.approx(expected, rel=2e-13, abs=0)
+
+
+def test_faddeeva_real_matches_scipy_for_every_lyman_line():
+    """Dense in the core, across the switch, and out to the far damping wings."""
+    x = np.concatenate(
+        [
+            np.linspace(-12.0, 12.0, 20_001),
+            FADDEEVA_SWITCH + np.linspace(-1e-9, 1e-9, 21),
+            np.logspace(1.0, 4.5, 2_001),
+        ]
+    )
+    worst = 0.0
+    for gamma in V.GAMMAS_CGS:
+        y = float(gamma / (np.sqrt(2) * V.SIGMA_CGS))
+        assert 0 < y <= FADDEEVA_MAX_Y
+        expected = wofz(x + 1j * y).real
+        worst = max(
+            worst, float(np.max(np.abs(_faddeeva(x, y).numpy() / expected - 1)))
+        )
+    # Measured 6e-14 on Linux/x86-64. SciPy itself is good to ~3e-14 here.
+    assert worst < 5e-13, f"largest relative difference from SciPy: {worst:.2e}"
+
+
+def test_faddeeva_real_is_even_in_x_to_round_off():
+    """Neither expansion takes ``|x|``; the symmetry is a property of the series."""
+    x = np.array([0.5, 3.0, 7.9, 8.1, 500.0])
+    np.testing.assert_allclose(
+        _faddeeva(x, Y_LYMAN_ALPHA).numpy(),
+        _faddeeva(-x, Y_LYMAN_ALPHA).numpy(),
+        rtol=1e-13,
+        atol=0,
+    )
+
+
+# --------------------------------------------------------------------------
+# Registration and profile agreement
+# --------------------------------------------------------------------------
+
+
+def test_the_backend_registers_through_the_agreement_gate():
+    backend = V.get_backend("torch")
+    assert backend.name == "torch"
+    assert "torch" in V.available_backends()
+    record = dict(V.backend_provenance("torch"))
+    assert record["faddeeva_source"] == "gp_dla_finder._torch_voigt.faddeeva_real"
+    assert record["compiled"] is False
+    assert record["max_absolute_difference_from_numpy"] <= V.BACKEND_AGREEMENT_ATOL
+    assert record["max_absolute_difference_broadened"] <= V.BACKEND_AGREEMENT_ATOL
+    assert record["max_relative_decrement_difference"] <= V.BACKEND_DECREMENT_RTOL
+
+
+@pytest.mark.parametrize(("z_dla", "log_nhi"), GRID)
+@pytest.mark.parametrize("broadening", [False, True])
+def test_profiles_sit_far_inside_the_agreement_gate(z_dla, log_nhi, broadening):
+    """Measured 2e-15; the gate is 1e-11.
+
+    The margin matters. The velocity ``wavelength * multiplier - c`` amplifies
+    one unit in the last place of the multiplier to ~1e-12 in the profile, which
+    is what a device-side division by a Python scalar produced before the
+    multipliers were formed on the host. This bound would catch its return.
+    """
+    arguments = (PROBE, 10.0**log_nhi, z_dla, 3, V.PRODUCTION_KERNEL, broadening)
+    difference = np.abs(
+        V.get_backend("torch").absorption(*arguments)
+        - V.get_backend("numpy").absorption(*arguments)
+    )
+    assert difference.max() < 1e-13
+
+
+# --------------------------------------------------------------------------
+# Batched profiles and the configuration that selects them
+# --------------------------------------------------------------------------
+
+
+def _torch_config(**overrides):
+    settings = {
+        "likelihood_backend": "torch",
+        "likelihood_device": DEVICE,
+        "voigt_backend": "torch",
+    }
+    return Config.desi_y3_fast(**{**settings, **overrides})
+
+
+@pytest.mark.parametrize("joint", [False, True])
+@pytest.mark.parametrize("absorbers", [1, 2, 4])
+def test_batched_profiles_equal_the_host_composition(joint, absorbers):
+    """One call builds what ``multi_absorber_transmission`` builds row by row."""
+    from gp_dla_finder import load_model
+    from gp_dla_finder.gp.spectrum import prepare_spectrum
+    from synthetic import make_spectrum
+
+    config = _torch_config()
+    prepared = prepare_spectrum(make_spectrum(), load_model(), config)
+    rng = np.random.default_rng(5)
+    redshifts = rng.uniform(2.05, 2.55, (absorbers, 9))
+    nhis = 10.0 ** rng.uniform(17.2, 22.5, (absorbers, 9))
+
+    actual = prepare_absorber_profiles(prepared, config, joint=joint)(redshifts, nhis)
+    assert actual.dtype == torch.float64 and actual.device.type == DEVICE
+    expected = np.stack(
+        [
+            V.multi_absorber_transmission(
+                prepared.padded_wavelength,
+                nhis[:, i],
+                redshifts[:, i],
+                config.num_lines,
+                kernel=config.lsf_kernel,
+                convolution="joint" if joint else "legacy",
+            )[prepared.mask_in_window]
+            for i in range(redshifts.shape[1])
+        ]
+    )
+    np.testing.assert_allclose(actual.cpu().numpy(), expected, atol=1e-13, rtol=0)
+
+
+def test_the_configuration_refuses_what_the_backend_does_not_do():
+    with pytest.raises(ValueError, match="requires likelihood_backend='torch'"):
+        Config.desi_y3_fast(voigt_backend="torch")
+    with pytest.raises(ValueError, match="does not implement include_lyman_limit"):
+        _torch_config(include_lyman_limit=True)
+
+
+def test_the_backend_name_enters_the_configuration_identity():
+    """A catalogue records which forward-model implementation produced it."""
+    host = _torch_config(voigt_backend="numpy")
+    assert _torch_config().digest != host.digest
+    assert _torch_config().normalized()["voigt_backend"] == "torch"
+
+
+@pytest.mark.slow
+def test_the_evidence_ladder_agrees_with_the_numpy_backend():
+    """Through FILTER and M4: same decisions, evidences equal to round-off.
+
+    Both runs use the torch likelihood, so the Voigt backend is the only
+    difference between them.
+    """
+    from gp_dla_finder.finder import Finder
+    from synthetic import CORPUS, build
+
+    (case,) = (c for c in CORPUS if c.name == "two-separated-dlas")
+    results = {}
+    for backend in ("numpy", "torch"):
+        config = _torch_config(
+            voigt_backend=backend,
+            filter_low_likelihood=True,
+            experimental_multi_absorber=True,
+            max_absorbers=4,
+        )
+        results[backend] = Finder(config).run(build(case), targetid=1)
+
+    host, device = (results[name].ladder for name in ("numpy", "torch"))
+    assert device.selected_model == host.selected_model
+    np.testing.assert_allclose(
+        device.log_evidences, host.log_evidences, atol=1e-9, rtol=0, equal_nan=True
+    )
+    assert [
+        (c.model, c.grid_z_abs, c.grid_log_nhi)
+        for c in results["torch"].absorber_candidates
+    ] == [
+        (c.model, c.grid_z_abs, c.grid_log_nhi)
+        for c in results["numpy"].absorber_candidates
+    ]
-- 
2.51.0

```

</details>
