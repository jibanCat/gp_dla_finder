"""The high-level entry point: give it a spectrum and get a typed Result back.

The finder runs a
:class:`~gp_dla_finder.gp.spectrum.Spectrum` through the quality policy, evidence
calculation, and absorber prior, then returns a typed result that the catalog
writer can consume.

It covers:

* the **null versus one-absorber** comparison, in exact or FILTER mode;
* all four statuses — ``completed``, ``insufficient_data``, ``quality_rejected``
  and ``failed`` — as *results*, not exceptions;
* the legacy probability fields, computed as the reference defines them rather
  than derived from one another;
* full provenance: preset, model, prior, grid, backend, compatibility profile,
  quality policy, evidence mode and the per-spectrum evaluated-sample count.

With two to four absorbers and ``experimental_multi_absorber=True``, the Finder
evaluates a full-grid or adaptive FILTER ladder. The FILTER path applies the
configured DESI early-stopping rule. The structured output records every model
and flags the models with finite evidence. The winning components share a
catalogue TARGETID. Their redshifts and column densities are the best evaluated
grid tuple. See :mod:`gp_dla_finder.multi`.

Per-spectrum empirical-Bayes mean-flux fitting **is** implemented -- see
:mod:`gp_dla_finder.mean_flux`.

Unavailable quantities remain absent from the result as NaN or an empty list.
They are not replaced with values that could be read as measurements.
"""

from __future__ import annotations

import hashlib
import re
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from math import isfinite
from numbers import Real
from types import MappingProxyType

import numpy as np

from . import __version__
from ._immutable import deep_freeze
from .catalogue import (
    DESI_FILTER_RMS,
    AbsorberRow,
    Catalogue,
    ModelRow,
    SpectrumRow,
    reference_dlaid,
)
from .config import Config
from .errors import NumericalError, SpectrumError
from .gp.evidence import (
    absorber_search_window,
    assemble_model,
    coarse_scan_size,
    null_log_evidence,
    one_absorber_log_evidence,
)
from .gp.spectrum import InsufficientData, PreparedSpectrum, Spectrum, prepare_spectrum
from .lls import HI_THRESHOLD_CM2, LLS_EDGE_ANGSTROM, LLS_PROFILE
from .mean_flux import MeanFluxFit, fit_tau_0
from .model import GPModel, load_model
from .multi import (
    RNG_ALGORITHM,
    ModelLadder,
    desi_local_rms,
    fit_multi_absorber_ladder,
)
from .performance import warn_once_about_blas_threads
from .prior import AbsorberPrior, load_prior
from .samples import AbsorberSampleGrid, canonical_array_digest, load_sample_grid
from .voigt import backend_provenance

_DESI_ADAPTIVE_FILTER = "desi_adaptive_filter"

__all__ = [
    "AbsorberCandidate",
    "ExperimentalFeatureNotEnabled",
    "MultiAbsorberNotRepresentable",
    "SampleGridMismatch",
    "Finder",
    "Result",
    "results_to_catalogue",
    "screening_score",
]


def _input_digest(*arrays) -> str:
    """Combine fixed-length digests in field order for refinement matching."""
    digests = "".join(canonical_array_digest(array) for array in arrays)
    return hashlib.sha256(digests.encode("ascii")).hexdigest()


def _desi_band_snr(spectrum: Spectrum, low: float, high: float) -> float:
    """Mean flux times sqrt(ivar) in the writer's inclusive rest-frame band."""
    rest = spectrum.rest_wavelength
    use = (rest >= low) & (rest <= high) & (spectrum.ivar > 0)
    if not use.any():
        return float("nan")
    return float(np.mean(spectrum.flux[use] * np.sqrt(spectrum.ivar[use])))


@dataclass(frozen=True)
class AbsorberCandidate:
    """One absorber candidate: an evaluated grid point, not a detection.

    A one-absorber comparison records its best evaluated grid point, including
    spectra whose absorber posterior is small. A multi-absorber FILTER ladder
    records the components of the winning model. A winning null has none.

    In other words, ``len(result.absorber_candidates) == 1`` means "the
    search ran", not "a DLA was found". Whether a candidate is a detection is a
    policy question answered by
    :meth:`Result.detected` at an explicit threshold, and applied at the
    catalogue boundary -- never silently inside the scientific result.

    ``grid_z_abs`` and ``grid_log_nhi`` are the **best evaluated grid point**.
    They provide a usable preliminary location, but they are not a validated MAP
    estimate. The field names keep ``grid`` explicit so their status is clear.
    """

    grid_z_abs: float
    grid_log_nhi: float
    #: Absorber count of the model that produced this candidate (1–4).
    #: An M0 result can retain the best M1 candidate for diagnostics.
    model: int = 1
    #: DESI reference FILTER local M1 widths when selected, otherwise NaN.
    z_abs_err: float = float("nan")
    log_nhi_err: float = float("nan")
    #: Geometry of usable likelihood pixels around this component’s Lyman edge.
    lls_edge_coverage: str | None = None


@dataclass(frozen=True)
class Result:
    """The inference record for one spectrum, including an incomplete run.

    Immutable, and immutable *through* its containers. The dataclass is frozen,
    the candidate list becomes a tuple, and provenance is recursively frozen:
    nested mappings become read-only proxies, nested sequences become tuples, and
    arrays are copied and marked non-writable. Mutating whatever the caller
    passed in cannot reach the result afterwards.

    This keeps the provenance tied to the run that produced it, even if the
    caller later changes the objects originally passed to the package.
    """

    targetid: int
    z_qso: float
    status: str
    reason: str = ""
    #: Log evidences from M0 through the configured maximum (up to M4).
    #:
    #: ``None`` when only the null-versus-one comparison ran. Check
    #: :attr:`~gp_dla_finder.multi.ModelLadder.complete` before reading the
    #: posteriors. A missing evidence can mean a skipped or exhausted rung.
    ladder: ModelLadder | None = None
    #: The per-spectrum mean-flux scan, when one ran. ``None`` otherwise.
    #:
    #: Carried whole rather than summarised: the winner alone cannot tell a
    #: reader whether the grid was decisive or whether the maximum sat against an
    #: edge, and both change how much the fitted value should be trusted.
    mean_flux: MeanFluxFit | None = None
    #: Evaluated absorber candidates -- NOT detections. See
    #: :class:`AbsorberCandidate`; use :meth:`detected` for the policy question.
    absorber_candidates: Sequence[AbsorberCandidate] = field(default_factory=tuple)

    #: Model evidences. NaN unless the status is ``completed``.
    log_evidence_null: float = float("nan")
    log_evidence_absorber: float = float("nan")
    #: Posterior probability of at least one absorber. With a model ladder,
    #: sum the probabilities of its finite absorber rungs; otherwise use M0/M1.
    p_absorber: float = float("nan")
    p_null: float = float("nan")
    #: The two-model M0/M1 posterior, kept for legacy comparability.
    #:
    #: Uses the binary prior and M0/M1 evidences even on multi-absorber runs.
    legacy_two_model_p_absorber: float = float("nan")
    #: log posterior of the one-absorber model. Carried independently of
    #: ``p_absorber``: the reference treats them as different quantities.
    logp_absorber: float = float("nan")
    logp_null: float = float("nan")

    #: ``"exact"`` or ``"filter"``. Empty when the status is not ``completed``.
    #: This describes the evidence fields *above*, which a later refinement stage
    #: may replace.
    evidence_mode: str = ""
    #: Number of samples in the M1 evidence integral.
    n_evaluated: int = 0

    # --- the screening stage, recorded independently of the final evidence ---
    #
    #: FILTER-prefix log Bayes factor, absorber over null. A ranking statistic:
    #: not a probability, not an evidence. NaN means **no screening stage ran**,
    #: never "screened and scored zero".
    screening_score: float = float("nan")
    #: Samples the screening stage evaluated. 0 when it did not run.
    screening_n_evaluated: int = 0
    #: The two evidences the screening stage produced, kept so the screening
    #: decision can be re-derived after a refinement stage replaces the finals.
    screening_log_evidence_null: float = float("nan")
    screening_log_evidence_absorber: float = float("nan")
    n_usable_pixels: int = 0
    quality_fraction: float = float("nan")

    provenance: Mapping[str, object] = field(default_factory=dict)
    #: M1 evidence samples with usable pixels on both sides of the edge.
    #: Excludes extra FILTER proposals scored only for parameter selection.
    n_lls_edges_bracketed: int | None = None
    #: False for an evidence-only refinement with no full-grid candidate information.
    candidate_diagnostics_available: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "absorber_candidates", tuple(self.absorber_candidates))
        # deep_freeze, not MappingProxyType: the proxy protects only the OUTER
        # mapping, so a nested dict or list inside provenance stayed writable
        # while the docstring promised immutability through the containers.
        object.__setattr__(self, "provenance", deep_freeze(self.provenance))

    @property
    def log_bayes_factor(self) -> float:
        """log evidence ratio, absorber over null, in this result's mode."""
        return self.log_evidence_absorber - self.log_evidence_null

    @property
    def completed(self) -> bool:
        return self.status == "completed"

    @property
    def was_screened(self) -> bool:
        """Whether a FILTER screening stage ran for this spectrum."""
        return not np.isnan(self.screening_score)

    def _check_refinement_identity(self, other: Mapping[str, object]) -> None:
        keys = (
            "model",
            "prior",
            "sample_grid",
            "refinement_config_digest",
            "asset_digest",
            "spectrum_digest",
        )
        if "lyman_continuum" in self.provenance or "lyman_continuum" in other:
            keys += (
                "lyman_continuum",
                "lls_edge_angstrom",
                "lls_threshold_cm2",
                "experimental",
            )
        for key in keys:
            value = self.provenance.get(key)
            if (
                key == "experimental"
                and self.ladder is not None
                and isinstance(value, str)
            ):
                # Only the screened side records the adaptive evaluation stage.
                flags = value.split(",")
                if _DESI_ADAPTIVE_FILTER in flags:
                    flags.remove(_DESI_ADAPTIVE_FILTER)
                    value = ",".join(flags)
            if not value or value != other.get(key):
                raise ValueError(f"screened and full results disagree on {key}")

    def refined(
        self,
        *,
        full_result: Result | None = None,
        log_evidence_null: float | None = None,
        log_evidence_absorber: float | None = None,
        p_absorber: float | None = None,
        p_null: float | None = None,
        logp_absorber: float | None = None,
        logp_null: float | None = None,
        n_evaluated: int | None = None,
        provenance: Mapping[str, object] | None = None,
    ) -> Result:
        """Attach an exact fit to its FILTER record for the same target and model.

        A complete Finder result supplies full-grid candidates, edge counts,
        posterior fields and provenance. Use the same target, quasar redshift,
        spectrum, numerical assets and physical settings at both stages.
        Preserve the early-stop setting when disabling FILTER. Multi-absorber
        searches require this form to retain the full ladder.

        The single-absorber scalar form lacks full-grid candidate diagnostics.
        For continuum fits, pass the exact run's provenance. Its finite
        numeric ``z_qso`` must exactly match the screened quasar redshift,
        alongside the spectrum and asset digests and continuum calibration.
        If older provenance lacks ``z_qso``, pass the complete exact result
        or rerun the exact fit.

        For lines-only scalars, pass the exact Finder run's provenance with
        its matching evaluation count to retain the final asset digest.
        The caller must pair the scalars with the correct sightline and run.
        Without the exact Finder marker, including on older lines-only scalar
        records, the final asset identity is unknown. To combine such results
        in a catalogue, use the original complete result or rerun the exact fit.
        """
        scalars = (
            log_evidence_null,
            log_evidence_absorber,
            p_absorber,
            p_null,
            logp_absorber,
            logp_null,
            n_evaluated,
        )
        if not self.completed or self.evidence_mode != "filter":
            raise ValueError("refinement requires a completed FILTER result")
        if full_result is not None:
            if any(v is not None for v in scalars) or provenance is not None:
                raise ValueError(
                    "supply either full_result or the scalar refinement fields"
                )
            if (
                not full_result.completed
                or full_result.evidence_mode != "exact"
                or not full_result.candidate_diagnostics_available
            ):
                raise ValueError("full_result must be a completed exact Finder result")
            if (self.targetid, self.z_qso) != (full_result.targetid, full_result.z_qso):
                raise ValueError(
                    "the screened and full results have different sightlines"
                )
            self._check_refinement_identity(full_result.provenance)
            return replace(
                full_result,
                screening_score=self.screening_score,
                screening_n_evaluated=self.screening_n_evaluated,
                screening_log_evidence_null=self.screening_log_evidence_null,
                screening_log_evidence_absorber=self.screening_log_evidence_absorber,
            )
        if self.ladder is not None:
            raise ValueError(
                "multi-absorber refinement needs full_result with the exact ladder"
            )
        if any(v is None for v in scalars):
            raise TypeError(
                "scalar refinement requires all seven evidence and count fields"
            )
        if "lyman_continuum" in self.provenance or "lyman_continuum" in (
            provenance or {}
        ):
            if (
                provenance is None
                or provenance.get("evidence_mode") != "exact"
                or provenance.get("n_evaluated") != n_evaluated
                or not provenance.get("config_digest")
            ):
                raise ValueError(
                    "scalar continuum refinement requires the exact run's provenance"
                )
            # Compare at stored precision; NumPy can downcast a Python float
            # to float32 when comparing it directly with a scalar.
            exact_z = provenance.get("z_qso")
            screen_z = self.z_qso
            if isinstance(exact_z, np.generic):
                exact_z = exact_z.item()
            if isinstance(screen_z, np.generic):
                screen_z = screen_z.item()
            if not isinstance(exact_z, Real) or isinstance(exact_z, bool):
                raise ValueError(
                    "scalar continuum refinement needs the exact run's numeric z_qso; "
                    "pass full_result or rerun the exact fit"
                )
            if exact_z != screen_z or not isfinite(exact_z):
                raise ValueError(
                    "scalar continuum refinement requires the same finite z_qso "
                    "for the screened and exact fits"
                )
            self._check_refinement_identity(provenance)
        final_provenance = dict(
            provenance if provenance is not None else self.provenance
        )
        if (
            provenance is None
            or provenance.get("evidence_mode") != "exact"
            or provenance.get("n_evaluated") != n_evaluated
            or (
                "lyman_continuum" not in final_provenance
                and provenance.get("exact_assets_from_finder") is not True
            )
        ):
            final_provenance.pop("asset_digest", None)
            final_provenance.pop("exact_assets_from_finder", None)
        if provenance is None:
            # A list of final scalar values cannot identify the final run.
            # Keep the screening identity separately for evidence-only records.
            final_provenance["screening_config_digest"] = final_provenance.pop(
                "config_digest", ""
            )
            final_provenance.pop("preset", None)
            final_provenance.pop("z_qso", None)
        final_provenance.update(evidence_mode="exact", n_evaluated=n_evaluated)
        return replace(
            self,
            log_evidence_null=log_evidence_null,
            log_evidence_absorber=log_evidence_absorber,
            p_absorber=p_absorber,
            p_null=p_null,
            logp_absorber=logp_absorber,
            logp_null=logp_null,
            legacy_two_model_p_absorber=p_absorber,
            evidence_mode="exact",
            n_evaluated=n_evaluated,
            provenance=final_provenance,
            ladder=None,
            absorber_candidates=(),
            n_lls_edges_bracketed=None,
            candidate_diagnostics_available=False,
        )

    def detected(self, threshold: float) -> bool:
        """Whether this counts as a detection at ``threshold``.

        ``threshold`` is required and has no default. A detection depends on the
        analysis threshold, so callers must state that policy explicitly.
        """
        return self.completed and bool(self.p_absorber >= threshold)


class ExperimentalFeatureNotEnabled(RuntimeError):
    """An experimental path was requested without opting in to it."""


class SampleGridMismatch(ValueError):
    """The configuration describes a different N_HI prior than its grid uses.

    Raised at ``Finder`` construction. See
    :meth:`Finder._check_grid_matches_config` for why this is an error rather
    than a warning.
    """


class MultiAbsorberNotRepresentable(NotImplementedError):
    """A result reports more absorbers than its ladder has models.

    Not reachable in normal use -- the selected model index *is* the absorber
    count, so the two agree by construction. It exists because the alternative
    on a malformed result is a NaN in ``LOGP_DLA`` or ``MODEL_P``, and a wrong
    number in a legacy column is worse than a refusal.

    Ordinary multi-absorber results are **not** refused: they write as several
    flat rows sharing a ``TARGETID``, which is what the reference does.
    """


class Finder:
    """Run the current inference path for one spectrum at a time.

    Construct once and reuse: the model, prior and sample grid are loaded here,
    not per spectrum, and loading them per call would dominate the runtime.
    """

    def __init__(
        self,
        config: Config | None = None,
        *,
        model: GPModel | None = None,
        prior: AbsorberPrior | None = None,
        grid: AbsorberSampleGrid | None = None,
        warn_about_threads: bool = True,
    ) -> None:
        # Keep the validated one-absorber default. Named DESI presets declare
        # a depth of four, which requires explicit multi-absorber opt-in.
        self.config = config if config is not None else Config.desi_y3(max_absorbers=1)
        self.model = model if model is not None else load_model()
        self.prior = prior if prior is not None else load_prior()
        self.grid = (
            grid if grid is not None else load_sample_grid(self.config.sample_grid)
        )
        self.config.validate_against(self.model)
        self._check_multi_absorber_support(self.config)
        self._check_grid_matches_config(self.config, self.grid)
        self._warn_about_threads = warn_about_threads

    def _asset_digest(self) -> str:
        """Identify the GP, sampling grid and prior by their numerical inputs."""
        return _input_digest(
            self.model.rest_wavelengths,
            self.model.mu,
            self.model.M,
            self.model.log_omega,
            [
                self.model.log_c_0,
                self.model.log_tau_0,
                self.model.log_beta,
                self.model.normalization_min_lambda,
                self.model.normalization_max_lambda,
            ],
            self.grid.offset_samples,
            self.grid.log_nhi_samples,
            self.grid.nhi_samples,
            self.prior.z_qsos,
            self.prior.cumulative_absorbers,
        )

    @staticmethod
    def _check_grid_matches_config(config: Config, grid: AbsorberSampleGrid) -> None:
        """Refuse a configuration that describes a different grid than it uses.

        ``log_nhi_range`` and ``log_nhi_prior_alpha`` are **declarative**: the
        column-density prior is drawn once, into the sample grid, and nothing
        re-reads those fields at inference time. So a configuration naming a
        support the grid does not have changes the config digest, the recorded
        preset, and the scientific description of the run -- and changes nothing
        about the calculation.

        That is worse than an error, because the record is wrong in a way a
        reader cannot detect: the catalogue would say the search covered
        ``log10 N_HI > 20.3`` while the samples went down to 17.2. So it fails
        here rather than warning.

        A grid that carries no provenance is refused outright rather than
        checked on sample count alone: a count match is not evidence that the
        prior is what the configuration claims.
        """
        # A grid that cannot be checked cannot be used. Two ways to fail: the
        # provenance may be absent, or it may be present and not describe this
        # file -- a sidecar copied from another grid, or arrays edited after it
        # was written. Both leave the recorded configuration unverifiable
        # against what actually ran, which is the whole point of the check.
        if not grid.usable_for_inference:
            reasons = "\n".join(f"  {reason}" for reason in grid.unusable_because)
            raise SampleGridMismatch(
                f"the sample grid {grid.name!r} cannot be used for inference. "
                f"Its provenance is either incomplete or does not describe the "
                f"file and arrays that were loaded, so nothing about it can be "
                f"trusted against the configuration.\n\n"
                f"{reasons}\n\n"
                "tools/build_sample_grid.py writes all of this into a "
                "<name>.json sidecar beside the .npz, so a grid built the "
                "supported way needs nothing extra -- keep the two files "
                "together:\n\n"
                "    python tools/build_sample_grid.py --name my_grid \\\n"
                "        --num-samples 50000 --log-nhi 20.3 22.5 --out ./grids\n"
                "    grid = load_sample_grid(path='grids/my_grid.npz')\n"
                "    Finder(config, grid=grid)\n\n"
                "Loading such a grid is still fine for inspecting the arrays. "
                "It is inference that is refused, because a run using it would "
                "record a configuration that nothing can confirm it used."
            )

        disagreements = []

        # config.sample_grid enters the config digest and the GPDLF_SAMPLE_GRID
        # record, so an explicit grid whose name differs makes both describe a
        # grid the run did not use.
        if grid.name != config.sample_grid:
            disagreements.append(
                f"  sample_grid: the configuration names {config.sample_grid!r}, "
                f"the grid is {grid.name!r}"
            )

        if grid.num_samples != config.num_samples:
            disagreements.append(
                f"  num_samples: the configuration says {config.num_samples}, "
                f"the grid holds {grid.num_samples}"
            )

        support = grid.declared_support
        if support is not None and tuple(support) != tuple(config.log_nhi_range):
            disagreements.append(
                f"  log_nhi_range: the configuration says "
                f"{tuple(config.log_nhi_range)}, the grid was generated over "
                f"{tuple(support)}"
            )

        alpha = grid.declared_prior_alpha
        if alpha is not None and alpha != config.log_nhi_prior_alpha:
            disagreements.append(
                f"  log_nhi_prior_alpha: the configuration says "
                f"{config.log_nhi_prior_alpha}, the grid was generated with "
                f"{alpha}"
            )

        if not disagreements:
            return

        raise SampleGridMismatch(
            f"the configuration describes a different column-density prior than "
            f"the sample grid {grid.name!r} it would use:\n\n"
            + "\n".join(disagreements)
            + "\n\nThe N_HI prior is baked into the grid when the grid is "
            "built; log_nhi_range and log_nhi_prior_alpha describe it and are "
            "not read at inference time. Running anyway would record a prior "
            "the calculation never used.\n\n"
            "Either name a packaged grid that matches --\n"
            "    Config.desi_y3(num_samples=10_000, "
            "sample_grid='pw14_172_225_10000')\n"
            "-- or build one and pass it in:\n"
            "    python tools/build_sample_grid.py --name my_grid \\\n"
            "        --num-samples 50000 --log-nhi 20.3 22.5 --out ./grids\n"
            "    grid = load_sample_grid(path='grids/my_grid.npz')\n"
            "    Finder(config, grid=grid)\n\n"
            "Set sample_grid to the custom grid's name as well, so the config "
            "digest and the catalogue's GPDLF_SAMPLE_GRID name the grid the run "
            "actually used."
        )

    @staticmethod
    def _check_multi_absorber_support(config: Config) -> None:
        """Validate the supported search depths and experimental opt-in."""
        if config.max_absorbers > 4:
            raise NotImplementedError(
                f"max_absorbers={config.max_absorbers} exceeds the M0 through M4 ladder"
            )
        if config.max_absorbers >= 2 and not config.experimental_multi_absorber:
            raise ExperimentalFeatureNotEnabled(
                "max_absorbers >= 2 needs experimental_multi_absorber=True as "
                "well.\n\n"
                "The experimental search supports two through four "
                "absorbers. A 60-spectrum benchmark using legacy M2 convolution "
                "recovered the correct multiplicity about 80% of the time, with "
                "lower recovery for close pairs and low signal.\n\n"
                "    Config.desi_y3_fast(max_absorbers=4, filter_low_likelihood=False, "
                "experimental_multi_absorber=True)"
            )

    # -- provenance ---------------------------------------------------------
    def _provenance(
        self,
        evidence_mode: str,
        n_evaluated: int,
        *,
        z_qso: float,
        mean_flux: MeanFluxFit | None = None,
    ) -> dict[str, object]:
        # FILTER controls can differ between the two runs without changing
        # the physical model or prior grid shared by screening and refinement.
        comparison_config = self.config.replace(
            filter_low_likelihood=False,
            filter_n_initial_floor=Config.filter_n_initial_floor,
            filter_empty_mask_fallthrough=Config.filter_empty_mask_fallthrough,
        )
        backend = dict(backend_provenance(self.config.voigt_backend))
        features = ["multi_absorber"] if self.config.experimental_multi_absorber else []
        continuum = {}
        if self.config.max_absorbers >= 2 and self.config.filter_low_likelihood:
            features.append(_DESI_ADAPTIVE_FILTER)
            continuum["early_stop_mode"] = self.config.early_stop_mode
            continuum["n_evaluated_configured"] = (
                self.config.num_samples
                if self.config.filter_empty_mask_fallthrough
                else coarse_scan_size(self.config)
            )
        if self.config.uses_desi_filter_rms:
            features.append(DESI_FILTER_RMS)
            continuum["parameter_error_method"] = DESI_FILTER_RMS
        if self.config.max_absorbers >= 2 and self.config.broadening:
            order = self.config.resolved_multi_absorber_convolution
            continuum["multi_absorber_convolution"] = order
            if order == "joint":
                features.append("joint_lsf")
        if self.config.include_lyman_limit:
            features.append(LLS_PROFILE)
            continuum.update(
                {
                    "lyman_continuum": LLS_PROFILE,
                    "lls_edge_angstrom": LLS_EDGE_ANGSTROM,
                    "lls_threshold_cm2": HI_THRESHOLD_CM2,
                    "num_lines": self.config.num_lines,
                    "min_lambda": self.config.min_lambda,
                    "max_lambda": self.config.max_lambda,
                }
            )
        record = {
            **continuum,
            "gpdlf_version": __version__,
            "preset": self.config.preset,
            "base_preset": self.config.base_preset,
            # Hash the settings and the numerical inputs separately. External
            # inputs with different contents can have the same configuration.
            "config_digest": self.config.digest,
            "refinement_config_digest": comparison_config.digest,
            "asset_digest": self._asset_digest(),
            "z_qso": z_qso,
            "evidence_mode": evidence_mode,
            "num_samples": self.config.num_samples,
            "n_evaluated": n_evaluated,
            # The SEARCH LIMIT, not a detection count. It is what tells a reader
            # of the catalogue how many absorber models P_DLA was summed over.
            "max_absorbers": self.config.max_absorbers,
            # The grid OBJECT's name, not the configuration's string. The two
            # are equal -- _check_grid_matches_config refuses a run where they
            # are not -- but taking it from the grid means provenance names what
            # was actually read rather than what the preset happened to say.
            "sample_grid": self.grid.name,
            "model": self.model.name,
            "prior": self.prior.name,
            "lsf_kernel": self.config.lsf_kernel,
            "quality_policy": self.config.quality_policy or "",
            "seed": self.config.seed,
            "rng_algorithm": RNG_ALGORITHM,
            "experimental": ",".join(features),
            **{f"backend_{k}": v for k, v in backend.items()},
            **dict(self.config.compatibility_profile.provenance()),
            # The mean-flux fit is per spectrum, so its record belongs on the
            # result rather than in the run-level configuration.
            **(mean_flux.provenance() if mean_flux is not None else {}),
        }
        if evidence_mode == "exact":
            record["exact_assets_from_finder"] = True
        return record

    def _failed(self, targetid, z_qso, status, reason, **extra) -> Result:
        return Result(
            targetid=targetid,
            z_qso=z_qso,
            status=status,
            reason=reason,
            provenance=self._provenance("", 0, z_qso=z_qso),
            **extra,
        )

    # -- the run ------------------------------------------------------------
    def run(self, spectrum: Spectrum, *, targetid: int = 0) -> Result:
        """Score one spectrum. Never raises for an ordinary bad input.

        A processing failure is a *result* with a status and a reason code, not
        an exception, because a batch layer needs to record it and continue —
        and because a failure silently reported as "no absorber" would corrupt
        any population statistic built from the output.
        """
        if self._warn_about_threads:
            # Once, at the run boundary. Never at import, never per likelihood.
            warn_once_about_blas_threads()
            self._warn_about_threads = False

        policy = self.config.selected_quality_policy
        quality_fraction = float("nan")
        if policy is not None:
            assessment = policy.assess(spectrum)
            quality_fraction = assessment.usable_fraction
            if not assessment.passed:
                return self._failed(
                    targetid,
                    spectrum.z_qso,
                    "quality_rejected",
                    assessment.reason or "quality_policy_rejected",
                    quality_fraction=quality_fraction,
                )

        try:
            prepared = prepare_spectrum(spectrum, self.model, self.config)
        except InsufficientData as exc:
            return self._failed(
                targetid,
                spectrum.z_qso,
                "insufficient_data",
                exc.reason,
                quality_fraction=quality_fraction,
            )

        try:
            spectrum_digest = _input_digest(
                spectrum.wavelength, spectrum.flux, spectrum.ivar, spectrum.mask
            )
            metadata: dict[str, object] = {"spectrum_digest": spectrum_digest}
            if self.config.uses_desi_filter_rms:
                metadata["snr_forest"] = _desi_band_snr(spectrum, 1040, 1205)
                metadata["snr_redside"] = _desi_band_snr(spectrum, 1420, 1480)
            return self._score(prepared, targetid, quality_fraction, metadata)
        except (NumericalError, SpectrumError, np.linalg.LinAlgError) as exc:
            return self._failed(
                targetid,
                spectrum.z_qso,
                "failed",
                type(exc).__name__,
                quality_fraction=quality_fraction,
                n_usable_pixels=prepared.n_pixels,
            )

    def _score(
        self,
        prepared: PreparedSpectrum,
        targetid: int,
        quality_fraction: float,
        input_provenance: Mapping[str, object],
    ) -> Result:
        config, grid = self.config, self.grid

        # Per-spectrum empirical-Bayes mean flux, when the configuration asks
        # for it. The fitted tau_0 replaces the prior for THIS spectrum only.
        mean_flux: MeanFluxFit | None = None
        if config.enable_tau_eb:
            mean_flux = fit_tau_0(
                prepared, self.model, config, objective=config.tau_eb_objective
            )
            assembled = assemble_model(
                prepared, self.model, config, tau_0=mean_flux.tau_0
            )
        else:
            assembled = assemble_model(prepared, self.model, config)

        mode = config.evidence_mode

        log_z_null = null_log_evidence(prepared, assembled)
        log_z_one, samples = one_absorber_log_evidence(
            prepared, assembled, grid, config, mode=mode, return_samples=True
        )

        ladder: ModelLadder | None = None
        best_indices = {}
        n_evaluated = (
            coarse_scan_size(config) if mode == "filter" else config.num_samples
        )
        screening_n = n_evaluated if mode == "filter" else 0
        screening_log_one = log_z_one if mode == "filter" else float("nan")

        # Two-model posterior under the named prior. Computed here rather than
        # inside the evidence path, because it depends on the prior and the
        # evidence does not.
        log_prior_one = float(
            self.prior.log_priors(prepared.z_qso, 1, config.prior_z_qso_increase)[0]
        )
        log_prior_null = self.prior.log_prior_no_absorber(
            prepared.z_qso, config.prior_z_qso_increase
        )
        if config.max_absorbers >= 2:
            priors = self.prior.log_priors(
                prepared.z_qso, config.max_absorbers, config.prior_z_qso_increase
            )
            ladder, best_indices, n_evaluated = fit_multi_absorber_ladder(
                prepared,
                assembled,
                grid,
                config,
                log_z_null,
                log_z_one,
                samples,
                (log_prior_null, *priors),
            )
            log_z_one = ladder.log_evidences[1]

        joint = np.array([log_prior_null + log_z_null, log_prior_one + log_z_one])
        shifted = joint - joint.max()
        weights = np.exp(shifted)
        total = weights.sum()
        p_null = float(weights[0] / total)
        p_absorber = float(weights[1] / total)
        with np.errstate(divide="ignore"):
            logp_absorber = float(np.log(p_absorber))
            logp_null = float(np.log(p_null))

        # Use the winning grid tuple for parameter selection. A multi-absorber
        # FILTER run with a winning null has no candidates.
        candidates: list[AbsorberCandidate] = []
        n_lls_edges_bracketed = None
        finite = np.isfinite(samples)
        if np.any(finite):
            z_min, z_max = absorber_search_window(prepared, config)
            z_samples = grid.sample_redshifts(z_min, z_max)
            best = int(np.nanargmax(np.where(finite, samples, -np.inf)))
            selected = ladder.selected_model if ladder is not None else 1
            indices = best_indices[selected] if selected >= 2 else [best]
            if mode == "filter" and selected == 0:
                indices = ()
            if config.include_lyman_limit:
                edges = LLS_EDGE_ANGSTROM * (1.0 + z_samples)
                first, last = prepared.wavelength[[0, -1]]
                bracketed = (first <= edges) & (edges < last)
                n_lls_edges_bracketed = int(np.count_nonzero(bracketed[:n_evaluated]))
            for index in indices:
                coverage = None
                if config.include_lyman_limit:
                    if bracketed[index]:
                        coverage = "both_sides"
                    else:
                        coverage = "red_only" if edges[index] < first else "blue_only"
                candidates.append(
                    AbsorberCandidate(
                        grid_z_abs=float(z_samples[index]),
                        grid_log_nhi=float(np.log10(grid.nhi_samples[index])),
                        model=max(1, selected),
                        lls_edge_coverage=coverage,
                    )
                )
            if candidates and config.uses_desi_filter_rms:
                widths = desi_local_rms(
                    z_samples, grid.log_nhi_samples, samples, indices
                )
                candidates = [
                    replace(c, z_abs_err=float(dz), log_nhi_err=float(dn))
                    for c, (dz, dn) in zip(candidates, widths, strict=True)
                ]

        screened = mode == "filter"

        return Result(
            targetid=targetid,
            z_qso=prepared.z_qso,
            status="completed",
            mean_flux=mean_flux,
            ladder=ladder,
            absorber_candidates=candidates,
            screening_score=float(screening_log_one - log_z_null),
            screening_n_evaluated=screening_n,
            screening_log_evidence_null=log_z_null if screened else float("nan"),
            screening_log_evidence_absorber=screening_log_one,
            log_evidence_null=log_z_null,
            log_evidence_absorber=log_z_one,
            p_absorber=(ladder.p_absorber if ladder is not None else p_absorber),
            p_null=(ladder.model_posteriors[0] if ladder is not None else p_null),
            legacy_two_model_p_absorber=p_absorber,
            logp_absorber=logp_absorber,
            logp_null=logp_null,
            evidence_mode=mode,
            n_evaluated=n_evaluated,
            n_usable_pixels=prepared.n_pixels,
            quality_fraction=quality_fraction,
            provenance={
                **self._provenance(
                    mode, n_evaluated, z_qso=prepared.z_qso, mean_flux=mean_flux
                ),
                **input_provenance,
            },
            n_lls_edges_bracketed=n_lls_edges_bracketed,
        )


def screening_score(result: Result) -> float:
    """The stored FILTER screening statistic, or NaN if no screening ran.

    The screening stage records ln Z(M1) minus ln Z(M0) using its initial
    prefix. Larger scores favour M1 on those samples. A full-grid fallback or
    :meth:`Result.refined` can replace the final evidence while preserving
    that screening score. Runs without screening return NaN.
    """
    return float(result.screening_score)


#: Provenance fields that define *the run*, not the spectrum. Every result in
#: one catalogue must agree on all of them: the run-level RUNINFO record has one
#: slot each, so combining results that disagree would produce an invalid run
#: description.
#:
#: ``evidence_mode`` is deliberately absent -- it is the one field with a
#: schema-supported mixed representation, see :data:`MIXED_RUN_FIELDS`.
RUN_DEFINING_PROVENANCE: tuple[str, ...] = (
    "gpdlf_version",
    "config_digest",
    "asset_digest",
    "preset",
    "base_preset",
    "num_samples",
    "max_absorbers",
    "sample_grid",
    "model",
    "prior",
    "lsf_kernel",
    "quality_policy",
    "seed",
    "backend_backend",
    "backend_faddeeva_source",
    "compatibility_profile",
)

#: Fields a run may legitimately mix, and the label the run record carries when
#: it does. Per-row labels stay authoritative.
MIXED_RUN_FIELDS: Mapping[str, str] = MappingProxyType({"evidence_mode": "mixed"})


def _check_run_provenance(results: Sequence[Result]) -> Mapping[str, object]:
    """The one run-level provenance record, or an error naming the disagreement.

    Silently taking the first result's metadata would let a catalogue claim a
    model, prior, grid or backend that produced only some of its rows.
    """
    #: A field that is MISSING from one result and present in another is a
    #: disagreement, not something to skip: the whole failure mode is a result
    #: produced by an older or different code path that never recorded it.
    _ABSENT = "<absent>"

    run_record: Mapping[str, object] = {}
    seen: dict[str, set] = {}
    for result in results:
        source = result.provenance
        if (
            not result.candidate_diagnostics_available
            and "lyman_continuum" not in source
            and source.get("exact_assets_from_finder") is not True
        ):
            # Historical lines-only scalar imports could relabel FILTER assets
            # as exact. Continuum scalar imports already required exact provenance.
            source = {
                key: value for key, value in source.items() if key != "asset_digest"
            }
        digest = source.get("asset_digest")
        if digest is None or (isinstance(digest, str) and not digest):
            if len(results) > 1:
                raise ValueError(
                    f"TARGETID {result.targetid} has no asset_digest. Combining "
                    "results requires verified model, grid and prior inputs. "
                    "Export it separately or re-run with the intended assets."
                )
        elif not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(
                f"TARGETID {result.targetid} has an invalid SHA-256 asset_digest"
            )
        method = source.get("parameter_error_method", _ABSENT)
        flags = str(source.get("experimental", "")).split(",")
        if (DESI_FILTER_RMS in flags) != (method == DESI_FILTER_RMS):
            raise ValueError(
                "parameter_error_method and the DESI RMS provenance flag disagree"
            )
        # The file has a single parameter-error convention for all its rows.
        seen.setdefault("parameter_error_method", set()).add(method)
        if not run_record:
            run_record = source
        for field_name in RUN_DEFINING_PROVENANCE:
            seen.setdefault(field_name, set()).add(source.get(field_name, _ABSENT))

    disagreements = {k: sorted(map(repr, v)) for k, v in seen.items() if len(v) > 1}
    if disagreements:
        detail = "; ".join(f"{k}: {', '.join(v)}" for k, v in disagreements.items())
        raise ValueError(
            "results in one catalogue disagree on run-defining provenance, so a "
            "single run record cannot describe them: "
            f"{detail}. Write them as separate catalogues, or re-run them under "
            "one configuration. (Only evidence_mode has a mixed representation.)"
        )

    return run_record


def results_to_catalogue(
    results: Sequence[Result],
    *,
    detection_threshold: float,
    sky_coordinates: Mapping[int, tuple[float, float]] | None = None,
) -> Catalogue:
    """Turn results into the catalogue model the FITS writers consume.

    Supply ``detection_threshold`` explicitly to select absorber rows. The
    in-memory run record and structured JSON retain it as
    ``GPDLF_DETECTION_THRESHOLD`` when run provenance is available. Neither
    FITS product stores the threshold.

    Combining two or more results requires the same asset digest on every
    input, including rejected spectra and non-detections. It covers the GP
    model, sample grid and absorber prior. A supplied digest must contain
    64 lowercase hexadecimal digits (SHA-256). A single historical result
    without a verified digest can be exported on its own.

    The other :data:`RUN_DEFINING_PROVENANCE` fields and parameter-error
    method are compared for agreement. If all imported records omit
    ``config_digest`` or all leave it blank, this check can pass without
    verifying the settings. Preserve the complete Finder provenance.

    The ``mixed`` evidence-mode label applies only after those checks pass.
    Ordinary FILTER and full-grid configurations have different digests.

    Supply survey RA and DEC in degrees by TARGETID through ``sky_coordinates``.
    Unspecified coordinates are written as NaN.
    """
    if not 0.0 <= detection_threshold <= 1.0:
        raise ValueError(
            "detection_threshold must be a probability in [0, 1], got "
            f"{detection_threshold}"
        )

    # An M2 result writes as two ordinary rows sharing a TARGETID -- the flat
    # form the reference itself uses. The earlier
    # refusal rested on a misreading: P_DLA looked like a two-model quantity
    # being fed a three-model number, but the reference defines it as the sum
    # over every absorber model that was searched. What was actually missing was
    # any record of the search depth, which GPDLF_MAX_DLAS now carries.
    provenance = _check_run_provenance(results)

    absorbers: list[AbsorberRow] = []
    spectra: list[SpectrumRow] = []
    models: list[ModelRow] = []

    for result in results:
        if (
            result.detected(detection_threshold)
            and not result.candidate_diagnostics_available
        ):
            raise ValueError(
                "a detected refinement needs full-grid candidate diagnostics for export"
            )
        detected = result.detected(detection_threshold) and bool(
            result.absorber_candidates
        )
        rows = result.absorber_candidates if detected else ()
        ra, dec = (sky_coordinates or {}).get(
            result.targetid, (float("nan"), float("nan"))
        )

        spectra.append(
            SpectrumRow(
                targetid=result.targetid,
                ra=ra,
                dec=dec,
                z_qso=result.z_qso,
                status=result.status,
                reason=result.reason,
                n_absorbers=len(rows),
                p_absorber=result.p_absorber,
                log_evidence_null=result.log_evidence_null,
                log_evidence_absorber=result.log_evidence_absorber,
                evidence_mode=result.evidence_mode,
                quality_fraction=result.quality_fraction,
                n_usable_pixels=result.n_usable_pixels,
                n_evaluated=result.n_evaluated,
                screening_score=result.screening_score,
                screening_n_evaluated=result.screening_n_evaluated,
            )
        )
        # The model ladder, recorded faithfully rather than flattened away.
        # One row per model: its evidence, prior, posterior, whether it was
        # evaluated at all, and whether it won. This does NOT reach FITS -- it
        # is the structured JSON output's payload.
        if result.ladder is not None:
            ladder_rows = result.ladder
            model_posteriors = ladder_rows.model_posteriors
            selected = ladder_rows.selected_model
            for model_index in range(len(ladder_rows.model_labels)):
                evidence = ladder_rows.log_evidences[model_index]
                evaluated = bool(np.isfinite(evidence))
                models.append(
                    ModelRow(
                        targetid=result.targetid,
                        model_index=model_index,
                        log_evidence=evidence,
                        log_prior=ladder_rows.log_priors[model_index],
                        posterior=model_posteriors[model_index],
                        evaluated=evaluated,
                        selected=evaluated and model_index == selected,
                    )
                )

        # The five legacy probability fields, each with the scope used by the
        # reference writer (traced from dlasearch.py:602-628 and
        # run_bayes_select.py:171-172):
        #
        #   P_DLA     spectrum   sum over every absorber model -- P(>=1)
        #   P_NULL    spectrum   1 - P_DLA, which is how the reference forms it
        #   LOGP_NULL spectrum   the null model's unnormalised joint
        #   LOGP_DLA  per row    joint of the (n+1)-absorber model
        #   MODEL_P   per row    posterior of the (n+1)-absorber model
        #
        # The last two were previously written as spectrum-level values, so on a
        # two-absorber spectrum both rows carried the one-absorber numbers and
        # MODEL_P held P(M1)+P(M2) -- a sum, in a field whose meaning is one
        # model's posterior.
        p_dla = result.p_absorber
        if result.ladder is None:
            p_null = result.p_null
            logp_null = result.logp_null
            # A null-versus-one run has exactly one absorber model, so the
            # spectrum-level values ARE the row values.
            per_row = [(result.logp_absorber, result.p_absorber)] * len(rows)
        else:
            joint = result.ladder.log_joint
            rung_posteriors = result.ladder.model_posteriors
            # 1 - p_dla, which is how the reference forms P_NULL. It differs
            # from model_posteriors[0] whenever the ladder has a rung that is
            # neither the null model nor an absorber model.
            p_null = 1.0 - p_dla
            logp_null = joint[0]
            if len(rows) >= len(joint):
                # The selection IS a rung index, so this cannot happen; but a
                # silent NaN here would be a wrong number in a legacy column
                # rather than a missing one.
                raise MultiAbsorberNotRepresentable(
                    f"spectrum {result.targetid} reports {len(rows)} absorbers "
                    f"but its ladder has {len(joint)} models, so LOGP_DLA and "
                    "MODEL_P have no value for the last row"
                )
            per_row = [(joint[n + 1], rung_posteriors[n + 1]) for n in range(len(rows))]

        for index, candidate in enumerate(rows):
            logp_dla, model_p = per_row[index]
            absorbers.append(
                AbsorberRow(
                    targetid=result.targetid,
                    ra=ra,
                    dec=dec,
                    snr_forest=result.provenance.get("snr_forest", float("nan")),
                    snr_redside=result.provenance.get("snr_redside", float("nan")),
                    dlaid=reference_dlaid(result.targetid, index),
                    z_qso=result.z_qso,
                    z_dla=candidate.grid_z_abs,
                    nhi=candidate.grid_log_nhi,
                    z_dla_err=candidate.z_abs_err,
                    nhi_err=candidate.log_nhi_err,
                    p_dla=p_dla,
                    p_null=p_null,
                    logp_dla=logp_dla,
                    logp_null=logp_null,
                    model_p=model_p,
                    log_evidence_absorber=result.log_evidence_absorber,
                    log_evidence_null=result.log_evidence_null,
                    evidence_mode=result.evidence_mode,
                    screening_score=screening_score(result),
                    # The candidate's OWN membership, carried rather than
                    # re-derived. Both members of a selected M2 pair belong to
                    # M2; only their row index distinguishes them.
                    model_index=candidate.model,
                )
            )

    run: dict[str, object] = {}
    if provenance:
        run = {
            "GPDLF_VERSION": provenance.get("gpdlf_version", ""),
            # Effective identity, starting point, and exact configuration --
            # the three things a reader needs to answer "what produced this".
            "GPDLF_PRESET": provenance.get("preset", ""),
            "GPDLF_BASE_PRESET": provenance.get("base_preset", ""),
            "GPDLF_CONFIG_DIGEST": provenance.get("config_digest", ""),
            "GPDLF_EVIDENCE_MODE": provenance.get("evidence_mode", ""),
            "GPDLF_NUM_SAMPLES": provenance.get("num_samples", 0),
            "GPDLF_N_EVALUATED_CONFIGURED": provenance.get(
                "n_evaluated_configured", provenance.get("n_evaluated", 0)
            ),
            "GPDLF_MAX_DLAS": int(provenance.get("max_absorbers", 1)),
            "GPDLF_SAMPLE_GRID": provenance.get("sample_grid", ""),
            "GPDLF_MODEL": provenance.get("model", ""),
            "GPDLF_PRIOR": provenance.get("prior", ""),
            "GPDLF_LSF_KERNEL": provenance.get("lsf_kernel", ""),
            "GPDLF_QUALITY_POLICY": provenance.get("quality_policy", ""),
            "GPDLF_VOIGT_BACKEND": provenance.get("backend_backend", ""),
            "GPDLF_FADDEEVA_SOURCE": provenance.get("backend_faddeeva_source", ""),
            "GPDLF_COMPAT_PROFILE": provenance.get("compatibility_profile", ""),
            # -1, not 0. `seed or 0` mapped an explicitly stochastic run
            # (seed=None) onto the deterministic seed 0, which is a different
            # run and would have been unrecoverable from the file.
            "GPDLF_SEED": (
                -1 if provenance.get("seed") is None else int(provenance["seed"])
            ),
            "GPDLF_RNG_MODE": (
                "stochastic" if provenance.get("seed") is None else "deterministic"
            ),
            "GPDLF_RNG_ALGORITHM": provenance.get("rng_algorithm", ""),
            "GPDLF_EXPERIMENTAL": provenance.get("experimental", ""),
            # The selection that produced this file, so it can be recovered.
            "GPDLF_DETECTION_THRESHOLD": float(detection_threshold),
        }
        if provenance.get("asset_digest"):
            run["GPDLF_ASSET_DIGEST"] = provenance["asset_digest"]

    # A run whose spectra were inferred in different modes cannot carry one
    # run-level mode; the per-row labels remain authoritative either way. This is
    # the single permitted mixture -- see MIXED_RUN_FIELDS.
    modes = {r.evidence_mode for r in results if r.completed}
    if len(modes) > 1 and run:
        run["GPDLF_EVIDENCE_MODE"] = MIXED_RUN_FIELDS["evidence_mode"]
        warnings.warn(
            "this catalogue mixes evidence modes; the run-level "
            "GPDLF_EVIDENCE_MODE is 'mixed' and the per-row "
            "GPDLF_EVIDENCE_MODE column is authoritative",
            UserWarning,
            stacklevel=2,
        )

    return Catalogue(absorbers=absorbers, spectra=spectra, models=models, run=run)
