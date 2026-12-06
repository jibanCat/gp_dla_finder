"""Absolute/relative acceptance limits, fixed before backend comparisons."""

# Fixed work uses identical float64 transmission profiles.
SAMPLE_LOG_LIKELIHOOD_ATOL = 1e-8

# Production science uses the upstream DESI catalogue fixture's limits.
LOG_EVIDENCE_ATOL = 1e-6
POSTERIOR_ATOL = 1e-10
POSTERIOR_RTOL = 1e-6
WIDTH_ATOL = 1e-12
WIDTH_RTOL = 1e-6
CATALOGUE_ATOL = 1e-10
SELECTION_CUTS = (0.5, 0.9, 0.98)
