# Fixed-count refits | registered numerical comparison

The PI approved [this protocol, equations and decision tree](https://github.com/jibanCat/gp_dla_finder/pull/5#issuecomment-7769736194)
at [07135f5](https://github.com/jibanCat/gp_dla_finder/tree/07135f555d12588ae68d05f446c7e230812f1329).
This registration freezes the inputs, tests and remaining implementation choices
before the first science score. No changes to the GP, support, normalization,
transmission or continuous per-dex PW14 prior. No production code or PR #6.

## Identity and order

[Input manifest](ref_inputs.json) SHA-256
`7759e318d24dd58bb20eca5c9dcb3bd464a1b6706e024eb7ba9fd52b2cf0cfee`.
Use zero-based array order. Recreate with SIM_ROOT 2026121401. Check the full
latent spectrum, detector noise and noisy flux as little-endian float64 in C
order, then the ordered keep mask as individual bytes, before scoring.
Discard truth for reference construction. Class labels enter generation only.
No MCMC information, D3 files or truth inform nodes, refinement or stopping.
The pre-existing redshift cut at 3.25 partitions the focal domain, with
equality on the lower side. All reported quantiles marginalize companions.

## Reference first

Run case 0 alone, layout 1 followed by layout 2. Use the approved 20/21
redshift meshes, five log-column intervals with the second layout's shifted
cuts, and opposite gap nesting. Split at gap kinks. Test constant-density
quadrature against analytic clipped volume per region and overall before
scoring. Validate rectangular, clipped and empty cells, both CDFs, multimodal
histograms, leaf replacement and quota boundaries on synthetic inputs.
Keep every scored parent in the cost. Only leaves contribute to the integral.

Begin in the lower region and alternate individual splits until a side's next
complete split would exceed its quota. Finish the other side. Resume pending
work at the next quota. In each region repeat four discrepancy, two mass,
three cut, one volume selections. Cycle cuts in coordinate order with levels
16, 50, 84 percent nested inside coordinate. Refresh from the whole domain
at initialization and every 100 completed splits. Use the analytic feasible
extent for strict cut straddling. Break ties by first coordinate, then cell
creation order, with lexicographic initialization and left child first.
Use bin intervals open on the left and closed on the right.

Keep 25%, 50%, 100% snapshots for each layout. Focal cap 2,400,000 GP calls
per layout, half per region, and 40 minutes total on one worker, one numerical
thread. Run all three levels even if the first two disagree. Stop immediately
on input, geometry (relative error above 1e-10) or score mismatch (absolute
log error above 1e-7). Compare the first 16 feasible quadrature nodes and
the final 16 largest node contributions per region per layout against the
package path. Charge those calls separately.

Gate R uses all six unrounded snapshots. Natural log total and each focal
regional mass must each span at most 0.01. Lower-side mass fraction must
span at most 0.002. All Q16, median and Q84 ranges over both readouts and
all snapshots must be within 2.5% of the coordinate's smallest central
68% width. Require finite positive masses and widths. Unit-test equality,
over-limit values and missing rows. Preserve failures and completed
partitions. A failed or incomplete focal reference stops the study as
**inconclusive**. No retries, extra budgets or choosing a preferred layout.

Seal the result before any comparison. Assess the proposed two-peak rule
only with a passing reference. Both sides need 5% mass, an interior maximum
and the two split-adjacent bins below 10% of the smaller maximum. Both
readouts, both layouts and both widths (0.0005 and 0.00025) must agree.
A conflict leaves morphology unresolved. This is conditional on the fitted
model and data. It is separate from the sampling diagnostics.

## Conditional stage only

Only if case 0 passes, resolve cases 1 through 8 in order, with 125,000
calls per M1 layout and 1,200,000 per M2 layout, whole support and the
same total-mass and interval tests. Omit unresolved controls from sampling
but retain them in the report. Cap independent score checks at 20,000 calls.
The full study including Stage 1 has 20,220,000 calls and 150 minutes of
elapsed computation, whichever limit comes first. Include setup, checks,
refinement and readouts, excluding development, tests on artificial
functions and preparing the report. One worker and one numerical thread.

For each resolved view in order, run seed sets 0, 1, 2. Seed prefix
[20261216, 705, view index, seed set]. Append 0 for the common scrambled
Sobol search and 1 through 4 for the corresponding B initialization/warmup
streams. For retained draws append the arm ID (B 10, J 11, H 12, J0 13)
then chain index 1 through 4. Use NumPy default_rng. Use that arm order,
skipping J0 for M1. No reference or truth-informed initialization.

Test unchanged B warmup, covariance regularization, symmetric proposals,
invalid moves, preservation of repeats and partial-sweep accounting.
Use the registered 2,048-point search, four 2,000-sweep warmups, 95/5
moves, 50/50 H and 50,000 charged GP calls per fit inclusive of shared
preparation. Cap attempts at 200,000 proposals including preparation.
No short run may win. At most 96 four-chain fits. Apply the approved
matched-cost test and the first 3,000 complete transitions per chain.
Numerical tolerances are 10% of each reference width for every endpoint
and median, and 0.03 absolute for the focal side probability. Require
agreement against each final readout. Mark a numerical miss only for the
same statistic failing against all applicable references. Keep diagnostic
warnings separate. Require rank-normalized split R-hat at most 1.01 and
bulk and tail ESS at least 400 across coordinates for clean recovery.

Separate two questions on the focal view. For local movement show each
chain's within-side marginal summaries, repeated states and trace segments
during uninterrupted visits. Do not splice disjoint visits into an ESS
series. For exploration across sides show chain occupancies, residence
lengths, crossings in each direction and side-indicator ESS. Only call
sides mode proxies when the reference supports the morphology. Then
require indicator ESS of 100 and bidirectional crossings within at least
three chains for a clean recovery. Local movement cannot certify the
regional weights. These descriptive outputs do not change the thresholds.

Use the linked paired-rescue rules. Require two of three seeds, no reverse
rescue, fixed-length corroboration for mechanism claims, and direct
replication against B on a second M2 with no reverse rescue on any resolved
case to advance J or H. Retain B where consistently clean. Report all
unresolved results. No inference about population coverage or larger run.
