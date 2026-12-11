# The hydrogen Lyman-limit drop

Set `include_lyman_limit=True` to include the H I continuum from each
absorber. It is off by default. The full-grid search supports up to four
absorbers with `experimental_multi_absorber=True`.
Its checks use atomic cross sections, instrument kernels, and spectra fitted
with the continuum switched on and off. The DESI production compatibility
comparison uses the lines-only model. [DESI compatibility PR #3](https://github.com/jibanCat/gp_dla_finder/pull/3)

An ionizing photon can eject the electron from neutral hydrogen. A foreground
column $N_{\rm HI}$ removes a fraction of the incident light. Integrating
$dF_\lambda=-F_\lambda n_{\rm HI}\sigma_\lambda\,ds$ gives
$T_\lambda=F_{\rm out}/F_{\rm in}=\exp(-N_{\rm HI}\sigma_\lambda)$.
The two prescriptions below differ in the atomic cross section $\sigma_\lambda$.

![Hydrogen continuum transmission and difference between the cubic and Stobbe models](./_static/figures/lls-drop-comparison.png)

At $\log_{10}(N_{\rm HI}/{\rm cm}^{-2})=17.5$ and 800 Å the cubic
transmission is 0.25981 and the Stobbe transmission is 0.24574. The shaded
band marks the usable ionizing-side pixels of DR16 sightline 0625 at its
published absorber redshift. Over that band the two predictions at the plotted
column density differ by at most 0.12 percentage points in transmission. The
figure shows the intrinsic continuum transmission. The lower panel compares
wavelengths on the ionizing side of both edges. In the 0.01064 Å interval
between their native thresholds the cubic still absorbs and the Stobbe
transmission is one, giving a difference of 86.4 percentage points at this column.

## From the hydrogen atom to the Stobbe cross section

1. **Energy conservation sets the edge.** Let $I$ be the ground-state binding
   energy and $x=I/(h\nu)=\lambda_{\rm rest}/\lambda_0$. For $x>1$ the photon
   has insufficient energy to ionize a ground-state atom. On the ionizing side
   the outgoing electron has kinetic energy $E=h\nu-I$. In atomic units
   ($I=1/2$ hartree) its momentum is $k=\sqrt{E/I}=\sqrt{1/x-1}$.
2. **The dipole matrix element sets the strength.** In the nonrelativistic
   fixed-nucleus Coulomb problem the bound radial state is $u_{1s}=2r e^{-r}$ with $r$ in
   Bohr radii. Electric dipole absorption from $1s$ selects an outgoing
   $p$ wave. Its energy-normalized radial solution is
   $u_{E1}=\sqrt{2/(\pi k)}F_1(-1/k,kr)$, where $F_1$ is the regular Coulomb
   function. For photon energy $\omega=(1+k^2)/2$ in hartrees, the dipole
   absorption law gives

$$
D(k)=\int_0^\infty u_{E1}(r)\,r\,u_{1s}(r)\,dr,\qquad
\sigma=\frac{4\pi^2}{3}\alpha a_0^2\,\omega\,|D(k)|^2 .
$$

3. **The radial integral can actually be evaluated.** Write the Coulomb
   function as $C_1(kr)^2 e^{-ikr}\,{}_1F_1(a;4;2ikr)$, with $a=2+i/k$.
   The resulting integral involves $r^4 e^{-sr}{}_1F_1(a;4;br)$ with
   $s=1+ik$ and $b=2ik$. The Laplace integral with $r^3$ is
   $6s^{a-4}(s-b)^{-a}$. Applying $-\partial/\partial s$ once supplies
   the extra power of $r$. At those $s,b$ the result is
   $12(1+k^2)^{-3}\exp[-2\arctan(k)/k]$. The arctangent comes from the
   complex phase of $1+ik$. The Coulomb normalization gives
   $C_1^2=2\pi(1+k^2)/[9k^3(1-e^{-2\pi/k})]$. Thus

$$
|D(k)|^2=\frac{256}{(1+k^2)^5}
\frac{\exp[-4\arctan(k)/k]}{1-\exp(-2\pi/k)}.
$$

4. **Substitute into the absorption law.** One power of $1+k^2$ cancels
   against $\omega$, leaving $(1+k^2)^{-4}=x^4$. Taking the finite $k\to0$
   limit fixes $\sigma_0$. The result for $0<x<1$ is

$$
\sigma_{\rm Stobbe}=\sigma_0 x^4
\frac{\exp[\,4-4\arctan(k)/k\,]}{1-\exp(-2\pi/k)},\qquad
\sigma_0=\frac{2^9\pi^2\alpha a_0^2}{3\exp(4)}.
$$

This is an analytic evaluation of a specified transition matrix element for
an isolated hydrogen atom in the nonrelativistic electric-dipole model.
The NIST Atomic Spectra Database gives the H I ground-state ionization
wavenumber as 109678.77174307 cm⁻¹. Its reciprocal sets the absorber-rest
vacuum edge to $\lambda_0=911.7534634163922$ Å. The 2022 CODATA
fine-structure constant and Bohr radius give $\sigma_0=6.3043181\times10^{-18}$
cm². Nahar Eq. (28) gives the shape and the rounded numerical threshold,
but its printed prefactor $2^8$ gives half that threshold. Kotelnikov and
Milstein Eq. (5) supplies the $2^9$ normalization.
[NIST H I ionization energy](https://physics.nist.gov/cgi-bin/ASD/ie.pl?spectra=H+I) ·
[Coulomb function](https://dlmf.nist.gov/33.2#ii) ·
[Laplace transform](https://dlmf.nist.gov/13.10#ii) ·
[Stobbe (1930)](https://doi.org/10.1002/andp.19303990604) ·
[Nahar, Eqs. (27)–(29)](https://doi.org/10.3390/atoms9040073) ·
[Kotelnikov and Milstein, Eq. (5)](https://arxiv.org/pdf/1810.08071#page=3) ·
[CODATA constants](https://physics.nist.gov/cuu/Constants/Table/allascii.txt)

## Where the cubic approximation enters

The Kramers expression has a frequency dependence $\nu^{-3}$. The
bound-free Gaunt factor $g_{\rm bf}(\nu)$ corrects its shape. With both shapes
normalized to their own threshold,

$$
\frac{\sigma(\nu)}{\sigma(\nu_0)}
= x^3\frac{g_{\rm bf}(\nu)}{g_{\rm bf}(\nu_0)}
\quad\xrightarrow{\ g_{\rm bf}(\nu)\,\simeq\,g_{\rm bf}(\nu_0)\ }\quad x^3 .
$$

The energy-dependent factor can be read directly from the analytic integral
above by dividing its normalized cross section by $x^3$:

$$
G(x) = \frac{g_{\rm bf}(\nu)}{g_{\rm bf}(\nu_0)}
     = x\,\frac{\exp[4-4\arctan(k)/k]}{1-\exp(-2\pi/k)} .
$$

$G(1)=1$ by continuity. For instance, $G(1/2)=1.18191$. Replacing $G(x)$
by its edge value at every energy drops that dependence. This supplies a
physical interpretation of the cubic prescription used by Prochaska et al. (2010).
The historical cubic curve in the figure uses its upstream 911.7641 Å
edge. The earlier `gpy_dla_detection/voigt_lls.py` sets $\tau_{\rm edge}=1$ at
$N_{\rm HI}=10^{17.2}$ cm⁻², giving
$\sigma_{\rm cubic}=10^{-17.2}x^3$ cm² on the ionizing side. At $x=1/2$,
the cubic shape is $1/8$. The integral above gives
$\exp(4-\pi)/[16(1-e^{-2\pi})]=0.14773839$. Even close to the edge,
writing $\delta=h\nu/I-1$ gives normalized shapes
$1-(8/3)\delta+O(\delta^2)$ and $1-3\delta+O(\delta^2)$ respectively.
At photon energies well above threshold in the nonrelativistic regime, the
analytic cross section scales as $\nu^{-7/2}$ while the cubic prescription
continues as $\nu^{-3}$.
[Kramers and Gaunt factor, Eq. (4)](https://doi.org/10.3390/atoms9040073) ·
[High-energy limit, Eq. (6)](https://arxiv.org/pdf/1810.08071#page=3) ·
[Prochaska et al. (2010), Eq. (1)](https://doi.org/10.1088/0004-637X/718/1/392) ·
[Fumagalli et al., Sec. 3.1](https://arxiv.org/pdf/2009.03322#page=3) ·
[Earlier cubic LLS implementation](https://github.com/jibanCat/gpy_dla_detection/blob/5da483627a272dbd0b3b2da9fcba7816dda43d2b/gpy_dla_detection/voigt_lls.py#L254-L284)

For a continuum-only spectrum, use the cross section at any observed wavelengths:

```python
import numpy as np
from gp_dla_finder import lyman_continuum_cross_section
from gp_dla_finder.lls import LLS_EDGE_ANGSTROM

z_abs = 3.356
wave_obs = (1 + z_abs) * np.array([800.0, LLS_EDGE_ANGSTROM, 920.0])
transmission = np.exp(-(10**17.5) * lyman_continuum_cross_section(wave_obs, z_abs))
```

## Use in a single-absorber fit

```python
from gp_dla_finder import Config, load_model
from gp_dla_finder.finder import Finder

config = Config(
    preset="eboss-lls-checkpoint",
    max_absorbers=1,
    include_lyman_limit=True,
    num_samples=10_000,
    sample_grid="pw14_172_225_10000",
    num_lines=3,
    min_lambda=850.75,
    max_lambda=1250.0,
    lsf_kernel="boss-r2000-7tap",
)
finder = Finder(config, model=load_model("eboss_dr16q_minus_dr12q"))
result = finder.run(spectrum)
```

The raw line and continuum transmissions multiply before one LSF convolution.
The three line terms are Lyα, Lyβ and Lyγ. The column density is linear in
cm⁻² and the public profile takes observed-frame Å. An ionizing continuum is
applied at every eligible wavelength even when the edge falls outside the GP
window. The original absorber-redshift samples and their weights are retained.
Foreground edges usually fall blueward of the default 911.75 Å quasar-rest
cutoff. To measure a drop across the edge, supply data on both sides and a
trained GP that covers the wider blue wavelength window, as in this example.
The DLA occurrence prior and this experimental wavelength window have no
calibration as an LLS probability. Compare log evidences on matched pixels.

## Multiple absorbers

```python
cfg = config.replace(
    max_absorbers=4,
    experimental_multi_absorber=True,
    filter_low_likelihood=False,
    include_lyman_limit=True,
)
fit = Finder(cfg, model=load_model("eboss_dr16q_minus_dr12q")).run(spectrum)
print(fit.ladder.model_labels, fit.ladder.log_evidences, fit.ladder.model_posteriors)
for component in fit.absorber_candidates:
    print(component.grid_z_abs, component.grid_log_nhi, component.lls_edge_coverage)
```

An absorbing screen transmits a fraction $T_i=\exp(-\tau_i)$. For two
screens, the spectrum before the detector contains $F T_1 T_2$. On a locally
flat continuum the continuum-normalized detector model is $K*(T_1 T_2)$.
Broadening both profiles separately would give $(K*T_1)(K*T_2)$.
The difference is the covariance of the two transmissions over the same
instrumental footprint. It can be large when narrow features overlap.
The Finder retains its pixel-space GP approximation for the incident flux and
its existing native sampling. All fitted absorbers share the same padded grid;
masking follows the instrumental convolution.
[Ho et al., equation 40](https://arxiv.org/html/2003.11036) ·
[Bolton & Schlegel, equation 16](https://doi.org/10.1086/651008)

With multiple absorbers, `multi_absorber_convolution="auto"` selects the joint
rule for both lines-only and continuum-enabled fits. Set
`multi_absorber_convolution="legacy"` to reproduce historical DESI broadening.
Single-component and unbroadened fits have no ordering ambiguity. The full
ladder uses one seeded sequential-resampling stream. The historical
`min_z_separation_kms=3000` guard rejects pairs whose raw redshift difference
satisfies `abs(Δz) < 3000/c` (about 0.0100). Its proposal and model
penalties follow the [pinned reference](https://github.com/jibanCat/desi_gpy_dla_detection/blob/d5b306e6e2c8d89cdb38a6201b690557f2798f28/gpy_dla_detection/dla_gp.py#L457-L600).
An exhausted rung and the unattempted higher rungs have NaN log evidence.
Extended FITS and structured JSON record joint broadening in
`GPDLF_EXPERIMENTAL` as `joint_lsf`.
The structured catalogue carries each rung and the winning multiplicity.

## Reading the coverage flag

For each reported candidate, `lls_edge_coverage` compares the observed
edge $E=\lambda_0(1+z_{\rm abs})$ with the real, unmasked
wavelengths supplied to the likelihood. A pixel centered exactly on the edge
uses the threshold cross section and counts on the ionizing side.

| Value | Likelihood pixels | What the spectrum samples |
| --- | --- | --- |
| `both_sides` | At least one $\lambda\leq E$ and one $\lambda>E$ | Both sides of the drop. A masked gap may contain the edge itself. |
| `red_only` | All $\lambda>E$ | Each kept center has zero intrinsic continuum opacity. The LSF can mix blue-side light into a boundary pixel. |
| `blue_only` | All $\lambda\leq E$ | The ionizing-side attenuation is included, with no red-side comparison. |
| `None` | The continuum is off, or no candidate is available | The flag is inapplicable. A skipped run has no candidate row. |

`result.n_lls_edges_bracketed` counts `both_sides` grid points in the **M1
evidence integral**. Divide by `result.n_evaluated` for that sample's coverage
fraction. Adaptive FILTER ordinarily uses the screening prefix for this count.
Additional M1 proposals used only for candidate selection lie outside it. Masked pixels, zero-weight pixels and padding do not count.
The flag records geometry. It imposes no redshift cut or S/N threshold.
The per-candidate flag and per-spectrum count are available on the Python
`Result`. With the switch enabled, extended FITS and structured JSON record
`stobbe-hi-1s-v2` in the `GPDLF_EXPERIMENTAL` run field. The strict legacy
FITS layout omits that field. The enabled
configuration digest includes the profile version. Earlier `stobbe-hi-1s-v1`
results used the 911.7641 Å edge.

For a single absorber, attach a full-grid fit to a FILTER result with
`screened.refined(full_result=exact)`. A scalar-only continuum refinement
also accepts the exact run's evidence fields with `provenance=exact.provenance`.
The recorded `z_qso` must exactly match the screened quasar redshift. The pixel
data, model assets and continuum calibration must also match. If older exact-run
provenance lacks `z_qso`, pass the full exact `Result` or rerun the exact fit to
regenerate its provenance.

## Two SDSS DR16 sightlines

Table 1 of Fumagalli et al. lists a positive sightline and a clear sightline on
plate 10228, MJD 58223. Both are labelled training objects in the paper. We
ran the Finder blind to the absorber label and redshift, using the same native
pixels, 10,000-point grid and eBOSS-trained GP for the two absorber models.
Each fit includes three Voigt lines. The comparison changes only the continuum
switch. The data use the DR16 v5_13_0 coadds with observed wavelengths above
3750 Å, finite flux, positive inverse variance and clear AND_MASK.
[Table 1 and class definitions](https://arxiv.org/pdf/2009.03322#page=8) ·
[SDSS DR16 optical spectra](https://www.sdss4.org/dr16/spectro/spectro_access/)

| Fiber | Paper | Best $z$ with drop | $\ln Z_{\rm lines+drop}-\ln Z_{\rm lines}$ | Edge coverage at best $z$ |
| --- | --- | ---: | ---: | --- |
| 0625 | LLS, $z=3.356$ | 3.32399 | +2.33813 | Both sides |
| 0374 | Clear sightline | 2.93588 | +0.00000159 | Red only |

![DR16 spectra, three conditional GP fits and residuals](./_static/figures/lls-dr16-spectra.png)

The curves show the low-rank GP conditional means for the null model and for
each absorber model at its best grid point. The fits use quasar-rest-frame
850.75–1250 Å. The plot zooms in on the blue end and shows 8 Å inverse-variance
weighted bins. Error bars and residual units use measurement noise in each bin.
On the positive sightline the teal dotted line is the fitted edge and the
purple dash-dot line marks the NIST edge at the published redshift. The added continuum improves the
integrated log evidence, although the fitted redshift falls 0.032 below the
paper value. There are 66 usable pixels blueward of the published edge,
covering 898.07–911.62 Å in the absorber frame. On the clear sightline, the
best candidate's edge falls below the fitted window. The three lines alone
already give $\ln(Z_{\rm lines}/Z_{\rm null})=15.19$ there. These two cases
measure the incremental effect of the continuum. A population completeness,
purity or LLS detection threshold requires separate calibration.

To reproduce the figures, install the package's `sdss` and `plot` extras
and supply the two original `spec-10228-58223-0625.fits` and
`spec-10228-58223-0374.fits` lite files. The script verifies their SHA-256
digests before reading the coadds. The JSON records the digests, null and
absorber evidences, fitted redshifts and coverage counts.
[Machine-readable results](./_static/figures/lls-dr16-results.json)

```shell
python tools/plot_lls_drop.py lls-drop-comparison.png
python tools/compare_lls_spectra.py ./fits lls-dr16-spectra.png lls-dr16-results.json
```
