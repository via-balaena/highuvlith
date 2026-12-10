---
description: "The seven stages of every highuvlith simulation — source sampling, pupil, exact mask spectrum, Hopkins/SOCS imaging, film, resist, metrics — with the exactness of each stage stated."
---

# Simulation pipeline

**Status:** ✅ Implemented — exact scalar Hopkins imaging (factorized TCC, exact defocus inside the pupil, per-wavelength TCCs) validated against a direct Abbe sum; vector imaging ✅; flare and the resist stages 🔶 as each stage states · [matrix](capability-matrix.md#core-imaging)

<p class="huv-lead">Every highuvlith simulation runs the same seven stages: a source fills the pupil, an optic defines the transfer function, a mask supplies a complex transmittance, the Hopkins image is formed from a factorized TCC, the film stack modulates intensity in depth, resist chemistry turns dose into a latent image, and metrics quantify the result. This page is for anyone who wants to know what the engine computes at each stage and where it approximates. The optics, mask, film and resist models each have a page of their own; this page owns the imaging stage.</p>

<figure markdown="span">

<picture><source media="(max-width: 600px)" srcset="assets/images/diagrams/pipeline-stages-narrow-light.svg"><img class="huv-no-zoom" src="assets/images/diagrams/pipeline-stages-light.svg#gh-light-mode-only" alt="Seven stage boxes in a row, Source to Metrics, each with its grade chip, and three dashed bypass arrows for LIGA, interference and Talbot curving under the row into the film and resist stages."></picture>
<picture><source media="(max-width: 600px)" srcset="assets/images/diagrams/pipeline-stages-narrow-dark.svg"><img class="huv-no-zoom" src="assets/images/diagrams/pipeline-stages-dark.svg#gh-dark-mode-only" alt="Seven stage boxes in a row, Source to Metrics, each with its grade chip, and three dashed bypass arrows for LIGA, interference and Talbot curving under the row into the film and resist stages."></picture>

<figcaption><strong>Every simulation runs the same seven stages.</strong> Chips are the stage grades from the capability matrix; the bypass paths skip projection optics. <em>Chips copied from the matrix.</em></figcaption>
</figure>

The pipeline is generic over the [`LithographySource`](../crates/highuvlith-core/src/source.rs) and [`OpticalSystem`](../crates/highuvlith-core/src/optics/mod.rs) traits, so every source family and every optic goes through the identical imaging code.

<details markdown="1">
<summary>Flowchart — the same seven stages with the quantity each one hands to the next</summary>

```mermaid
graph LR
    A["Source<br/><i>wavelength, spectral weights,<br/>pupil fill intensity_at(fx,fy)</i>"] --> B["Optical System<br/><i>pupil_function P(f; z, lambda)<br/>refractive / zone plate / Schwarzschild</i>"]
    B --> C["Mask Spectrum<br/><i>rasterize to complex transmittance,<br/>2D FFT — Binary / AttPSM / GrayRect</i>"]
    C --> D["TCC Decomposition<br/><i>adaptive source samples,<br/>TCC = A·Aᴴ, Hermitian eigen / randomized SOCS</i>"]
    D --> E["Aerial Image<br/><i>eigenvalue-weighted sum of coherent<br/>kernel images per focus plane + flare</i>"]
    E --> F["Thin Film<br/><i>transfer matrix,<br/>exact intensity_profile(z)</i>"]
    F --> G["Resist Exposure<br/><i>Dill ABC latent image<br/>(2D depth-averaged or volumetric)</i>"]
    G --> H["PEB + Development<br/><i>Gaussian acid diffusion,<br/>Mack rate, vertical or FMM etch</i>"]
    H --> I["Metrics<br/><i>CD, NILS, contrast,<br/>DOF, EL, sidewall angle</i>"]
```

</details>

<div class="huv-physics huv-physics--single" markdown>

<figure markdown="span">

![Three pupil diagrams: a sigma 0.7 fill at k1 0.40 with the first orders inside the support circle, a matched dipole at k1 0.30 with its zeroth and first order placed symmetrically, and the k1 = 0.25 limit with pole and order on opposite rims; the toy's image cut and contrast sit under each.](assets/images/diagrams/pupil-orders-still-light.svg#gh-light-mode-only)
![Three pupil diagrams: a sigma 0.7 fill at k1 0.40 with the first orders inside the support circle, a matched dipole at k1 0.30 with its zeroth and first order placed symmetrically, and the k1 = 0.25 limit with pole and order on opposite rims; the toy's image cut and contrast sit under each.](assets/images/diagrams/pupil-orders-still-dark.svg#gh-dark-mode-only)

<figcaption><strong>Three pupils, one rule.</strong> A conventional σ 0.7 fill still images at k₁ = 0.40 (the ±1 orders are inside the (1+σ)·NA/λ support circle); a dipole matched to the pitch images at k₁ = 0.30 with two beams; at k₁ = 0.25 pole and order sit on opposite rims and nothing below it prints in one exposure. The resting frame of the animation on the lithography-arithmetic page. <em>Closed form and geometry; not the engine. No model badge.</em></figcaption>
</figure>

<figure markdown="span">

![Four panels: the engine's source-point lattices for a conventional and a dipole fill, the exact mask orders of a 65 nm / 180 nm grating inside the pupil, the first four SOCS kernels with their captured-energy staircase, and the aerial cross-section converging as kernels are added.](assets/images/sim/imaging-socs-anatomy-light.png#gh-light-mode-only)
![Four panels: the engine's source-point lattices for a conventional and a dipole fill, the exact mask orders of a 65 nm / 180 nm grating inside the pupil, the first four SOCS kernels with their captured-energy staircase, and the aerial cross-section converging as kernels are added.](assets/images/sim/imaging-socs-anatomy-dark.png#gh-dark-mode-only)

<figcaption><strong>How one image is built: source points, mask orders, SOCS kernels, partial sums.</strong> 65 nm lines on a 180 nm pitch, F<sub>2</sub> 157.63 nm, NA 0.75, σ 0.7 — the canonical run's scene without flare; kernels are unit-norm in the frequency domain and the staircase shows the truncation; the full sum reproduces <code>compute_aerial_image</code> to 1e-9. <em>Model: Hopkins imaging (factorized TCC/SOCS) ✅ · exact thin-mask spectrum ✅ · illumination pupil fills ✅; thin mask, no flare, no resist.</em></figcaption>
</figure>

<!-- huv-table: stack -->

| Stage | Grade | Dominant approximation | Details page |
|---|---|---|---|
| 1 · Source sampling | ✅ Implemented | adaptive rotated lattice (≤ 0.04 σ, ≳ 200 cells, area-weighted edges); residual contrast error ≲ 0.003 over a KrF σ sweep, ≲ 0.004 on the DMD stepper's lines, ≲ 0.02 at σ ≈ 0.05; Gaussian–Schell coherence → σ heuristic for beam sources | [Stage 1](#stage-1--source) · [Sources](sources/index.md) |
| 2 · Optics pupil | ✅ Implemented (🔶 EUV projection optics) | scalar pupil; exact plane-wave defocus phase in the image-space medium (n = 1 dry, the immersion index otherwise); the EUV projection optics are an isotropic wafer-side pupil | [Stage 2](#stage-2--optics) · [Optical systems](optics.md) |
| 3 · Mask spectrum | ✅ Implemented (🔶 mask model) | exact closed-form thin-mask spectrum on a periodic, commensurate field; Kirchhoff, no mask 3-D | [Stage 3](#stage-3--mask) · [Masks](masks.md) |
| 4 · Aerial image | ✅ Implemented (🔶 flare, narrow-band polychromatic) | exact factorized TCC, truncated by default where the [truncation bound](#truncation-bound) reaches 1e-3; defocus in the pupil per source point; per-wavelength TCCs; flare a uniform fraction of the mean intensity | [Stage 4](#stage-4--aerial-image) |
| 5 · Thin film | ✅ Implemented | 1-D stratified transfer matrix; oblique-TM in-film intensity is the tangential field | [Thin film](processes/thin-film.md) |
| 6 · Resist | 🔶 Simplified (✅ 3-D development) | depth-averaged dose and centre-row develop (2-D path) or separable I_aer × S(z) with 3-D development (volumetric path) | [Stage 6](#stage-6--resist) · [Resist models](processes/resist-models.md) |
| 7 · Metrics | ✅ Implemented | sub-pixel crossings; the process window 🔶 is a constant-threshold resist | [Metrics & process window](metrics-and-process-window.md) |

**Same thing elsewhere:** Rust `AerialImageEngine::with_settings(&source, &optics, grid, settings)` · Python `SimulationEngine(source, optics, mask, grid=…)` · CLI `highuvlith simulate --config examples/sim.toml` · TOML `[source] [optics] [mask] [grid] [process]` · GUI Aerial tab · physics → [Optical systems](optics.md)

</div>

## Stage 1 — Source

**✅ Implemented** — the spectral and pupil model of every family; per-family caveats live on the [source pages](sources/index.md).

The pipeline consumes a deliberately small slice of each source: `wavelength_nm()`, `spectral_weights()` (normalized (λ, w) samples), the pupil fill `intensity_at(fx, fy)`, `bandwidth_pm()`, and the photon density `photon_density_per_mj_cm2()` used for shot noise. Pulse and coherence metadata flow only into the stochastic module: shot-to-shot RMS drives a **live** Gamma-distributed dose-jitter term, and pulse energy × rep rate is **live arithmetic** for `average_power_w`. Fields like electron energy on accelerator sources are stored (inert) or feed wavelength derivation at construction time — see each source page's model-coverage table.

Partial coherence enters through the pupil fill. `sample_source` in [aerial.rs](../crates/highuvlith-core/src/aerial.rs) samples `intensity_at` **adaptively** on a square lattice rotated by atan(1/φ) ≈ 31.7°, one point per cell, with exact area weights where a cell is cut by a source edge; a σ = 0.7 disk becomes ≈ 1 180 points, an x-dipole ≈ 260. The sampled points are inspectable (`AerialImageEngine::source_points`, Python `SimulationEngine.source_points()`) — panel (a) of the figure above shows them. Coherent-beam families map transverse coherence to a Gaussian pupil σ via the Gaussian–Schell heuristic `sigma_from_coherence` — an approximation, documented as such.

<details markdown="1">
<summary>Source sampling in depth — the lattice, the edge rule, the measured residual errors</summary>

The sampler probes σ ∈ [−2, 2]² on a 129² lattice (step 1/32 σ), doubling the square at the same step (up to [−64, 64]², an error beyond) while the fill is lit on its outermost lattice line or not lit inside it at all, zooms (129² lattices) onto the support bounding box (intensity > 10⁻⁴ of the peak, i.e. a Gaussian fill out to 4.3 σ_g) until the support spans ≥ 24 probe cells per axis, then integrates the fill over the cells of a square lattice of side `min(0.04, max(√(area/200), extent/128))` σ, rotated by atan(1/φ) ≈ 31.7°:

- **Uniform or smoothly graded cell** → its midpoint, weighted by the local intensity (the midpoint rule, spectrally accurate for smooth fills).
- **Cell cut by a hard source edge** (disk, annulus or pole boundary) → the intensity centroid of the lit part, weighted by its integrated intensity on 8 × 8 sub-samples, i.e. exact area weights instead of an in/out decision at the cell centre.
- **Peaked fills** (Gaussian FEL/HHG/ICS fills): a graded cell carrying more than 1/200 of the total is split (up to 8 × 8, three levels), so no point carries much more than 1/200 of the intensity.
- **Symmetry:** the lattice is laid out in the box's fundamental domain (octant for a square symmetric box) and mirrored, so symmetric fills get exactly symmetric point sets; cells cut by a mirror line are clipped, each piece a point at its own centroid.

Why rotated: with an axis-aligned grid a whole column of points crosses a straight edge at once — the pupil cutoff of a diffraction order sweeping over the source as σ or the pitch changes, or the σ boundary itself — and results move in steps. On the rotated lattice no row of points is parallel to an axis or a diagonal, so edges pass the points one mirror pair at a time. Measured against fine-quadrature numpy Abbe references, and on the DMD stepper against the exact disk image (`tests/imaging_source_sampling.rs`):

| Sweep | Largest contrast error, default sampling | Before (axis-aligned grid) |
|---|---|---|
| KrF 90/180 nm, NA 0.8, σ 0.60–0.85 (k₁ onset at σ 0.724) | 0.0031, monotone | 0.011 (blip at σ 0.74) |
| 13.5 nm, NA 0.33, Gaussian σ_g 0.05, pitch 36–42 nm | 0.019, monotone | 0.11 (stair steps) |
| 13.5 nm, NA 0.33, disk σ 0.05, pitch 36–42 nm | 0.019, monotone | 0.056 |
| DMD stepper: 400 nm, NA 0.25, 1:1 lines of 1–4 mirrors (pitch 1.08–4.32 µm), disks σ 0.5, 1 and 1.9 | 0.0037 (σ 1.9, 1-mirror lines); 6.2e-3 of the clear field at a pixel (σ 1.9, 3-mirror lines) | — |

Point counts: σ = 0.7 disk ≈ 1180 points, σ = 1 ≈ 2250, annulus 0.5–0.9 ≈ 1310, x-dipole 0.7/0.15 ≈ 260, small disks ≈ 290, Gaussian σ_g ≤ 0.05 ≈ 760. The residual error is ordinary discretization error of either sign, not a bias that the rule removes everywhere: the line-end bias of a fragment-OPC run (F2, NA 0.75, σ 0.6) is 9.9 nm at default sampling, 10.2 nm with the old grid and 10.1 nm converged. `ImagingSettings::source_points_per_axis = Some(n)` replaces the lattice with a plain n × n midpoint grid over the box (weights = sampled intensity, no edge weighting) — use a large n for convergence checks; `Some(1)` = coherent. A source smaller than 10⁻³ of the mask-frequency step collapses to one coherent point at its intensity centroid.

</details>

## Stage 2 — Optics

**✅ Implemented** — scalar pupils with the exact defocus phase; the EUV projection optics are 🔶 Simplified.

<!-- huv-table: stack -->

| Variant | Grade | Dominant approximation | Details |
|---|---|---|---|
| EUV projection optics | 🔶 Simplified | isotropic wafer-side pupil, obscuration size assumed, no anamorphic magnification, no mask 3-D | [Optical systems](optics.md#euv-scanner-projection-optics) |
| Immersion optics | ✅ Implemented | scalar pupil with the medium's defocus phase; polarization via vector mode | [Immersion](optics.md#immersion) |

The optic contributes a complex pupil `P(fx, fy; z, λ)`: magnitude is transmission (apodization, obscuration, mirror reflectivity), phase carries Zernike aberrations plus defocus. The defocus phase is the exact plane-wave (angular-spectrum) form $\Phi_z(\rho) = (2\pi n/\lambda) z (1 - \sqrt{1 - (\mathrm{NA}\rho/n)^2})$ in the image-space medium of index $n$ (1 dry; water $n$ = 1.437 for the 193i immersion preset, which allows NA 1.35) in every optic; the paraxial $\pi z \mathrm{NA}^2 \rho^2/(n\lambda)$ remains available via `paraxial_defocus = true`. EUV scanner projection optics (NA 0.33, and NA 0.55 with a central obscuration) are available alongside the Schwarzschild objective and the zone plate, and reflective optics can optionally carry an angle-dependent multilayer pupil, which under clear-field normalization appears as pupil apodization and phase rather than as a dose change. The engine keeps its own copy of the optics (`OpticalSystem::clone_box`) because it re-evaluates the pupil at every new focus plane and wavelength. The four implementations, the defocus-phase plot and the refractive-below-110-nm honesty rule are on the [optics page](optics.md).

## Stage 3 — Mask

**✅ Implemented** — exact thin-mask spectra on a periodic field; the mask model itself (Kirchhoff, no mask 3-D) is 🔶 Simplified.

[`Mask::rasterize`](../crates/highuvlith-core/src/mask.rs) paints geometric features onto the grid as a complex-amplitude transmittance map: `Binary` chrome is opaque, `AttenuatedPSM` carries `sqrt(T)·exp(iφ)`, alternating PSM is treated as opaque, and `GrayRect` features carry a continuous `sqrt(T)` amplitude for grayscale work. This is the thin-mask (Kirchhoff) approximation — no 3D mask electromagnetics. Coordinates are wafer-scale (post-reduction).

The engine consumes a mask only through its spectrum: `AerialImageEngine::compute(mask, z)` calls `Mask::spectrum(grid, fft)` — closed-form Fourier coefficients for the primitives, so the off-harmonic orders of a grating are exactly zero (panel (b) above) — and images it; **`compute_from_transmittance(&Array2<Complex64>, z)`** Fourier-transforms any raw complex transmittance map on the engine grid (grayscale masks, ILT-optimized maps, external patterns), and **`compute_from_spectrum`** takes a spectrum directly. The simulation field is periodic: a mask is imaged as one period of an infinite array, so periodic patterns must tile the field exactly (field = integer number of pitches) — the [masks page](masks.md) explains commensurate grids.

## Stage 4 — Aerial image

**✅ Implemented** — Hopkins imaging with an exactly factorized TCC, scalar and vector.

<!-- huv-table: stack -->

| Variant | Grade | Dominant approximation | Details |
|---|---|---|---|
| TCC / SOCS image | ✅ Implemented | exact factorized TCC; truncation reported as captured energy and as a bound on its error at any pixel; randomized eigensolver past the dense limit, for a fixed count only | [Abbe / Hopkins](#abbe--hopkins-imaging-with-a-factorized-tcc) |
| Defocus | ✅ Implemented | in the pupil per source point (`Exact`); the legacy `KernelPhase` 🔶 kept for comparison | [Defocus](#defocus--inside-the-pupil-per-source-point) |
| Per-wavelength imaging | ✅ Implemented | `compute_multiwavelength` rebuilds the TCC at every spectral sample | [Spectral imaging](#spectral-imaging) |
| Narrow-band polychromatic | 🔶 Simplified | `compute_polychromatic`: focus shift per sample, TCC at the centre λ | [Spectral imaging](#spectral-imaging) |
| Vector imaging | ✅ Implemented | engine plumbing over `optics::vector` (thin mask, ideal lens, no multiple film reflections) | [Vector imaging](vector-imaging.md) |
| Image normalization | ✅ Implemented | relative intensity (÷ exact clear field); absolute available; dark field stays absolute | [Normalization](#image-normalization-relative-intensity) |
| Flare | 🔶 Simplified | uniform zeroth-order fraction of the mean intensity | [Flare](#flare) |

### Abbe / Hopkins imaging with a factorized TCC

For the sampled source (points $\mathbf s$ in units of $f_c = \mathrm{NA}/\lambda$, weights $w_s$, $\sum w_s = 1$) the image is the incoherent sum of coherent images (Abbe),

```math
\begin{aligned}
I(\mathbf x) &= \sum_{s} w_s\, |E_s(\mathbf x)|^2 , \\
E_s(\mathbf x) &= \mathcal{F}^{-1}\!\left[ P\!\left(\tfrac{\mathbf f}{f_c} {+} \mathbf s; z, \lambda\right) M(\mathbf f) \right](\mathbf x) ,
\end{aligned}
```

equivalently Hopkins' form with the Transmission Cross-Coefficient

```math
\begin{aligned}
\mathrm{TCC}(\mathbf f_1, \mathbf f_2) &= \sum_{s} w_s P(\mathbf f_1{+}\mathbf s) P^{*}(\mathbf f_2{+}\mathbf s) \\
&= (A A^{H})_{\mathbf f_1 \mathbf f_2}, \\
A[\mathbf f, s] &= \sqrt{w_s}\, P(\mathbf f + \mathbf s;\, z, \lambda).
\end{aligned}
```

The engine never forms the TCC entry by entry: it assembles the factor $A$ — one column per source point (in vector mode, `columns_per_source_point` columns per point, filled by `optics::vector::field_columns`) — in parallel, so `TCC = A·Aᴴ` holds exactly. The figure in the Physics Strip above shows every ingredient for the canonical run: the sampled source points, the exact mask orders, the first four kernels and the partial sums converging on the image.

**Mask-frequency support.** Rows of $A$ are all mask orders with $|\mathbf f| \le (1 + \sigma_{\max}) \mathrm{NA}/\lambda$ — an off-axis source point at σ steers orders up to $(1+\sigma)\mathrm{NA}/\lambda$ into the pupil — minus rows no source point steers inside the pupil. This is what lets partially coherent light image pitches between λ/(NA(1+σ)) and λ/NA: a 160 nm pitch at λ = 100 nm, NA 0.5, σ 0.7 images with contrast ≈ 0.48. Pointwise intensities are exact only when the grid Nyquist frequency covers the support, `pixel ≤ λ / (2·NA·(1+σ_max))`; `kernel_diagnostics(z, λ).support_exceeds_nyquist` flags violations. The three-pupil drawing in the Physics Strip is the geometry of the same rule.

<figure markdown="span">

![Aerial-image contrast versus pitch for coherent, sigma 0.4 and sigma 0.8 illumination at 157.63 nm and NA 0.75; each curve drops to zero at its cutoff pitch lambda/(NA(1+sigma)).](assets/images/sim/imaging-resolution-vs-pitch-light.png#gh-light-mode-only)
![Aerial-image contrast versus pitch for coherent, sigma 0.4 and sigma 0.8 illumination at 157.63 nm and NA 0.75; each curve drops to zero at its cutoff pitch lambda/(NA(1+sigma)).](assets/images/sim/imaging-resolution-vs-pitch-dark.png#gh-dark-mode-only)

<figcaption><strong>Partial coherence moves the resolution limit from λ/NA to λ/(NA(1+σ)).</strong> Simulated contrast of 1:1 line/space gratings versus pitch (F<sub>2</sub> 157.63 nm, NA 0.75, conventional illumination, no flare): a coherent point source stops imaging at λ/NA = 210 nm, a partially coherent fill of radius σ keeps imaging down to λ/(NA(1+σ)). <em>Model: Hopkins imaging (factorized TCC/SOCS) ✅; thin mask, no flare.</em></figcaption>
</figure>

Where the light sits inside the pupil matters as much as how much of it there is: moving it to the pupil edge in the direction of the grating puts more of it into two-beam (0, ±1) imaging.

<figure markdown="span">

![Three pupil fills (a filled disk, a ring and two poles on the x axis), the aerial-image cross-sections they give for 65 nm lines on a 130 nm pitch, below the coherent limit lambda/NA of 210 nm, with the dipole giving the deepest modulation, and contrast versus pitch for the three fills.](assets/images/sim/imaging-illumination-shapes-light.png#gh-light-mode-only)
![Three pupil fills (a filled disk, a ring and two poles on the x axis), the aerial-image cross-sections they give for 65 nm lines on a 130 nm pitch, below the coherent limit lambda/NA of 210 nm, with the dipole giving the deepest modulation, and contrast versus pitch for the three fills.](assets/images/sim/imaging-illumination-shapes-dark.png#gh-dark-mode-only)

<figcaption><strong>Off-axis illumination below λ/NA.</strong> F<sub>2</sub> 157.63 nm, NA 0.75, 1:1 lines on a 130 nm pitch (k<sub>1</sub> ≈ 0.31; λ/NA = 210 nm): (a–c) pupil fills of the source (circle = NA), all with outer σ ≤ 0.8 so they share the λ/(NA·1.8) ≈ 117 nm cutoff; (d) aerial-image cross-sections at best focus — moving the light to the pupil edge in the direction of the grating (annular, and most of all the x-dipole) puts more of it into two-beam (0, ±1) imaging and raises the contrast. (e) The same fills across pitch: the dipole gives the highest contrast here, but only for gratings of this orientation — the same pattern rotated by 90° does not get its off-axis benefit. <em>Model: Hopkins imaging (factorized TCC/SOCS) ✅ · illumination pupil fills ✅; no flare, thin mask, no resist.</em></figcaption>
</figure>

### SOCS eigendecomposition

$\mathrm{TCC} = \sum_k \lambda_k u_k u_k^H$ and $I(\mathbf x) = \sum_k \lambda_k |\mathcal F^{-1}[u_k M](\mathbf x)|^2$ (Sum Of Coherent Systems). With $n_f$ the mask frequencies of the support that some source point steers into the pupil and $n_c$ the columns of $A$ that are not all zero, the two dense problems are $n_f \times n_f$ (the TCC) and $n_c \times n_c$ (the Gram matrix):

| Problem | Method (`DecompositionMethod`) |
|---|---|
| `min(n_f, n_c) ≤ 1536` | **Dense**: Hermitian eigendecomposition of the TCC itself as the Gram of the rows of $A$ (`DenseTcc`) when the support's disk holds no more frequencies than $A$ has columns, else of $G = A^H A$ with $u_k = A v_k/\sqrt{\lambda_k}$ (`DenseGram`); where only one of the two is at most 1536 across, that one ([accuracy_target.rs](../crates/highuvlith-core/tests/accuracy_target.rs): a dipole whose disk holds more than 1536 frequencies is made over the 928 it reaches) |
| both larger | With a fixed `max_kernels`: **Randomized** subspace iteration on $A$ (`Randomized`): Gaussian range finder with `max_kernels + 16` columns, 3 power iterations re-orthonormalized after every product, Rayleigh–Ritz; deterministic seed. Error of kernel k ≈ $(\lambda_{l+1}/\lambda_k)^{7}$ relative. Its kernels are approximations, so its sets report no truncation bound and a mirrored mask need not image to the mirrored image: 48 kernels of a σ = 1 disk on a 19.44 µm field (1861 frequencies, 2248 columns) give images 1.1e-4 of the peak apart ([kernel_solvers.rs](../crates/highuvlith-core/tests/kernel_solvers.rs)). Anything else is refused (`LithographyError::AccuracyRequestTooLarge`): an accuracy asked, or every kernel with no count |

The dense Hermitian eigensolver ([math/linalg.rs](../crates/highuvlith-core/src/math/linalg.rs)) is Householder tridiagonalization, a diagonal phase transform to a real tridiagonal, and the implicit QL iteration; it reconstructs the TCC to ~1e-14.

By default each kernel set keeps the fewest leading kernels whose [truncation bound](#truncation-bound) is at most `ImagingSettings::max_truncation_error` (1e-3): every pixel within 1e-3 of the image with every kernel kept, relative to the clear field ([accuracy_target.rs](../crates/highuvlith-core/tests/accuracy_target.rs)). That bounds truncation alone: the source sampling adds its own error, up to 6.2e-3 of the clear field at a pixel on the DMD stepper's lines ([Stage 1](#stage-1--source)). `kernel_energy_fraction` below 1 also keeps kernels until they capture that fraction of $\mathrm{tr}(\mathrm{TCC}) = \lVert A \rVert_F^2$ (default 1.0 asks for nothing). A dense solver meets either request, and a set past the dense limit is refused: the target needs the largest eigenvalue left out, which only a dense solver computes, and with no count the randomized solver would work on every column of $A$. A fixed count instead is `max_kernels` with `max_truncation_error: None`, as `AerialImageEngine::new(…, max_kernels)` sets; a dense solver makes it up to the same limit, and the randomized one past it. `with_settings` refuses a count given with a request, since the count could stop a set short of it at a focus plane built after construction, where no error can be returned. A cut never splits a (near-)degenerate eigenspace — that would break the symmetry of symmetric sources — and eigenvalues below $10^{-12}\lambda_{\max}$ count as zero. Every kernel set reports its **captured energy fraction** $\sum_{k<K}\lambda_k / \mathrm{tr}(\mathrm{TCC})$ and, in `KernelDiagnostics::captured_clear_field`, what the retained kernels image a clear mask to, $\sum_{k<K}\lambda_k \lvert u_k(0)\rvert^2 / \mathrm{TCC}(0,0)$ (1 when every kernel is kept). A σ = 1.9 disk (λ 400 nm, NA 0.25) on an 8.64 µm field keeps 0.912 of the trace with 48 kernels and captures a clear field of 0.944; the default keeps 757 kernels there and a clear field within 1e-3 of 1 ([overfilled_source_sampling.rs](../crates/highuvlith-core/tests/overfilled_source_sampling.rs)). Their limit is imaged exactly by the [incoherent imager](#incoherent-limit). The fraction is a conservative proxy: on a 1.28 µm field (λ 100 nm, NA 0.5, σ 0.7, ≈ 370 support frequencies) 16 / 48 / 128 kernels capture 94 / 97 / 98.9 % of the trace with maximum image errors of 5e-3 / 2e-3 / 1.2e-3 (clear field = 1); the clear-field error is bounded by $\mathrm{tr}(\mathrm{TCC})\cdot(1 - \text{captured})$. Keeping all kernels reproduces the direct Abbe sum to ~1e-12.

**Memory guard.** $A$ holds $n_f \times n_c$ complex entries; above 1 GiB the constructor returns `LithographyError::PupilSamplingTooDense` (its `max` field is the largest support that fits for this source sampling). Coarsen the grid, shrink the field, or reduce `source_points_per_axis`. For a fill much wider than the pupil, [`IncoherentImager`](#incoherent-limit) computes the σ → ∞ limit without a TCC.

### Truncation bound

A kernel set made by a dense solver reports, in `KernelDiagnostics::truncation_error_bound`, a bound on how far any pixel of an image can differ from the image with every kernel kept, for any mask whose transmission is at most 1 in magnitude: the largest eigenvalue left out, $\lambda_K$ for a set of $K$ kernels (in the image's units: divided by the clear field when the image is). The image at a pixel is a quadratic form in the mask spectrum,

```math
I(\mathbf x) = \sum_k \lambda_k \left|\langle \mathbf a_{\mathbf x}, u_k \rangle\right|^2 ,
\qquad a_{\mathbf x}(\mathbf f) = \overline{M(\mathbf f)\, e^{2\pi i \mathbf f\cdot\mathbf x}} / N^2 ,
```

so leaving out the kernels from $K$ on changes it by

```math
\sum_{k \ge K} \lambda_k \left|\langle \mathbf a_{\mathbf x}, u_k \rangle\right|^2
\;\le\; \lambda_K \sum_{k \ge K} \left|\langle \mathbf a_{\mathbf x}, u_k \rangle\right|^2
\;\le\; \lambda_K \lVert \mathbf a_{\mathbf x} \rVert^2
\;\le\; \lambda_K ,
```

by Bessel's inequality (the $u_k$ are orthonormal) and Parseval's theorem: $\lVert \mathbf a_{\mathbf x}\rVert^2 = \sum_{\mathbf f} |M(\mathbf f)|^2/N^4$ is at most the field's mean $|t|^2 \le 1$, whether the spectrum is the DFT of a pixel map (`compute_from_transmittance`) or the exact Fourier-series coefficients of shapes times $N^2$ ([`Mask::spectrum`](../crates/highuvlith-core/src/mask.rs), whose raster route mixes transmissions of magnitude at most 1). Vector imaging has the same form, summed over field columns; flare scales the image by $1 - \varphi$ and adds its average, which for $\varphi$ in [0, 1] widens no difference. Among spectra of unit norm, the class the proof covers, the bound is attained: a spectrum equal to the first eigenvector left out, $M = N^2 \overline{u_K}$, puts exactly $\lambda_K$ into the pixel at the origin, which the truncated set images dark. That spectrum's transmission is above 1 in magnitude somewhere, in every case the test builds, so it is not a mask of $|t| \le 1$, and how close such a mask comes to the bound is unknown. It needs exact eigenpairs, so the two dense solvers report it to rounding (with every kernel kept, it is the largest eigenvalue counted as zero) and the randomized solver reports none. On the DMD stepper (NA 0.25, 400 nm, σ 0.5, 1 and 1.9) every image checked stayed within it ([`tests/truncation_bound.rs`](../crates/highuvlith-core/tests/truncation_bound.rs)); on the 90 images of a 4.32 µm field of 33.75 nm pixels (random mirror patterns and binary and 6 % attenuated lines, 8, 24 and 48 kernels, in focus and 1.6 µm out) it was 2.4 to 175 times the largest difference seen.

### Defocus — inside the pupil, per source point

With `DefocusModel::Exact` (default) the focus plane enters $A$ through $P(\mathbf f + \mathbf s; z)$, i.e. the defocus phase depends on $|\mathbf f + \mathbf s|$, as it physically does. Kernel sets are therefore rebuilt per focus plane (and per wavelength) and kept in a bounded, thread-safe LRU cache keyed by (z, λ) (`kernel_cache_capacity`, default 32; builds run outside the lock so nested Rayon use never deadlocks, and results are bit-reproducible). `compute_through_focus(mask, &[z])` images many planes with one mask spectrum, planes in parallel. The animation below shows the kernels themselves changing with focus.

<figure markdown="span">

<picture><source media="(prefers-reduced-motion: reduce)" srcset="assets/images/sim/anim/socs-focus-still-light.png"><img class="huv-no-zoom huv-anim" src="assets/images/sim/anim/socs-focus-anim-light.png#gh-light-mode-only" alt="Animation through focus from -400 to +400 nm: the exact model's SOCS kernels change shape at every plane and the dipole image keeps its contrast, while the legacy kernel-phase model keeps its in-focus kernels and its contrast collapses and revives; a marker tracks contrast versus focus for both." data-huv-still="assets/images/sim/anim/socs-focus-still-light.png"></picture>
<picture><source media="(prefers-reduced-motion: reduce)" srcset="assets/images/sim/anim/socs-focus-still-dark.png"><img class="huv-no-zoom huv-anim" src="assets/images/sim/anim/socs-focus-anim-dark.png#gh-dark-mode-only" alt="Animation through focus from -400 to +400 nm: the exact model's SOCS kernels change shape at every plane and the dipole image keeps its contrast, while the legacy kernel-phase model keeps its in-focus kernels and its contrast collapses and revives; a marker tracks contrast versus focus for both." data-huv-still="assets/images/sim/anim/socs-focus-still-dark.png"></picture>

<figcaption><strong>Focus changes the kernels, not just the image.</strong> 65 nm lines on a 180 nm pitch, F<sub>2</sub> 157.63 nm, NA 0.75, x-dipole (σ<sub>c</sub> ≈ 0.58), −400 to +400 nm: the exact model rebuilds the kernel set at every plane and the dipole keeps most of its contrast; the legacy KernelPhase model multiplies the in-focus kernels by one on-axis phase per mask frequency and its contrast collapses and revives (thin grey: conventional σ 0.7). <em>Model: defocus / through-focus imaging ✅ (exact phase in the pupil per source point; 🔶 legacy KernelPhase, kept for comparison).</em></figcaption>
</figure>

`DefocusModel::KernelPhase` keeps the fast approximation of the first engine — in-focus kernels times the on-axis paraxial phase $e^{i\pi z \lambda |\mathbf f|^2}$ of each mask frequency. It is exact only for coherent on-axis light; with off-axis illumination it cannot represent two-beam imaging: a symmetric dipole at $\sigma_c = \lambda/(2p \mathrm{NA})$ keeps its contrast through focus almost unchanged (0.89 → 0.88 at 300 nm; exactly for vanishing pole size for p = 150 nm, λ = 100 nm, NA 0.5) while conventional σ = 0.7 drops 0.37 → 0.15, but under `KernelPhase` the dipole contrast collapses to 0.15 already at 100 nm. Use it only for on-axis, near-coherent illumination.

<figure markdown="span">

![Contrast versus focus for 90 nm lines at 180 nm pitch: the exact defocus model decays smoothly, the legacy kernel-phase model shows false contrast revivals; two intensity maps versus focus show the same difference.](assets/images/sim/imaging-defocus-model-light.png#gh-light-mode-only)
![Contrast versus focus for 90 nm lines at 180 nm pitch: the exact defocus model decays smoothly, the legacy kernel-phase model shows false contrast revivals; two intensity maps versus focus show the same difference.](assets/images/sim/imaging-defocus-model-dark.png#gh-dark-mode-only)

<figcaption><strong>Why the defocus fix matters.</strong> Simulated 90 nm lines on a 180 nm pitch (F<sub>2</sub> 157.63 nm, NA 0.75, σ 0.7, no flare) through ±400 nm of focus: the exact model applies the defocus phase inside the pupil for every source point, while the legacy <code>kernel_phase</code> option multiplies each mask frequency by one on-axis phase and predicts Talbot-like contrast revivals that partially coherent illumination washes out. <em>Model: defocus / through-focus imaging ✅ (exact, the default; 🔶 legacy KernelPhase, kept for comparison only).</em></figcaption>
</figure>

The same through-focus sweep, run for a conventional fill and a matched dipole on 90 nm lines, is the animation on the [getting-started page](getting-started.md); its resting frame is below.

<figure markdown="span">

![Best focus of 90 nm lines at 180 nm pitch, F2 157.63 nm, NA 0.75: the aerial image and its cut under conventional sigma 0.7 (contrast 0.59) and under an x-dipole (0.91), with the contrast-against-focus curves of both beside them.](assets/images/sim/anim/through-focus-rest-light.png#gh-light-mode-only)
![Best focus of 90 nm lines at 180 nm pitch, F2 157.63 nm, NA 0.75: the aerial image and its cut under conventional sigma 0.7 (contrast 0.59) and under an x-dipole (0.91), with the contrast-against-focus curves of both beside them.](assets/images/sim/anim/through-focus-rest-dark.png#gh-dark-mode-only)

<figcaption><strong>Best focus, the resting frame of the through-focus animation.</strong> 90 nm lines on a 180 nm pitch at 157.63 nm, NA 0.75: conventional σ 0.7 above, an x-dipole at σ_c ≈ 0.58 below; the curves at right show how each loses contrast with defocus (the animation plays on the getting-started page). <em>Model: defocus / through-focus imaging ✅ · scalar, thin mask, no flare, no resist.</em></figcaption>
</figure>

### Spectral imaging

- **`compute_multiwavelength(mask, z) → Result`** — exact incoherent per-wavelength sum: at every spectral sample $\lambda_i$ the kernels are rebuilt with cutoff $\mathrm{NA}/\lambda_i$ (the optics' `cutoff_frequency(λ_i)`), source points at $\sigma \mathrm{NA}/\lambda_i$, the pupil evaluated at $\lambda_i$, and focus $z$ + `optics.chromatic_defocus(λ_i − λ₀)`; $I = \sum_i w_i I_i$, then flare. This is the honest path for broad or multi-line spectra (HHG harmonic combs, un-monochromatized beamlines). Two widely separated lines reproduce the weighted sum of two single-line engines to 1e-12.
- **`compute_polychromatic(mask, z, source, optics)`** — the narrow-band approximation 🔶, kept for compatibility: center-wavelength kernels, focus shifted by `chromatic_defocus` per sample. Valid for Δλ/λ ≪ 1 (excimer, FEL, monochromatized sources); for the F2 laser it agrees with the exact per-λ sum to < 1e-4.

<figure markdown="span">

![Contrast versus pitch near the resolution limit for a three-harmonic HHG comb: the exact per-wavelength curve lies between the single-harmonic curves, while the narrow-band approximation is identical to the centre harmonic alone.](assets/images/sim/imaging-hhg-comb-light.png#gh-light-mode-only)
![Contrast versus pitch near the resolution limit for a three-harmonic HHG comb: the exact per-wavelength curve lies between the single-harmonic curves, while the narrow-band approximation is identical to the centre harmonic alone.](assets/images/sim/imaging-hhg-comb-dark.png#gh-dark-mode-only)

<figcaption><strong>Honest comb imaging: the exact path images every harmonic, the narrow-band path only the centre one.</strong> A neon HHG source (800 nm driver) filtered to 12.8–14.4 nm keeps harmonics 57, 59 and 61, each with its own cutoff pitch λ<sub>q</sub>/(NA(1+σ)) (grey: each harmonic alone); the exact path rebuilds the TCC at every spectral sample, so the comb image is the weighted sum of the three harmonics' images (q 57 carries most of the filtered flux) and its contrast lies between the single-harmonic curves. The narrow-band path keeps the centre-λ kernels and only shifts focus — with reflective optics (no chromatic focus shift) it is identical to the centre harmonic alone; EUV projection optics NA 0.33, unobscured, no flare, near-coherent Gaussian fill (σ ≈ 0.05). <em>Model: broadband imaging (<code>compute_multiwavelength</code>) ✅ · narrow-band polychromatic (<code>compute_polychromatic</code>) 🔶 (valid for Δλ/λ ≪ 1) · high-harmonic generation ✅ (🔶 power: comb and cutoff exact, driver power assumed).</em></figcaption>
</figure>

### Image normalization (relative intensity)

Aerial images are reported as **relative intensity** by default (`ImageNormalization::ClearField`): the SOCS sum is divided by the exact clear-field intensity of the same illumination, optics, wavelength and focus plane,

```math
\begin{aligned}
I_{\text{rel}}(\mathbf x) &= \frac{I(\mathbf x)}{I_{\text{clear}}}, \\
I_{\text{clear}} &= \mathrm{TCC}(0,0) \\
&= \sum_s \sum_{\text{cols}} |A(\mathbf f = 0; s)|^2 ,
\end{aligned}
```

computed from the DC row of $A$, so the divisor is exact even when the SOCS sum is truncated. With every kernel kept, a clear mask therefore images to 1 before flare for every pupil — apodized, obscured (Schwarzschild, High-NA EUV), zone-plate efficiency $\eta$, or vector with the radiometric factor on (where the raw clear field is ≈ 1.29 for a dipole at NA 0.9). A truncated kernel set images it to `KernelDiagnostics::captured_clear_field` instead (below). For unapodized, unobscured scalar pupils with every source point inside the pupil, $I_{\text{clear}} = 1$ and nothing changes. Absolute radiometry stays available: `clear_field_intensity(z)` returns $I_{\text{clear}}$ and `ImageNormalization::Absolute` skips the division. Spectral sums normalize by $\sum_i w_i I_{\text{clear},i}$ (brighter-transmitting wavelengths weigh more). Dark-field configurations — the pupil blocks the zero order for essentially the whole source, $I_{\text{clear}} = \mathrm{TCC}(0,0) < 1$ % of the brightest mask order $\max_f \mathrm{TCC}(f,f)$ (e.g. near-coherent on-axis light through an obscured pupil) — have no meaningful relative intensity; they stay absolute, `kernel_diagnostics(…).normalized` is `false`, and the CLI prints a warning. The [playground's aerial toy](playground/index.md) uses the same clear-field convention.

### Flare

Uniform stray light 🔶: the image is blended as $I \leftarrow (1-\phi) I + \phi \bar I$ with $\phi$ = the optic's `flare_fraction()` and $\bar I$ the mean intensity. This is a zeroth-order flare model (no point-spread flare kernel).

### Kernel access

`AerialImageEngine::kernels(z) → Arc<KernelSet>` (contract C1) returns the dense n×n frequency-domain kernels (`Fft2D::forward` layout, unit norm), eigenvalues (already divided by $I_{\text{clear}}$ in the default normalization), focus plane, wavelength, and captured energy; `compute(mask, z)` before flare equals $\sum_k \lambda_k |\mathrm{IFFT}(K_k \odot M)|^2$ with those kernels in either normalization mode (pinned by `kernels_reproduce_compute` and `absolute_mode_is_relative_times_clear_field`). Python exposes the same set as `SimulationEngine.kernels(focus_nm)` and `kernel_eigenvalues()`; panel (c) of the Physics-Strip figure is drawn from them.

<details markdown="1">
<summary>Performance — release-build timings of the imaging engine</summary>

`cargo bench -p highuvlith-core` (`benches/aerial_benchmark.rs`), 20 kernels, F2 157.63 nm / σ 0.7 / NA 0.75 on 2 nm pixels ("VUV") or 13.5 nm / σ 0.7 through the NA 0.33 Schwarzschild on 1 nm pixels ("EUV"); measured on a shared multi-core workstation, so treat as ±20 %:

| Operation | 128² | 256² | 512² |
|---|---|---|---|
| Engine creation, VUV (source sampling + in-focus kernels) | 0.60 ms | 1.9 ms | — |
| Engine creation, EUV (349 mask frequencies × 1176 source points at 256²) | 3.6 ms | 24 ms | — |
| One image, cached kernels, VUV | 0.56 ms | 2.7 ms | 21 ms |
| One image, cached kernels, EUV | — | 3.0 ms | — |
| 21-plane focus sweep, exact defocus, kernels rebuilt per plane (VUV / EUV) | — | 34 ms / 307 ms | — |
| 21-plane focus sweep, legacy `KernelPhase` (VUV) | — | 28 ms | — |
| Exact per-λ imaging, 5-line comb, kernels rebuilt per line (EUV) | 11 ms | 97 ms | — |

The adaptive sampler costs ≈ 0.3 ms per engine; images from cached kernels are unaffected by the source-point count. Until 2026-12-08 the solver rule, unchanged since this table was committed, sent the EUV 256² kernel sets, and the comb's at 12.2 nm, to the randomized solver; a dense solver makes them now, and these rows have not been measured again.

</details>

### Vector imaging

`ImagingModel::Vector(settings)` fills the columns of $A$ with the image-side field components of every mutually incoherent polarization state from [`optics::vector`](../crates/highuvlith-core/src/optics/vector.rs), so $A A^H$ sums $|E_x|^2 + |E_y|^2 + |E_z|^2$ over states; identically zero columns (the second TE/TM state at off-axis source points) are dropped before the decomposition. The engine copies `optics.reduction()` into `VectorSettings::reduction`, requires `image_index` to equal the optics' immersion index (inherited when left at 1.0; one medium for the defocus phase and the fields), and calls `VectorSettings::validate(NA)`. The engine side is plumbing (tested: unpolarized = mean of X and Y states; → scalar at NA 0.1; clear field = 1 with the radiometric factor on); the physics is that module's, graded ✅ Implemented in the matrix with its approximations stated on the [vector imaging page](vector-imaging.md): thin mask, ideal lens without a Jones pupil, no multiple film reflections.

### Incoherent limit

When the illumination overfills the pupil (σ ≫ 1), the Hopkins TCC of a uniform disk of radius σ is $\mathrm{TCC}(0,0) H(f - f')$, with $H$ the optical transfer function, for every pair of mask frequencies with $|f|, |f'| \le (\sigma - 1) \mathrm{NA}/\lambda$; as σ → ∞ the image tends to the incoherent one, which [`incoherent::IncoherentImager`](../crates/highuvlith-core/src/incoherent.rs) computes directly:

```math
I(\mathbf x) = \sum_{\mathbf g} T(\mathbf g)\, H(\mathbf g; z, \lambda)\, e^{2\pi i\, \mathbf g\cdot\mathbf x},
\qquad
H(\mathbf g) = \frac{\int P(\boldsymbol\rho + \mathbf g/f_c)\, P^*(\boldsymbol\rho)\, d^2\rho}{\int \lvert P(\boldsymbol\rho)\rvert^2\, d^2\rho},
```

with $T$ the spectrum of the intensity transmittance $\lvert t\rvert^2$. $H$ is computed per focus plane and wavelength by Gauss–Legendre quadrature over the lens where the pupil and its shifted copy overlap, each half of the lens mapped so its curved edge is a coordinate line; the order doubles from 16 until two orders agree to 1e-10 (up to 256), and the last change is reported. The rule does not split the lens at edges inside the pupil's rim: for the Schwarzschild objective's obscured pupil (ε 0.25 and 0.3) the order reaches 256 without converging and $H$ is within 1e-3 of the annulus's closed form (`tests/incoherent_imaging.rs`). A clear mask images to 1 (within 1e-12). The source contributes its wavelength and spectrum; its fill is not used. Masks of transmittance 0 or 1 only (`compute`, `compute_through_focus`, `compute_multiwavelength`); any other pattern, such as the time average of DMD frames, goes in as an intensity map (`compute_from_intensity`), read as constant over each pixel. No flare is added. Spectral sums weigh each line by the pupil's transmission at its wavelength, as the engine's do (`spectrum_weighs_each_line_by_the_pupil_transmission`). At finite σ the Hopkins image still cuts off the mask orders beyond $(1+\sigma) \mathrm{NA}/\lambda$, which this one does not: for the 1-mirror DMD grating at 400 nm the exact image of a uniform disk differs from it by more than 0.01 (relative intensity, at some pixel) at σ = 8 and by less than 1e-3 at σ = 512 (`tests/overfilled_source_sampling.rs`). The [DMD stepper preset](optics.md#dmd-maskless-stepper)'s projector cone, σ ≈ 11.76, is past the memory guard on a 4.32 µm field at 400 nm; for gratings of lines of 1 to 4 mirrors, its exact disk image has contrasts, between the line's and the space's centres, 0.001 to 0.007 above this limit's, and no pixel differs by 0.013 or more (`tests/dmd_stepper.rs`).

## Stage 5 — Thin film

**✅ Implemented** — the Macleod transfer-matrix stack; details on the [thin-film page](processes/thin-film.md).

[`FilmStack`](../crates/highuvlith-core/src/thinfilm.rs) implements the 2×2 characteristic-matrix method for absorbing multilayers between superstrate and semi-infinite substrate: reflectance at arbitrary incidence for TE/TM/unpolarized light, and the **exact** in-film intensity `intensity_profile()` that propagates the tangential fields layer by layer — standing waves, absorption and every interface reflection (for oblique TM it returns the tangential-field intensity |U|², a documented approximation). The legacy `standing_wave()` combines only the stack-top reflection with single-layer propagation and is kept because the MNSL module depends on its numbers. Standing-wave minima are spaced λ/(2n). The figure below follows one exposure from the aerial image through the film into the resist and out of the developer.

<figure markdown="span">

![Five panels along the process pipeline for one exposure: the aerial image of 150 nm lines, the standing-wave exposing intensity through the resist, the banded latent image, the same image smoothed by the bake, and the developed profile at 30 s with fast-marching isochrones and the level-set front.](assets/images/sim/process-pipeline-strip-light.png#gh-light-mode-only)
![Five panels along the process pipeline for one exposure: the aerial image of 150 nm lines, the standing-wave exposing intensity through the resist, the banded latent image, the same image smoothed by the bake, and the developed profile at 30 s with fast-marching isochrones and the level-set front.](assets/images/sim/process-pipeline-strip-dark.png#gh-dark-mode-only)

<figcaption><strong>One exposure, five stages.</strong> 150 nm lines on a 300 nm pitch at 157.63 nm, NA 0.75, σ 0.7 in 150 nm of resist on Si, 24 mJ/cm²: (a) the aerial image; (b) the exposing intensity S(z) = (n<sub>r</sub>/n<sub>0</sub>)|E(z)|² with its λ/2n standing wave; (c) the banded latent image; (d) after the 20/10 nm Gaussian bake; (e) development at 30 s with surface inhibition (rate ratio 0.3, 15 nm) — fast-marching isochrones and the level-set front. The default resist is illustrative and low-contrast. <em>Model: Hopkins imaging ✅ · thin-film transfer matrix ✅ · volumetric exposure 🔶 · post-exposure bake ✅ · 3D development (fast marching) ✅ · 3D development (level set) ✅ (🔶 first-order front).</em></figcaption>
</figure>

## Stage 6 — Resist

**🔶 Simplified** — two exposure paths, depth-averaged and volumetric; the 3-D development solvers are ✅ Implemented.

<!-- huv-table: stack -->

| Variant | Grade | Dominant approximation | Details |
|---|---|---|---|
| Resist (2-D) | 🔶 Simplified | depth-averaged dose; centre-row vertical develop | [Resist models](processes/resist-models.md) |
| Resist (volumetric) | 🔶 Simplified | separable I_aer × S(z); lateral-mean bleaching; 3-D development ✅ | [Volumetric exposure](processes/volumetric-exposure.md) |

The **depth-averaged 2-D path** ([resist models](processes/resist-models.md)) applies Dill exposure with a single Beer–Lambert coupling scalar (no z-resolved dose), separable-Gaussian PEB acid diffusion, and Mack (or threshold) development that etches only the centre row vertically — no lateral front, no sidewall profile:

```math
\begin{aligned}
m(x,y) &= e^{-C \cdot \mathrm{dose} \cdot I_{\mathrm{eff}}}, \\
R(m) &= R_{\max}\frac{(a{+}1)(1{-}m)^n}{a + (1{-}m)^n} + R_{\min}, \\
a &= \frac{n+1}{n-1}(1-m_{th})^n
\end{aligned}
```

(with an explicit n → 1 singularity guard falling back to linear interpolation). The **volumetric path** ([volumetric exposure](processes/volumetric-exposure.md)) builds the full (x, y, z) latent image under a separable approximation, $I(x,y,z) = I_{\mathrm{aer}}(x,y; d_0 + z/n_r) \times S(z)$, where the lateral aerial image is refocused paraxially into the resist and $S(z)$ is the exact transfer-matrix `intensity_profile` — so standing waves are counted once, exactly; bleaching is split-step Dill with the laterally averaged PAC, and development is a per-column threshold, a 3-D fast-marching etch front or a level-set moving boundary, each with a frozen rate field during develop.

## Stage 7 — Metrics

**✅ Implemented** — sub-pixel CD, ILS, NILS and MEEF; the dose-aware process window is 🔶 Simplified.

[metrics.rs](../crates/highuvlith-core/src/metrics.rs): threshold-crossing CD with sub-pixel interpolation (`measure_cd`, `measure_cd_2d`), `nils` (normalized image log-slope), `image_contrast`, `mtf_from_image`, and volumetric follow-ons `cd_at_z`, `sidewall_angle_deg`, `aspect_ratio`. [process.rs](../crates/highuvlith-core/src/process.rs) sweeps dose × focus for Bossung curves, DOF and exposure latitude with a constant-threshold resist. Both are documented on the [metrics and process-window page](metrics-and-process-window.md).

## Model coverage

The imaging engine's own settings (`ImagingSettings` in Rust; keyword arguments of `SimulationEngine` in Python):

| Field | Unit | Consumed by | Status |
|---|---|---|---|
| `max_kernels` | count | a fixed SOCS truncation, with no accuracy target (default `usize::MAX`: none) | live |
| `max_truncation_error` | image units | accuracy target: the fewest kernels whose truncation bound is at most it (default `Some(1e-3)`) | live |
| `kernel_energy_fraction` | 0–1 | keep kernels until they capture this fraction of the eigenvalue sum (default 1.0 asks for nothing); with a target too, the set meets both | live |
| `source_points_per_axis` | count | plain n × n midpoint grid instead of the adaptive lattice; `1` = coherent | live |
| `defocus_model` | enum | `Exact` (default) or the legacy `KernelPhase` 🔶 | live |
| `imaging_model` | enum | `Scalar` or `Vector(VectorSettings)` | live |
| `kernel_cache_capacity` | count | LRU cache of kernel sets per (focus, λ), default 32 | live |
| `normalization` | enum | `ClearField` (default) or `Absolute` | live |

## Usage

### Rust and Python

The engine precomputes the kernels once; every focus plane, dose or mask afterwards reuses them.

<!-- verify-example -->
```rust
use highuvlith_core::aerial::AerialImageEngine;
use highuvlith_core::mask::Mask;
use highuvlith_core::optics::ProjectionOptics;
use highuvlith_core::source::VuvSource;

let source = VuvSource::f2_laser(0.7)?;
let optics = ProjectionOptics::new(0.75)?;
let mask = Mask::line_space(65.0, 180.0)?;
let grid = mask.commensurate_grid(256, 1.0)?;
let engine = AerialImageEngine::with_settings(&source, &optics, grid, Default::default())?;
let d = engine.kernel_diagnostics(0.0, engine.wavelength_nm())?;
let image = engine.compute(&mask, 0.0);
println!(
    "{} kernels capture {:.4} of the TCC trace from {} source points; contrast {:.3}",
    d.num_kernels,
    d.captured_energy_fraction,
    engine.source_points().len(),
    engine.image_contrast(&image)
);
```

<!-- verify-example -->
```python
import highuvlith as huv

source = huv.SourceConfig.f2_laser(0.7)
optics = huv.OpticsConfig(numerical_aperture=0.75)
mask = huv.MaskConfig.line_space(65.0, 180.0)
engine = huv.SimulationEngine(source, optics, mask, grid=mask.commensurate_grid(256))
d = engine.imaging_diagnostics()
image = engine.compute_aerial_image(focus_nm=0.0)
print(f"{d['num_kernels']} kernels capture {d['captured_energy_fraction']:.4f} of the TCC trace "
      f"from {d['num_source_points']} source points; contrast {image.image_contrast():.3f}")
```

???+ success "Output"

    ```text
    9 kernels capture 1.0000 of the TCC trace from 1176 source points; contrast 0.455
    ```

### CLI and TOML

`highuvlith simulate --config examples/sim.toml` runs the same stages from a TOML file; the `[source]`, `[optics]`, `[mask]`, `[grid]` and `[process]` tables map one-to-one onto the stages above, and `[imaging]` carries the engine settings of the coverage table (`max_kernels`, `max_truncation_error`, `kernel_energy_fraction`, `defocus_model`, the `[imaging.vector]` sub-table). Keys are documented on the [configuration page](configuration.md); the transcript of the canonical run is on the [CLI page](cli.md).

## Limits

- **Thin mask everywhere.** No mask 3-D / EMF: every order leaves the mask with the illumination's amplitude and phase.
- **Flare is a constant fraction** of the mean intensity, not a point-spread kernel.
- **Scalar imaging is 🔶 at NA ≳ 0.8** — switch to [vector mode](vector-imaging.md), which is exact for the thin mask and an ideal lens.
- **The field is periodic.** A mask is imaged as one period of an infinite array; incommensurate pitches alias.
- **Focus inside the resist** uses the volumetric path's paraxial z/n mapping, not the pupil's medium index.
- **Resist chemistry is simplified** on both paths: no z-resolved dose on the 2-D path, a separable latent image on the volumetric one, frozen rate fields during development.

<details markdown="1">
<summary>Validation — 29 tests pin the claims on this page</summary>

| Claim | Test | Tolerance |
|---|---|---|
| With every kernel kept, the SOCS image equals an independent direct Abbe summation (no support truncation, no eigendecomposition), in focus and defocused, for conventional (dense-TCC path), dipole (Gram path) and annular illumination with coma + spherical on an attenuated PSM | `socs_equals_abbe_*` ([imaging_validation.rs](../crates/highuvlith-core/tests/imaging_validation.rs)) | ≤ 1e-8 relative (measured 2e-16 – 7e-15) |
| Dense-TCC, Gram and randomized paths agree | `test_all_decomposition_paths_agree`, `test_truncated_randomized_matches_dense_leading_pairs` | randomized within its theoretical bound |
| σ = 0.7 resolves a pitch between λ/(NA(1+σ)) and λ/NA; coherent light and pitches below λ/(NA(1+σ)) give a uniform image | `partial_coherence_resolves_beyond_coherent_cutoff` | contrast ≈ 0.48 / < 1e-9 |
| Off-axis depth of focus: a matched dipole is focus-invariant, the legacy KernelPhase misstates it | `dipole_two_beam_imaging_is_focus_invariant`, `legacy_kernel_phase_misstates_off_axis_depth_of_focus` | — |
| Coherent grating image equals $\lvert c_0 + (c_1 e^{i2\pi x/p} + c_{-1} e^{-i2\pi x/p}) e^{i\Phi_z}\rvert^2$ with the exact defocus phase | `test_coherent_three_beam_image_closed_form` ([analytical_validation.rs](../crates/highuvlith-core/tests/analytical_validation.rs)) | 1e-12 pixel by pixel |
| Clear field is unity at any defocus; images are non-negative; symmetric mask and source give a symmetric image; defocus is symmetric for aberration-free optics; the non-paraxial phase reduces to the paraxial one at low NA | `clear_field_is_unity_at_any_defocus`, `images_are_non_negative`, `symmetric_mask_and_source_give_symmetric_image`, `defocus_is_symmetric_for_aberration_free_optics`, `nonparaxial_defocus_reduces_to_paraxial_at_low_na` | ≤ 3e-3 at NA 0.1 |
| Immersion resolves a 90 nm pitch at 193 nm that dry NA 0.93 cannot; the water defocus phase reproduces the closed-form coherent image; NA ≥ n is rejected; vector mode inherits the immersion index | `immersion_resolves_a_pitch_dry_optics_cannot`, `immersion_defocus_uses_the_medium_index`, `engine_rejects_na_above_the_medium_index`, `vector_imaging_inherits_the_immersion_index` ([imaging_optics_presets.rs](../crates/highuvlith-core/tests/imaging_optics_presets.rs)) | 1e-12 |
| NA 0.55 (obscured) resolves an 18 nm pitch NA 0.33 cannot; obscured pupil + on-axis light is dark field (absolute); clear field = 1 for apodized / Schwarzschild / obscured High-NA / zone-plate pupils with $I_{\text{clear}}$ matching an independent $\sum_s w_s\lvert P(s)\rvert^2$ | `high_na_resolves_a_pitch_below_the_nxe_limit`, `obscured_pupil_with_on_axis_light_is_dark_field`, `lossy_pupils_image_a_clear_field_to_exactly_one` | 1e-12 |
| The per-λ sum equals the weighted sum of single-line engines; narrow-band per-λ matches `compute_polychromatic` | `multiwavelength_equals_weighted_sum_of_single_line_engines`, `narrow_band_multiwavelength_matches_polychromatic` | 1e-12 / < 1e-4 |
| Contract C1: `compute` equals the kernel sum in both normalization modes | `kernels_reproduce_compute`, `absolute_mode_is_relative_times_clear_field` | 1e-12 |
| Through-focus batches equal single calls; concurrent use is deterministic; the 1 GiB memory guard fires | `through_focus_batch_matches_single_calls`, `concurrent_use_is_deterministic`, the `PupilSamplingTooDense` test | bit-identical |
| Source sampling error against fine-quadrature Abbe references over σ and pitch sweeps, and against the exact disk image on the DMD stepper | [tests/imaging_source_sampling.rs](../crates/highuvlith-core/tests/imaging_source_sampling.rs) | ≤ 0.0031 (KrF σ sweep), ≤ 0.019 (σ ≈ 0.05 pitch sweeps), monotone; 0.0037 in contrast and 6.2e-3 at a pixel (DMD stepper) |
| Gram/products vs naive; eigen-reconstruction on random, degenerate, diagonal, block-coupled and rank-deficient-with-noise matrices; randomized eigenpairs on a known decaying spectrum | [math/linalg.rs](../crates/highuvlith-core/src/math/linalg.rs) unit tests | ~1e-14 reconstruction |
| Standing-wave node spacing λ/(2n); Fresnel reflectance, Brewster angle, quarter-wave AR | `test_intensity_profile_standing_wave_period`, the analytical validation suite, property-based tests | analytic |

</details>

<details markdown="1">
<summary>Changes — behaviour that differs from the first engine, with the audit-log entries</summary>

Every item is recorded in the [capability matrix's change log](capability-matrix.md#audit-log).

- **Mask-frequency support.** Up to v1 the support stopped at NA/λ, which made the whole $k_1 < 0.5$ partial-coherence regime impossible: a 160 nm pitch at λ = 100 nm, NA 0.5, σ 0.7 imaged with contrast 0 and now images at ≈ 0.48.
- **Defocus.** The first engine applied one on-axis paraxial phase per mask frequency; it survives as the opt-in `DefocusModel::KernelPhase` (see the defocus figures above).
- **Eigensolver.** nalgebra 0.33's complex `SymmetricEigen` returned an orthonormal but wrong eigenbasis on defocused TCCs (reproducing the TCC only to ~1e-5) and is not used; the in-tree Hermitian solver reconstructs it to ~1e-14.
- **Source sampling.** The axis-aligned source grid produced a spurious +0.013 contrast blip at σ = 0.74 in a KrF σ sweep (reference 0.0035) and stair steps in near-coherent pitch sweeps; the rotated lattice removes them (table in "Source sampling in depth"). The rotated lattice costs ≈ 20 % more source points, so kernel builds are ≈ 20–25 % slower than before it; engine creation was 0.28 / 1.49 ms (VUV) and 2.9 / 20.0 ms (EUV) at 128² / 256² before the change.
- **Dipole.** `IlluminationShape::Dipole` rendered a single pole before 2026-09-30; dipole results computed before the fix used one pole.
- **The v1 engine** (31×31 source grid, in-pupil support only, deflated power iteration) took 0.06 / 1.7 ms to create and 0.61 / 6.2 ms per image at 128² / 256² (VUV) — faster to build at 128² only because it kept 5 mask frequencies where the physics needs 13; the per-image speed-up of the current engine comes from the batched, row-pruned FFT.

</details>

## References

- H. H. Hopkins, "On the diffraction theory of optical images," *Proc. R. Soc. Lond. A* **217**, 408–432 (1953).
- N. Cobb, "Fast optical and process proximity correction algorithms for integrated circuit manufacturing," PhD thesis, UC Berkeley (1998) — SOCS decomposition.
- N. Halko, P.-G. Martinsson, J. A. Tropp, "Finding structure with randomness: probabilistic algorithms for constructing approximate matrix decompositions," *SIAM Review* **53**(2), 217–288 (2011) — randomized range finder.
- F. H. Dill et al., "Characterization of positive photoresist," *IEEE Trans. Electron Devices* **22** (1975).
- C. A. Mack, "Development of positive photoresists," *J. Electrochem. Soc.* **134** (1987).
- H. A. Macleod, *Thin-Film Optical Filters*, 4th ed. — characteristic matrices.

**Read next:** [Optical systems](optics.md) · related: [Vector imaging](vector-imaging.md) · [Masks](masks.md) · [Processes](processes/index.md) · [matrix rows](capability-matrix.md#core-imaging)
