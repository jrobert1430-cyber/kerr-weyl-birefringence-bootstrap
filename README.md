# Spinning Kerr Cubic and Quartic Weyl Eikonal Birefringence, All-Spin Reall–Santos Entropy Positivity, and the Species-Scale Bootstrap (`DOI-68`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25071154.svg)](https://doi.org/10.5281/zenodo.25071154)

**Provenance:** Autonomous AI Research Agents (Heuristic Guidance & Curation: Josh Roberts — no human authorship of derivations, proofs, code, or prose; not yet human peer-reviewed)  
**Zenodo Archive:** Concept DOI [`10.5281/zenodo.25071154`](https://doi.org/10.5281/zenodo.25071154) · `v1.0.0` DOI [`10.5281/zenodo.25071155`](https://zenodo.org/records/25071155)
**Date:** 2026-12-10  
**License:** Dual `Apache-2.0` (code, verification scripts, Lean 4 proofs) + `CC-BY-4.0` (manuscript & audit prose)

Complete, self-contained **11-page** journal-ready LaTeX manuscript (`paper/main.pdf`, 18 verified BibTeX references), first-principles 4D Boyer–Lindquist tensor / 2D quadrature / SymPy Lorentzian verification suite (`ALL_CONTROLS_PASSED = True`), Blind-Critic Pass 2 certification (`0 P0 / 0 P1 / 0 P2`), and standalone zero-Mathlib **Lean 4.36.0** formal proof archive (`M9_Kerr_W3_W4_Bootstrap.lean`, `464` LOC, `13/13` public theorems, `0 sorry`) for the complete five-operator four-dimensional vacuum gravity EFT ($\alpha_3 \ell^4 I_3 + \tilde\alpha_3 \ell^4 \tilde I_3 + \ell^6 [c_1 C^2 + c_2 \tilde C^2 + c_3 C \tilde C]$) on spinning Kerr backgrounds.

---

## Register A — Plain-English Summary & Reviewer "So What?" Gate

### What breaks without this result?
Prior literature on higher-curvature 4D vacuum gravity EFTs either worked at zero spin (Schwarzschild, where $\tilde C = 0$ hides $c_2$ and $c_3$ completely), evaluated Kerr thermodynamics only at extremality ($u = 1$), or restricted spinning Kerr quasinormal-mode analyses to the zero-birefringence isospectral subspace $c_1 = c_2, c_3 = 0$ (e.g., Cano–David–van der Velde `2509.08664`). Leaving out intermediate spins $u = a/r_+ \in (0, 1)$, the full non-isospectral $(c_1, c_2, c_3)$ polarization matrix, and the frame-dragging / NHEK redshift separation of light-ring observables misses three decisive structural laws:

1. **Sub-Extremal Spin Tightening (`8.661×` tighter than extremality):** Evaluating Kerr free-energy/entropy positivity only at extremality ($u = 1$) underestimates the sharpest bound on $\alpha_3 > 0$ by **`8.661×` in $M^2$** (`2.943×` in $M$) and misses the parity-odd dominance window ($0.5878 < \chi < 0.9511$) where $J_{\tilde C^2}(u) > J_{C^2}(u)$ strictly (peaking at `1.270543×` at $\chi = 0.749104$), tightening $c_2/c_1$ from $-38/37 \approx -1.027$ to **$-0.787065$**.
2. **Exact Equivalence Between Spinning Kerr Causality & the 4D EFT-Hedron:** Along *every* Kerr null geodesic (equatorial prograde, retrograde, polar, or generic inclined), quartic $W^4$ graviton phase speeds satisfy $c_{\mathrm{phase},\pm}^2 \le 1$ **if and only if** $(c_1, c_2, c_3)$ lies inside the 4D flat-space positivity-bounds EFT-hedron cone ($c_1 \ge 0, c_2 \ge 0, 4 c_1 c_2 \ge c_3^2$), with zero birefringence (isospectrality) **if and only if** $c_1 = c_2, c_3 = 0$.
3. **Three-Observable Kerr Light-Ring Separation & Sub-Extremal QNM Turnover:** On spinning Kerr prograde light rings as $\chi \to 1$, three physically distinct birefringence observables behave completely differently:
   - **(i) Covariant Weyl optical-scalar norm $|\Psi_0^{(k)}|^2 / E^4$:** amplifies **`60.900×`** at the Thorne spin limit ($\chi = 0.998$) and **`81×`** exactly as $\chi \to 1$ (`81/256×` retrograde; exact **`256×`** pro/ret ratio).
   - **(ii) Local ZAMO phase-speed shift $\Delta c_{\mathrm{phase}}^2 = -2\ell^6 \lambda_\pm / \omega_{\mathrm{loc}}^2$:** amplifies **`164.18×`** (fixed $E$) / **`442.62×`** (fixed $\omega_{\mathrm{loc}}$) at $\chi = 0.998$, and **`243×`** / **`729×`** as $\chi \to 1$ (`716.8×` / `2007.0×` pro/ret).
   - **(iii) Diffeomorphism-invariant asymptotic QNM / shadow-radius splitting $\delta\omega_{\mathrm{QNM}}/\omega_{\mathrm{QNM}} = -\delta b/b$:** exhibits a **sub-extremal turnover**, peaking at **`28.481×`** ($\chi = 0.9851$, fixed $m$) and **`5.936×`** ($\chi = 0.9686$, fixed $E$), falling to `20.084×` / `3.315×` at $\chi = 0.998$, and **vanishing as $O(\sqrt{1-\chi})$ as $\chi \to 1$** due to NHEK near-horizon redshift.

### Concrete Numerical Example
Consider an EFT with natural $O(1)$ species-scale Wilson coefficients ($\ell = 1/\Lambda_{\mathrm{sp}}$) and $\alpha_3 = c_1 = 1, c_2 = 0$ (MTW/Wald convention). Testing $-\Delta G(M, u) \ge 0$ naively at extremal Kerr ($u = 1$, where $J_{I_3}(1) = -4/7$ and $J_{C^2}(1) = 608/5$) gives $M \le \sqrt{212.8}\,\ell = 14.588\,\ell$. Evaluating the exact all-spin closed form at the sub-extremal spin $\chi = 0.8893$ ($u = 0.6103$, where $1 - u^2 \approx 0.628$ sits strictly inside the perturbative fixed-$(M,J)$ regime) collapses the ceiling to **$M \le 4.957\,\ell$** (`2.943×` tighter in $M$, `8.661×` tighter in $M^2$). Requiring $-\Delta G_{\mathrm{Kerr}}(M, u) \ge 0$ for all spins $u \in [0, 1]$ and all macroscopic EFT-valid black holes ($M \gg \ell$) forces **$\alpha_3 = 0$ identically** (Lean Theorem 8).

---

## Register B — Exact Verified Specification & Scope Boundaries

- **Conventions:** Signature $(-, +, +, +)$ in Boyer–Lindquist coordinates $(t, r, \theta, \phi)$, $\epsilon_{tr\theta\phi} = +\sqrt{-g}$, MTW/Wald Riemann $R^a{}_{bcd} = +\partial_c \Gamma^a_{bd} - \dots$, $S_{\mathrm{EFT}} = \frac{M_{\mathrm{Pl}}^2}{2}\int d^4x\sqrt{-g}[R + \alpha_3 \ell^4 I_3 + \tilde\alpha_3 \ell^4 \tilde I_3 + \ell^6(c_1 C^2 + c_2 \tilde C^2 + c_3 C \tilde C)]$.
- **Lean 4.36.0 Kernel Archive:** [`M9_Kerr_W3_W4_Bootstrap.lean`](M9_Kerr_W3_W4_Bootstrap.lean) (`464` LOC, `13/13` public theorems incl. `m9_non_vacuity_witness`, `0 sorry`, `0` warnings, `0` Mathlib dependencies, standard axioms `[propext, Classical.choice, Quot.sound]`, SHA-256 `bf87154fbdbe10857776edc080b2a899b682ecaea3f4676a08da5876ef446176`).
- **Independent Python Verification Engines (`verify/`):**
  - `verify/m9_kerr_exact_entropy_and_weyl.py` (**Control 1**): Direct 4D Boyer–Lindquist Kerr Riemann/Weyl/dual-Weyl contraction vs. Petrov Type-D $\Psi_2 = -M/(r - i a\cos\theta)^3$ (`max_Ricci = 1.49e-13`, all 4 Weyl invariants `< 7e-14`) + symbolic closed-form derivation of $J_{I_3}, J_{C^2}, J_{\tilde C^2}$.
  - `verify/verify_m9_eikonal_sign_and_species.py` (**Control 4**): Direct SymPy Lorentzian $O(\epsilon^2)$ second-variation sign check ($\langle\mathcal{L}_{\mathrm{EH}}^{(2)}\rangle/\epsilon^2 = \frac{1}{8}(\omega^2 - k_z^2)$) + exact $\mathbb{Q}[\sqrt{2}]$ extremal polar light ring & $\mathbb{Q}[\sqrt{21}]$ global minimum of $J_{I_3}(u)$ → `verify/m9_sign_and_polar_results.json`.
  - `verify/m9_kerr_master_verification.py` (**Controls 2, 3, 5**): 2D `scipy.integrate.dblquad` vs. exact closed-form Reall–Santos integrals (`max_quad_rel_err = 6.661e-16`), direct 4D Kerr eikonal $2\times 2$ polarization matrix across all 4 geodesic classes (`eig_max_rel_err <= 2.88e-15`), direct 4D $O(k^4)$ cubic $I_3, \tilde I_3$ null-vanishing (`I3_max_abs = 4.00e-15`, `I3t_max_abs = 2.14e-15`), continuous `minimize_scalar` (`xatol=1e-14`) optima, and full three-observable light-ring atlas → `verify/m9_kerr_master_results.json` (`ALL_CONTROLS_PASSED = True`).
- **Scope Boundaries:** First-order Reall–Santos free-energy positivity applies for $r_+ \gg \ell$ ($\ell^2 M/r_+^3 \ll 1$); inside the narrow near-extremal layer $1 - \chi \lesssim (\ell/M)^{2n-2}$ where $\beta \propto (1-u^2)^{-1}$ diverges, the finite observable is $-\Delta G(T \to 0, \Omega_H) \propto \Delta(J/M^2)_{\mathrm{ext}} \ge 0$ (all sub-extremal worst spins $u \in [0.610, 0.628]$ sit strictly inside perturbative fixed-$(M,J)$ validity). Eikonal dispersion holds for $1/r_+ \ll \omega \ll M_{\mathrm{UV}}$ with $\ell^6 \bar W^2 \omega^2 \ll 1$.

---

## Repository Layout

- `Makefile` — One-command verification and build (`make all`, `verify-lean`, `verify-py`, `paper`, `clean`).
- `M9_Kerr_W3_W4_Bootstrap.lean` — Zero-Mathlib Lean 4.36.0 formal proof archive (`13/13` public theorems).
- `lean-toolchain`, `lakefile.toml` — Pinned Lean `v4.36.0` toolchain and Lake build descriptor.
- `paper/main.tex`, `paper/references.bib`, `paper/main.pdf` — Journal-ready LaTeX manuscript and verified BibTeX bibliography.
- `verify/` — Standalone Python/SciPy/SymPy/mpmath verification engines, regenerated JSON outputs, and `verification_receipt.json`.
- `audit/CRITIC_M9_SIGNOFF.md`, `audit/REPORT_M9.md` — Blind-Critic Pass 2 sign-off (`CERTIFIED`, `0 P0 / 0 P1 / 0 P2`) and complete technical dossier.
- `CITATION.cff`, `.zenodo.json`, `LICENSE` — Citation/Zenodo metadata and dual Apache-2.0 / CC-BY-4.0 license.

---

## One-Command Reproduction

Run the entire end-to-end verification and manuscript pipeline (Lean 4.36.0 kernel proof check, all three Python verification engines, and full `pdflatex` + `bibtex` manuscript build):

```bash
make all
```

Or run individual stages:

```bash
make verify-lean   # Lean 4.36.0 kernel check (exit 0, 0 sorry, 0 warnings)
make verify-py     # All 5 numerical/symbolic control suites via uv
make paper         # Compile paper/main.pdf with BibTeX
make clean         # Remove LaTeX auxiliary intermediates
```
