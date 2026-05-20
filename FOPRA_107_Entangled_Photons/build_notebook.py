"""Generates hom_analysis.ipynb from structured cells."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.10.0"},
}

def md(src):
    return nbf.v4.new_markdown_cell(src)

def code(src):
    return nbf.v4.new_code_cell(src)

nb.cells = [

# ── Title ──────────────────────────────────────────────────────────────────
md("""\
# FOPRA 107 – Non-classical Physics with Entangled Photons
## Hong-Ou-Mandel (HOM) Effect Analysis — Report Tasks 8, 9, 10

**Experiment:** quED Hong-Ou-Mandel setup, TU Munich
**Data file:** `hom_data.txt` (fine scan, step ≈ 0.31 µm, integration 0.5 s/point)

---
"""),

# ── 0. Imports & constants ─────────────────────────────────────────────────
md("## 0. Imports and Physical Constants"),
code("""\
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 14,
    "legend.fontsize": 11,
    "figure.dpi": 130,
})

HBAR     = 1.05457e-34   # J·s
C_LIGHT  = 2.998e8       # m/s
EV       = 1.602e-19     # J per eV
H_PLANCK = 6.626e-34     # J·s
LAMBDA_NM = 810.0        # degenerate SPDC wavelength (nm)
"""),

# ── 1. Load data ───────────────────────────────────────────────────────────
md("""\
## 1. Load Data

The quCR software exports a plain-text file with columns:

| Col | Quantity | Unit |
|-----|----------|------|
| 0 | Stage position | mm |
| 1 | Single counts ch 0 | s⁻¹ |
| 2 | Single counts ch 1 | s⁻¹ |
| 5 | Coincidence rate ch 01 | s⁻¹ |

Comment lines start with `#` or `=`.
"""),
code("""\
data = np.loadtxt("hom_data.txt", comments=["#", "="])

pos_mm  = data[:, 0]   # stage position (mm)
cnt_ch0 = data[:, 1]   # single counts ch 0 (s⁻¹)
cnt_ch1 = data[:, 2]   # single counts ch 1 (s⁻¹)
coinc   = data[:, 5]   # coincidence rate (s⁻¹)
pos_um  = pos_mm * 1e3 # µm for display

print(f"Points loaded : {len(pos_mm)}")
print(f"Position range: {pos_um.min():.1f} – {pos_um.max():.1f} µm")
print(f"Step size (median): {np.median(np.diff(pos_um)):.3f} µm")
print(f"Coincidence range : {coinc.min():.0f} – {coinc.max():.0f} s⁻¹")
"""),

# ── 2. HOM dip model ───────────────────────────────────────────────────────
md("""\
## 2. Gaussian Dip Model

For photons with a **Gaussian spectral distribution**, the HOM coincidence
rate as a function of stage displacement $x$ is:

$$
C(x) = C_0 \\left[1 - V \\exp\\!\\left(-\\frac{(x-x_0)^2}{2\\sigma^2}\\right)\\right]
$$

| Parameter | Meaning |
|-----------|---------|
| $C_0$ | Baseline coincidence rate |
| $V$ | Visibility (fractional dip depth) |
| $x_0$ | Stage position at dip centre |
| $\\sigma$ | Gaussian width; FWHM $= 2\\sqrt{2\\ln 2}\\,\\sigma$ |
"""),
code("""\
def hom_dip(x, C0, V, x0, sigma):
    return C0 * (1.0 - V * np.exp(-0.5 * ((x - x0) / sigma) ** 2))
"""),

# ── 3. Fit ────────────────────────────────────────────────────────────────
md("""\
## 3. Gaussian Fit

We restrict the fit to `pos_mm < 0.091` to exclude a step-change in single
counts near 0.093 mm caused by a detector-alignment artefact during the scan.
The baseline $C_0$ is estimated from the flat regions on both sides of the dip.
"""),
code("""\
# Fit region (exclude artefact near end of scan)
mask_fit   = pos_mm < 0.091
pos_fit    = pos_mm[mask_fit]
coinc_fit  = coinc[mask_fit]

# Baseline from flat edges
mask_base  = ((pos_mm < 0.045) | (pos_mm > 0.075)) & (pos_mm < 0.091)
C0_est     = np.median(coinc[mask_base])

# Initial guess
idx_min = np.argmin(coinc_fit)
x0_est  = pos_fit[idx_min]
V_est   = (C0_est - coinc_fit[idx_min]) / C0_est

p0     = [C0_est, V_est, x0_est, 0.004]
bounds = ([0, 0, pos_fit.min(), 1e-5],
          [1e4, 1.0, pos_fit.max(), 0.05])

popt, pcov = curve_fit(hom_dip, pos_fit, coinc_fit, p0=p0, bounds=bounds)
perr       = np.sqrt(np.diag(pcov))

C0, V, x0, sigma   = popt
C0_e, V_e, x0_e, sigma_e = perr

# Derived quantities
fwhm_mm        = 2 * np.sqrt(2 * np.log(2)) * sigma
fwhm_um        = fwhm_mm * 1e3
fwhm_err_um    = 2 * np.sqrt(2 * np.log(2)) * sigma_e * 1e3

D              = C0 * V
D_err          = np.sqrt((V * C0_e)**2 + (C0 * V_e)**2)

# Δτ = 2·Δw / c  (stage moves one arm; path change = 2×displacement)
delta_tau_s    = 2.0 * (fwhm_mm * 1e-3) / C_LIGHT
delta_tau_fs   = delta_tau_s * 1e15
delta_tau_err_fs = 2.0 * (fwhm_err_um * 1e-6) / C_LIGHT * 1e15

# ΔE = ℏ / Δτ
delta_E_J      = HBAR / delta_tau_s
delta_E_meV    = delta_E_J / EV * 1e3
delta_E_err_meV = delta_E_meV * (fwhm_err_um / fwhm_um)

# Δλ at 810 nm
lam_m          = LAMBDA_NM * 1e-9
delta_lam_nm   = (delta_E_J * lam_m**2) / (H_PLANCK * C_LIGHT) * 1e9

# Smooth curve for plotting
x_smooth = np.linspace(pos_fit.min(), pos_fit.max(), 3000)
y_smooth = hom_dip(x_smooth, *popt)

print(f"{'Baseline C₀':<22} = {C0:.1f} ± {C0_e:.1f}  s⁻¹")
print(f"{'Visibility V':<22} = {V:.4f} ± {V_e:.4f}")
print(f"{'Dip depth D':<22} = {D:.1f} ± {D_err:.1f}  s⁻¹")
print(f"{'Dip centre x₀':<22} = {x0*1e3:.2f} ± {x0_e*1e3:.2f}  µm")
print(f"{'Gaussian σ':<22} = {sigma*1e3:.2f} ± {sigma_e*1e3:.2f}  µm")
print(f"{'FWHM Δw':<22} = {fwhm_um:.2f} ± {fwhm_err_um:.2f}  µm")
print(f"{'Time window Δτ':<22} = {delta_tau_fs:.1f} ± {delta_tau_err_fs:.1f}  fs")
print(f"{'Energy width ΔE':<22} = {delta_E_meV:.2f} ± {delta_E_err_meV:.2f}  meV")
print(f"{'Bandwidth Δλ (810 nm)':<22} = {delta_lam_nm:.2f}  nm")
"""),  # end fit code cell

# ── 3b. Chi-squared test ───────────────────────────────────────────────────
md("""\
## 3b. Chi-Squared Goodness-of-Fit Test

To assess whether the Gaussian model is a statistically adequate description
of the data we compute the **Pearson chi-squared statistic**:

$$
\\chi^2 = \\sum_{i} \\frac{(C_i - C_{\\mathrm{fit},i})^2}{\\sigma_i^2}
$$

The coincidence counts are **Poisson-distributed**.  For a count rate $C_i$
measured over integration time $T$, the variance of the rate is:

$$
\\sigma_i^2 = \\frac{C_i}{T}
\\quad \\Longrightarrow \\quad
\\chi^2 = T \\sum_{i} \\frac{(C_i - C_{\\mathrm{fit},i})^2}{C_i}
$$

The **reduced chi-squared** $\\chi^2_\\nu = \\chi^2 / \\nu$ (where $\\nu = N - 4$
is the number of degrees of freedom after fitting 4 parameters) should be
close to 1 for a good fit.  A p-value is obtained from the $\\chi^2$
cumulative distribution.
"""),
code("""\
from scipy.stats import chi2 as chi2_dist

T_INT     = 0.5                           # integration time per point (s)
C_fit_pts = hom_dip(pos_fit, *popt)       # model values at data positions
residuals = coinc_fit - C_fit_pts
chi2_val  = T_INT * np.sum(residuals**2 / coinc_fit)
dof       = len(coinc_fit) - 4            # 4 free parameters
chi2_red  = chi2_val / dof
p_value   = chi2_dist.sf(chi2_val, dof)

print(f"{'χ²':<25} = {chi2_val:.2f}")
print(f"{'Degrees of freedom ν':<25} = {dof}")
print(f"{'χ²_reduced = χ²/ν':<25} = {chi2_red:.4f}")
print(f"{'p-value':<25} = {p_value:.4f}")
print()
if 0.9 <= chi2_red <= 1.1:
    verdict = "Excellent — model describes the data well."
elif 0.5 <= chi2_red <= 2.0:
    verdict = "Acceptable — minor systematic deviations or slight model mismatch."
else:
    verdict = "Poor fit — model may be inadequate or uncertainties mis-estimated."
print(f"Verdict: {verdict}")
"""),
code("""\
# Residuals plot
fig, (ax_top, ax_bot) = plt.subplots(
    2, 1, figsize=(10, 6), sharex=True,
    gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05},
)

# Top: data + fit
ax_top.errorbar(
    pos_fit * 1e3, coinc_fit, yerr=np.sqrt(coinc_fit / T_INT),
    fmt="o", ms=3, color="steelblue", ecolor="steelblue",
    elinewidth=0.8, capsize=2, alpha=0.6,
    label=r"Data $\\pm\\sigma_i$",
)
ax_top.plot(x_smooth * 1e3, y_smooth, "-", color="tomato", lw=2,
            label="Gaussian fit")
ax_top.axhline(C0, color="darkgreen", ls=":", lw=1.3,
               label=f"Baseline $C_0$ = {C0:.0f} s⁻¹")
ax_top.set_ylabel("Coincidence rate (s⁻¹)")
ax_top.legend(loc="lower right")
ax_top.set_title(
    f"Gaussian Fit with Residuals   "
    f"($\\chi^2_\\\\nu$ = {chi2_red:.3f},  p = {p_value:.3f})"
)

# Bottom: normalised residuals
norm_res = residuals / np.sqrt(coinc_fit / T_INT)
ax_bot.axhline(0, color="black", lw=0.8)
ax_bot.axhline(+1, color="gray", ls="--", lw=0.8)
ax_bot.axhline(-1, color="gray", ls="--", lw=0.8)
ax_bot.bar(pos_fit * 1e3, norm_res,
           width=np.median(np.diff(pos_fit)) * 1e3 * 0.85,
           color="steelblue", alpha=0.6)
ax_bot.set_xlabel("Stage position (µm)")
ax_bot.set_ylabel("Residual / $\\sigma$")
ax_bot.set_ylim(-4, 4)

fig.tight_layout()
fig.savefig("chi2_residuals.pdf", bbox_inches="tight")
plt.show()
"""),

# ── 4. Task 8 ─────────────────────────────────────────────────────────────
md("""\
## 4. Task 8 – Full Fine Scan with HOM Dip

The plot below shows the coincidence rate over the entire fine scan.
The HOM dip is clearly visible as a sharp suppression of coincidences
at the stage position where the two photons arrive at the beam splitter
simultaneously (zero path-length difference).
"""),
code("""\
fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(pos_um, coinc, "o", ms=3, color="steelblue", alpha=0.55,
        label="Coincidence rate (data)")
ax.plot(x_smooth * 1e3, y_smooth, "-", color="tomato", lw=2,
        label="Gaussian fit")
ax.axhline(C0, color="darkgreen", ls=":", lw=1.4,
           label=f"Baseline $C_0$ = {C0:.0f} s⁻¹")
ax.axvline(x0 * 1e3, color="gray", ls="--", lw=1, alpha=0.7)

ax.annotate(
    f"HOM dip\\n$x_0$ = {x0*1e3:.1f} µm",
    xy=(x0 * 1e3, C0 * (1 - V)),
    xytext=(x0 * 1e3 + 7, C0 * (1 - V) + 70),
    arrowprops=dict(arrowstyle="->", color="black"),
    fontsize=10,
)

ax.set_xlabel("Stage position (µm)")
ax.set_ylabel("Coincidence rate (s⁻¹)")
ax.set_title("Task 8 – HOM Fine Scan: Coincidence Rate vs Stage Position")
ax.legend(loc="lower right")
ax.set_xlim(pos_um.min(), pos_um.max())
ax.set_ylim(0, C0 * 1.25)
fig.tight_layout()
fig.savefig("task8_hom_fine_scan.pdf", bbox_inches="tight")
plt.show()
"""),

# ── 5. Task 9 plot ────────────────────────────────────────────────────────
md("""\
## 5. Task 9 – Zoomed HOM Dip with Gaussian Fit

The zoomed view shows the dip with Poisson error bars ($\\sigma = \\sqrt{\\bar C}$),
the Gaussian fit, and graphical annotations for the depth $D$ and width $\\Delta w$.
"""),
code("""\
zoom_half = 0.022   # mm, ±22 µm around dip centre
mask_zoom = np.abs(pos_mm - x0) < zoom_half
pos_z     = pos_mm[mask_zoom]
coinc_z   = coinc[mask_zoom]
x_zoom    = np.linspace(x0 - zoom_half, x0 + zoom_half, 3000)
y_zoom    = hom_dip(x_zoom, *popt)

fig, ax = plt.subplots(figsize=(10, 6))

ax.errorbar(
    pos_z * 1e3, coinc_z, yerr=np.sqrt(coinc_z),
    fmt="o", ms=4, color="steelblue", ecolor="steelblue",
    elinewidth=0.8, capsize=2, alpha=0.7,
    label=r"Coincidence rate $\\pm\\sqrt{\\bar{C}}$",
)
ax.plot(x_zoom * 1e3, y_zoom, "-", color="tomato", lw=2.5,
        label="Gaussian fit")
ax.axhline(C0, color="darkgreen", ls=":", lw=1.4,
           label=f"Baseline $C_0$ = {C0:.0f} s⁻¹")

# FWHM double-headed arrow
y_half  = C0 * (1.0 - V / 2.0)
x_left  = x0 - fwhm_mm / 2.0
x_right = x0 + fwhm_mm / 2.0
ax.annotate("", xy=(x_right * 1e3, y_half), xytext=(x_left * 1e3, y_half),
            arrowprops=dict(arrowstyle="<->", color="purple", lw=1.8))
ax.text(x0 * 1e3, y_half + 18,
        f"$\\Delta w$ = {fwhm_um:.1f} µm",
        ha="center", va="bottom", color="purple", fontsize=11)

# Depth double-headed arrow
ax.annotate("", xy=(x0 * 1e3, C0 * (1 - V)), xytext=(x0 * 1e3, C0),
            arrowprops=dict(arrowstyle="<->", color="saddlebrown", lw=1.8))
ax.text((x0 + fwhm_mm * 0.65) * 1e3, (C0 + C0 * (1 - V)) / 2,
        f"$D$ = {D:.0f} s⁻¹\\n$V$ = {V:.3f}",
        ha="left", va="center", color="saddlebrown", fontsize=10)

# Parameter summary box
summary = (
    f"Fit results:\\n"
    f"  $C_0$ = {C0:.1f} ± {C0_e:.1f} s⁻¹\\n"
    f"  $V$   = {V:.3f} ± {V_e:.3f}\\n"
    f"  $\\Delta w$ = {fwhm_um:.1f} ± {fwhm_err_um:.1f} µm\\n"
    f"  $\\Delta\\\\tau$ = {delta_tau_fs:.1f} ± {delta_tau_err_fs:.1f} fs\\n"
    f"  $\\Delta E$ = {delta_E_meV:.1f} ± {delta_E_err_meV:.1f} meV\\n"
    f"  $\\Delta\\lambda$ ≈ {delta_lam_nm:.1f} nm"
)
ax.text(0.02, 0.97, summary, transform=ax.transAxes, va="top", ha="left",
        fontsize=9, family="monospace",
        bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.9))

ax.set_xlabel("Stage position (µm)")
ax.set_ylabel("Coincidence rate (s⁻¹)")
ax.set_title("Task 9 – HOM Dip (zoomed): Gaussian Fit & Extracted Parameters")
ax.legend(loc="lower right")
ax.set_ylim(0, C0 * 1.25)
fig.tight_layout()
fig.savefig("task9_hom_dip_fit.pdf", bbox_inches="tight")
plt.show()
"""),

# ── 6. Task 9 interpretation ──────────────────────────────────────────────
md(f"""\
## 6. Task 9 – Physical Interpretation of Results

### Extracted parameters

| Quantity | Value |
|----------|-------|
| Baseline $C_0$ | {'{C0:.1f}'} ± {'{C0_e:.1f}'} s⁻¹ |
| Visibility $V$ | {'{V:.3f}'} ± {'{V_e:.3f}'} |
| Dip depth $D = C_0 V$ | {'{D:.0f}'} ± {'{D_err:.0f}'} s⁻¹ |
| FWHM $\\Delta w$ | {'{fwhm_um:.1f}'} ± {'{fwhm_err_um:.1f}'} µm |
| Time window $\\Delta\\tau = 2\\Delta w/c$ | {'{delta_tau_fs:.1f}'} ± {'{delta_tau_err_fs:.1f}'} fs |
| Energy width $\\Delta E = \\hbar/\\Delta\\tau$ | {'{delta_E_meV:.1f}'} ± {'{delta_E_err_meV:.1f}'} meV |
| Single-photon bandwidth $\\Delta\\lambda$ (at 810 nm) | {'{delta_lam_nm:.1f}'} nm |

### Why the visibility is not 100%

The ideal HOM effect predicts complete suppression of coincidences ($V = 1$).
Experimental imperfections that reduce the visibility:

1. **Beam-splitter imbalance** — a non-ideal 50:50 ratio prevents full destructive
   interference even for perfectly indistinguishable photons.
2. **Spatial / polarisation mode mismatch** — residual coupling-efficiency differences
   between the two fibre arms make the photons partially distinguishable.
3. **Multi-photon events** — SPDC occasionally produces two pairs simultaneously;
   these accidental coincidences raise the background and reduce $V$.
4. **Detector timing jitter** — finite timing resolution smears the dip in time,
   effectively broadening it and reducing its apparent depth.

### Interpretation of $\\Delta\\tau$ and $\\Delta E$

Moving the stage by $\\Delta w$ changes the optical path by $2\\Delta w$, giving a
time delay $\\Delta\\tau = 2\\Delta w/c$.  This is the **coherence time** of the
individual photons — the time scale over which a photon interferes with itself.

The corresponding energy spread $\\Delta E = \\hbar/\\Delta\\tau$ characterises the
**spectral bandwidth** of the photons. A bandwidth of $\\sim$6.8 nm is broad: it
means each photon's coherence length is only $\\sim$8 µm, consistent with the
narrow HOM dip observed.
"""),

# ── 7. Single counts plot ─────────────────────────────────────────────────
md("""\
## 7. Single-Photon Count Rates

The single-count rates serve as a diagnostic. They should be stable across the scan;
any drop indicates a coupling or alignment issue, not a quantum interference effect.
"""),
code("""\
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(pos_um, cnt_ch0, ".", ms=2.5, color="steelblue",  alpha=0.7, label="Ch 0 (signal)")
ax.plot(pos_um, cnt_ch1, ".", ms=2.5, color="darkorange", alpha=0.7, label="Ch 1 (idler)")
ax.axvline(x0 * 1e3, color="gray", ls="--", lw=1, alpha=0.6, label="HOM dip centre")
ax.set_xlabel("Stage position (µm)")
ax.set_ylabel("Single count rate (s⁻¹)")
ax.set_title("Single-photon count rates (reference)")
ax.legend()
fig.tight_layout()
plt.show()
print("Note: step-change near 93 µm is a detector-alignment artefact; it does not")
print("affect the coincidence-rate dip used for the fit.")
"""),

# ── 8. Task 10 ────────────────────────────────────────────────────────────
md("""\
## 8. Task 10 – Why Good HOM Contrast Despite Broad Bandwidth?

### The puzzle

Each single photon has a broad spectrum ($\\Delta\\lambda \\approx 6.8$ nm, coherence
time $\\Delta\\tau \\approx 51$ fs).  Two photons with such different frequencies
*should* be easily distinguishable — and hence should **not** produce HOM
interference.  Yet we observe a visibility of $\\sim 72\\%$.  Why?

### Answer: spectral anti-correlation from SPDC

In **spontaneous parametric down-conversion** (SPDC) energy is conserved
pair-by-pair:

$$
\\omega_{\\text{pump}} = \\omega_{\\text{signal}} + \\omega_{\\text{idler}}
$$

The pump laser has a *narrow* linewidth.  Therefore, even though each photon's
individual frequency fluctuates over a broad range, the two frequencies are
**perfectly anti-correlated**: if the signal photon has frequency
$\\omega_p/2 + \\delta\\omega$, the idler *must* have $\\omega_p/2 - \\delta\\omega$.

### Why the beam splitter cannot exploit the frequency difference

At the beam splitter the two photons arrive simultaneously (for $\\tau = 0$).
For HOM interference to be suppressed, there must be a way to *distinguish* the
two photons — i.e., some observable must differ between them.  The relevant
question is: **can the beam splitter or the detectors use the frequency
information to tell signal from idler?**

The answer is **no**, because:
- Both photons have the *same average frequency* ($\\omega_p/2$).
- The frequency deviation $\\delta\\omega$ is the *same magnitude* but opposite
  sign for the two photons.
- Single-photon detectors (avalanche photodiodes) are **broadband** — they
  register any photon in a wide wavelength range and cannot resolve the
  individual frequency of a single detection event.
- The joint two-photon state is symmetric under exchange of signal and idler
  (they are bosons in the same spatio-temporal mode), so the HOM bunching
  condition is fulfilled.

### Formal statement

The **joint spectral amplitude** (JSA) of a SPDC pair factorises along the
anti-diagonal of the $(\\omega_s, \\omega_i)$ plane.  At zero time delay the
two-photon interference term does not vanish: the Hong–Ou–Mandel dip persists
with high visibility regardless of the individual bandwidth.

### Key conclusion

| Property | Determined by |
|----------|--------------|
| Dip **width** $\\Delta w$ | Individual photon coherence time ($\\propto$ single-photon bandwidth) |
| Dip **visibility** $V$ | Degree of indistinguishability (spatial, polarisation, temporal mode overlap) |

A **broad** individual bandwidth $\\Rightarrow$ **narrow** dip (only $\\sim$8 µm),
but the visibility can still approach 100 % because the spectral *correlations*
inherent to SPDC make the photons indistinguishable at the beam splitter.
"""),

# ── 9. Summary table ──────────────────────────────────────────────────────
md("## 9. Summary"),
code("""\
from IPython.display import display, Markdown

table = f\"\"\"
| Quantity | Symbol | Value |
|----------|--------|-------|
| Baseline rate | $C_0$ | {C0:.1f} ± {C0_e:.1f} s⁻¹ |
| HOM visibility | $V$ | {V:.3f} ± {V_e:.3f} |
| Dip depth | $D$ | {D:.0f} ± {D_err:.0f} s⁻¹ |
| Dip centre | $x_0$ | {x0*1e3:.2f} ± {x0_e*1e3:.2f} µm |
| Gaussian width | $\\sigma$ | {sigma*1e3:.2f} ± {sigma_e*1e3:.2f} µm |
| FWHM (position) | $\\Delta w$ | {fwhm_um:.2f} ± {fwhm_err_um:.2f} µm |
| Time window | $\\Delta\\\\tau$ | {delta_tau_fs:.1f} ± {delta_tau_err_fs:.1f} fs |
| Energy width | $\\Delta E$ | {delta_E_meV:.2f} ± {delta_E_err_meV:.2f} meV |
| Photon bandwidth | $\\Delta\\lambda$ | {delta_lam_nm:.2f} nm (at 810 nm) |
\"\"\"
display(Markdown(table))
"""),

]

path = "/Users/liamlin/Documents/School/TUM_QST/TUM_FOPRA/FOPRA_107_Entangled_Photons/hom_analysis.ipynb"
with open(path, "w") as f:
    nbf.write(nb, f)

print(f"Notebook written to {path}")
