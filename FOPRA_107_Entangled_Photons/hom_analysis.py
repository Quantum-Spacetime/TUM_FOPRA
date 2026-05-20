"""
FOPRA 107 – Non-classical physics with entangled photons
Hong-Ou-Mandel (HOM) Effect Analysis
Report tasks 8, 9, 10
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 14,
    "legend.fontsize": 11,
    "figure.dpi": 150,
})

DATA_FILE = "hom_data.txt"
HBAR = 1.05457e-34   # J·s
C_LIGHT = 2.998e8    # m/s
EV = 1.602e-19       # J per eV


# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------

data = np.loadtxt(DATA_FILE, comments=["#", "="])
pos_mm  = data[:, 0]          # stage position (mm)
cnt_ch0 = data[:, 1]          # single counts ch0 (s^-1)
cnt_ch1 = data[:, 2]          # single counts ch1 (s^-1)
coinc   = data[:, 5]          # coincidence rate (s^-1)

pos_um = pos_mm * 1e3          # convert to µm for display


# ---------------------------------------------------------------------------
# 2. Gaussian dip model
# ---------------------------------------------------------------------------
# C(x) = C0 * [1 - V * exp(-(x - x0)^2 / (2*sigma^2))]
# Parameters: C0 (baseline), V (visibility/depth), x0 (dip centre), sigma (width)

def hom_dip(x, C0, V, x0, sigma):
    return C0 * (1.0 - V * np.exp(-0.5 * ((x - x0) / sigma) ** 2))


# ---------------------------------------------------------------------------
# 3. Identify dip region and fit
# ---------------------------------------------------------------------------
# Exclude the step-change in single counts near x~0.093 mm (detector realignment
# artefact); restrict fit to the region that clearly contains the dip.
mask_fit = pos_mm < 0.091

pos_fit   = pos_mm[mask_fit]
coinc_fit = coinc[mask_fit]

# Baseline estimate from the flat edges (exclude dip region manually)
mask_baseline = ((pos_mm < 0.045) | (pos_mm > 0.075)) & (pos_mm < 0.091)
C0_est = np.median(coinc[mask_baseline])

# Rough initial guess for x0 (position of minimum)
idx_min = np.argmin(coinc_fit)
x0_est  = pos_fit[idx_min]
C_min   = coinc_fit[idx_min]
V_est   = (C0_est - C_min) / C0_est

p0 = [C0_est, V_est, x0_est, 0.004]   # C0, V, x0 (mm), sigma (mm)
bounds = ([0, 0, pos_fit.min(), 1e-5], [1e4, 1.0, pos_fit.max(), 0.05])

popt, pcov = curve_fit(hom_dip, pos_fit, coinc_fit, p0=p0, bounds=bounds)
perr = np.sqrt(np.diag(pcov))

C0, V, x0, sigma = popt
C0_e, V_e, x0_e, sigma_e = perr

# FWHM in mm and µm
fwhm_mm = 2 * np.sqrt(2 * np.log(2)) * sigma
fwhm_um = fwhm_mm * 1e3
fwhm_err_um = 2 * np.sqrt(2 * np.log(2)) * sigma_e * 1e3

# Depth D (absolute counts drop at dip centre)
D = C0 * V
D_err = np.sqrt((V * C0_e)**2 + (C0 * V_e)**2)

# Time window: moving stage by Δx changes path by 2Δx → Δτ = 2·Δw/c
delta_tau_s = 2.0 * (fwhm_mm * 1e-3) / C_LIGHT       # seconds
delta_tau_fs = delta_tau_s * 1e15                      # femtoseconds
delta_tau_err_fs = 2.0 * (fwhm_err_um * 1e-6) / C_LIGHT * 1e15

# Energy width ΔE = ℏ / Δτ
delta_E_J  = HBAR / delta_tau_s
delta_E_meV = delta_E_J / EV * 1e3
delta_E_err_meV = delta_E_meV * (fwhm_err_um / fwhm_um)

# Coherence length l_c = c · Δτ / 2  (FWHM of spatial coherence window)
l_c_um = (C_LIGHT * delta_tau_s / 2) * 1e6   # µm (= fwhm_um, sanity check)

# Corresponding bandwidth in wavelength  Δλ = λ² · ΔE / (h·c) at λ = 810 nm
lambda_nm = 810.0
lambda_m  = lambda_nm * 1e-9
h_planck  = 6.626e-34
delta_lambda_nm = (delta_E_J * lambda_m**2) / (h_planck * C_LIGHT) * 1e9

# Fine x-grid for smooth fit curve
x_smooth = np.linspace(pos_fit.min(), pos_fit.max(), 2000)
y_fit    = hom_dip(x_smooth, *popt)

# ---------------------------------------------------------------------------
# Chi-squared goodness-of-fit test
# ---------------------------------------------------------------------------
# Count rates follow Poisson statistics: σ_i = √(C_i / T_int)
# → χ² = Σ (C_i - C_fit_i)² / σ_i² = T_int · Σ (C_i - C_fit_i)² / C_i
T_INT    = 0.5                                   # integration time (s)
C_fit    = hom_dip(pos_fit, *popt)
residuals = coinc_fit - C_fit
chi2     = T_INT * np.sum(residuals**2 / coinc_fit)
dof      = len(coinc_fit) - 4                    # 4 free parameters
chi2_red = chi2 / dof
from scipy.stats import chi2 as chi2_dist
p_value  = chi2_dist.sf(chi2, dof)

print("=" * 60)
print("  HOM Fine-Scan Fit Results")
print("=" * 60)
print(f"  Baseline C₀     = {C0:.1f} ± {C0_e:.1f}  s⁻¹")
print(f"  Visibility V    = {V:.4f} ± {V_e:.4f}")
print(f"  Dip depth D     = {D:.1f} ± {D_err:.1f}  s⁻¹")
print(f"  Dip centre x₀   = {x0*1e3:.2f} ± {x0_e*1e3:.2f}  µm")
print(f"  Gaussian σ      = {sigma*1e3:.2f} ± {sigma_e*1e3:.2f}  µm")
print(f"  FWHM Δw         = {fwhm_um:.2f} ± {fwhm_err_um:.2f}  µm")
print(f"  Time window Δτ  = {delta_tau_fs:.1f} ± {delta_tau_err_fs:.1f}  fs")
print(f"  Energy width ΔE = {delta_E_meV:.2f} ± {delta_E_err_meV:.2f}  meV")
print(f"  Bandwidth Δλ    = {delta_lambda_nm:.2f}  nm  (at λ=810 nm)")
print("=" * 60)
print()
print("=" * 60)
print("  Chi-Squared Goodness-of-Fit")
print("=" * 60)
print(f"  χ²              = {chi2:.2f}")
print(f"  Degrees of free = {dof}")
print(f"  χ²_reduced      = {chi2_red:.4f}")
print(f"  p-value         = {p_value:.4f}")
print("=" * 60)


# ---------------------------------------------------------------------------
# 4. Figure – Task 8: overview of the fine scan (HOM dip clearly visible)
# ---------------------------------------------------------------------------

fig8, ax8 = plt.subplots(figsize=(9, 5))

ax8.plot(pos_um, coinc, "o", ms=3, color="steelblue", alpha=0.6,
         label="Coincidence rate (data)")
ax8.plot(x_smooth * 1e3, y_fit, "-", color="tomato", lw=2, label="Gaussian fit")

# Annotate dip
ax8.axvline(x0 * 1e3, color="gray", ls="--", lw=1, alpha=0.8)
ax8.annotate(
    f"HOM dip\nx₀ = {x0*1e3:.1f} µm",
    xy=(x0 * 1e3, C0 * (1 - V)),
    xytext=(x0 * 1e3 + 6, C0 * (1 - V) + 60),
    arrowprops=dict(arrowstyle="->", color="black"),
    fontsize=10,
)

# Baseline line
ax8.axhline(C0, color="darkgreen", ls=":", lw=1.3, label=f"Baseline C₀ = {C0:.0f} s⁻¹")

ax8.set_xlabel("Stage position (µm)")
ax8.set_ylabel("Coincidence rate (s⁻¹)")
ax8.set_title("Task 8 – HOM Fine Scan: Coincidence Rate vs Stage Position")
ax8.legend(loc="lower right")
ax8.set_xlim(pos_um.min(), pos_um.max())
ax8.set_ylim(0, C0 * 1.25)
fig8.tight_layout()
fig8.savefig("task8_hom_fine_scan.pdf", bbox_inches="tight")
fig8.savefig("task8_hom_fine_scan.png", bbox_inches="tight")
print("Saved: task8_hom_fine_scan.pdf / .png")


# ---------------------------------------------------------------------------
# 5. Figure – Task 9: zoomed dip with full fit annotation
# ---------------------------------------------------------------------------

# Zoom window: ±20 µm around dip centre
zoom_half = 0.022   # mm
mask_zoom = np.abs(pos_mm - x0) < zoom_half
pos_z   = pos_mm[mask_zoom]
coinc_z = coinc[mask_zoom]
x_zoom  = np.linspace(x0 - zoom_half, x0 + zoom_half, 2000)
y_zoom  = hom_dip(x_zoom, *popt)

fig9, ax9 = plt.subplots(figsize=(9, 6))

ax9.errorbar(
    pos_z * 1e3, coinc_z,
    yerr=np.sqrt(coinc_z),   # Poisson uncertainty √C̄
    fmt="o", ms=4, color="steelblue", ecolor="steelblue",
    elinewidth=0.8, capsize=2, alpha=0.7,
    label="Coincidence rate ± √C̄",
)
ax9.plot(x_zoom * 1e3, y_zoom, "-", color="tomato", lw=2.5, label="Gaussian fit")

# Baseline
ax9.axhline(C0, color="darkgreen", ls=":", lw=1.3, label=f"Baseline C₀ = {C0:.0f} s⁻¹")

# FWHM bracket
y_half = C0 * (1.0 - V / 2.0)   # midpoint between C0 and C_min
x_left  = x0 - fwhm_mm / 2.0
x_right = x0 + fwhm_mm / 2.0
ax9.annotate(
    "", xy=(x_right * 1e3, y_half), xytext=(x_left * 1e3, y_half),
    arrowprops=dict(arrowstyle="<->", color="purple", lw=1.5),
)
ax9.text(
    x0 * 1e3, y_half + 15,
    f"Δw = {fwhm_um:.1f} µm",
    ha="center", va="bottom", color="purple", fontsize=11,
)

# Depth arrow
ax9.annotate(
    "", xy=(x0 * 1e3, C0 * (1 - V)), xytext=(x0 * 1e3, C0),
    arrowprops=dict(arrowstyle="<->", color="saddlebrown", lw=1.5),
)
ax9.text(
    (x0 + fwhm_mm * 0.6) * 1e3, (C0 + C0 * (1 - V)) / 2,
    f"D = {D:.0f} s⁻¹\nV = {V:.3f}",
    ha="left", va="center", color="saddlebrown", fontsize=10,
)

# Results text box
results_text = (
    f"Fit results:\n"
    f"  C₀ = {C0:.1f} ± {C0_e:.1f} s⁻¹\n"
    f"  V  = {V:.3f} ± {V_e:.3f}\n"
    f"  Δw = {fwhm_um:.1f} ± {fwhm_err_um:.1f} µm\n"
    f"  Δτ = {delta_tau_fs:.1f} ± {delta_tau_err_fs:.1f} fs\n"
    f"  ΔE = {delta_E_meV:.1f} ± {delta_E_err_meV:.1f} meV\n"
    f"  Δλ ≈ {delta_lambda_nm:.1f} nm"
)
ax9.text(
    0.02, 0.97, results_text,
    transform=ax9.transAxes,
    va="top", ha="left", fontsize=9,
    bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.9),
    family="monospace",
)

ax9.set_xlabel("Stage position (µm)")
ax9.set_ylabel("Coincidence rate (s⁻¹)")
ax9.set_title("Task 9 – HOM Dip (zoomed): Gaussian Fit & Extracted Parameters")
ax9.legend(loc="lower right")
ax9.set_ylim(0, C0 * 1.25)
fig9.tight_layout()
fig9.savefig("task9_hom_dip_fit.pdf", bbox_inches="tight")
fig9.savefig("task9_hom_dip_fit.png", bbox_inches="tight")
print("Saved: task9_hom_dip_fit.pdf / .png")


# ---------------------------------------------------------------------------
# 6. Figure – Single count rates (context for Task 9 discussion)
# ---------------------------------------------------------------------------

fig_sc, ax_sc = plt.subplots(figsize=(9, 4))
ax_sc.plot(pos_um, cnt_ch0, ".", ms=2, color="steelblue", alpha=0.7, label="Ch 0 (signal)")
ax_sc.plot(pos_um, cnt_ch1, ".", ms=2, color="darkorange", alpha=0.7, label="Ch 1 (idler)")
ax_sc.axvline(x0 * 1e3, color="gray", ls="--", lw=1, alpha=0.6, label="Dip centre")
ax_sc.set_xlabel("Stage position (µm)")
ax_sc.set_ylabel("Single count rate (s⁻¹)")
ax_sc.set_title("Single-photon count rates (for reference)")
ax_sc.legend()
fig_sc.tight_layout()
fig_sc.savefig("single_counts.pdf", bbox_inches="tight")
fig_sc.savefig("single_counts.png", bbox_inches="tight")
print("Saved: single_counts.pdf / .png")


# ---------------------------------------------------------------------------
# 7. Console summary – Task 9 physical interpretation
# ---------------------------------------------------------------------------

print()
print("=" * 60)
print("  Task 9 – Physical Interpretation")
print("=" * 60)
print(f"""
Depth D = {D:.0f} ± {D_err:.0f} s⁻¹
  → Visibility V = {V:.1%}, meaning {V:.1%} of the classical
    coincidence rate is suppressed at perfect overlap.
  → Experimental limitations preventing V→100%:
       • Finite beam-splitter imbalance (not perfectly 50:50)
       • Residual spatial / polarisation mode mismatch
       • Multi-photon events from SPDC (accidental coincidences)
       • Detector timing jitter smears the dip

FWHM Δw = {fwhm_um:.1f} ± {fwhm_err_um:.1f} µm
  → This is the spatial width of the HOM dip.

Time window (path-length factor of 2):
  Δτ = 2·Δw / c = {delta_tau_fs:.1f} ± {delta_tau_err_fs:.1f} fs
  → Sets the coherence time of the single photons.

Energy width (time-energy uncertainty):
  ΔE = ℏ/Δτ = {delta_E_meV:.1f} ± {delta_E_err_meV:.1f} meV
  → Corresponding bandwidth at 810 nm: Δλ ≈ {delta_lambda_nm:.1f} nm
  → This bandwidth is BROAD (each photon individually has a
    coherence length of only ~ {l_c_um:.0f} µm).
""")

print("=" * 60)
print("  Task 10 – Why good contrast despite broad bandwidth?")
print("=" * 60)
print("""
In spontaneous parametric down-conversion (SPDC), signal and
idler photons are produced in pairs that strictly obey energy
conservation:

    ω_pump = ω_signal + ω_idler

Although each photon individually has a broad spectrum (Δλ ~ few nm),
their frequencies are PERFECTLY ANTI-CORRELATED. If signal has
frequency ω_p/2 + δω, the idler necessarily has ω_p/2 − δω.

At the HOM beam splitter, what matters for interference is whether
the two photons are distinguishable. Since both photons always arrive
simultaneously (they are produced at the same instant in the crystal)
and their joint frequency is fixed by the narrow pump laser, they
arrive indistinguishable at the beam splitter — neither the beam
splitter nor the detectors can use the frequency information to tell
them apart.

Formally: the joint spectral amplitude (JSA) factorises in the
anti-diagonal direction. When the time delay τ = 0, the two-photon
state is symmetric under exchange of signal and idler, producing
the HOM bunching regardless of the individual bandwidth.

The dip WIDTH is set by the individual photon coherence time (~Δτ),
while the dip VISIBILITY is set by the degree of indistinguishability
(spatial, polarisation, temporal overlap) — not by the bandwidth.

Key conclusion: broad individual bandwidth → narrow HOM dip (few µm),
but the visibility can still approach 100% because of the spectral
correlations inherent to SPDC.
""")

plt.show()
