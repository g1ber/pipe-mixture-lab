"""Water-air mixture in a cylindrical pipe -- life-support loop in microgravity.

Velocity profiles for the mixture and for each phase, computed from a
cylindrical-shell force balance (not Navier-Stokes), a volume-averaged
mixture model, a radial void-fraction profile and the drift-flux idea:
gas outruns liquid mostly because bubbles live on the fast central
streamlines, plus a buoyancy drift that vanishes as g -> 0.
"""
import numpy as np
import streamlit as st
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

st.set_page_config(page_title="Pipe Mixture Lab — Water/Air in Space", page_icon="🚀", layout="wide")
st.title("🚀 Water–air mixture in a cylindrical pipe")
st.caption(
    "Life-support loop in microgravity: axial velocity profile of a two-phase mixture, "
    "derived from a shell force balance and geometric averaging — **no Navier–Stokes**. "
    "See the **Theory** tab."
)

# ----------------------------------------------------------------------------
# Sidebar inputs
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("Pipe")
    R_mm = st.slider("Pipe radius R (mm)", 5.0, 50.0, 15.0, 1.0)
    L = st.slider("Pipe length L (m)", 0.5, 10.0, 3.0, 0.5)
    st.header("Pump drive")
    Q_Lmin = st.slider("Total volumetric flow Q (L/min)", 0.2, 60.0, 8.0, 0.2)
    st.header("Mixture")
    alpha_in = st.slider("Mean void fraction α (air volume fraction)", 0.0, 0.85, 0.25, 0.01)
    T_C = st.slider("Temperature (°C)", 2.0, 45.0, 22.0, 1.0)
    P_kPa = st.slider("Loop pressure (kPa, abs)", 50.0, 200.0, 101.0, 1.0)
    st.header("Environment — space")
    g_frac = st.select_slider(
        "Gravity level g / g₀",
        options=[0.0, 1e-6, 1e-3, 0.01, 0.17, 0.38, 1.0],
        value=1e-6,
        format_func=lambda x: ("0 (free fall)" if x == 0 else f"{x:g}"),
    )
    st.caption("ISS residual gravity is ~10⁻⁶ g₀. Moon 0.17, Mars 0.38, Earth 1.")
    st.header("Model")
    regime_mode = st.radio("Profile regime", ["Auto (from Re)", "Laminar", "Turbulent"])

R = R_mm / 1000.0
D = 2 * R
A_pipe = np.pi * R**2
Q = Q_Lmin / 1000.0 / 60.0          # m^3/s
j = Q / A_pipe                       # total volumetric flux = area-mean mixture velocity, m/s
g = 9.81 * float(g_frac)
sigma = 0.072                        # water-air surface tension, N/m (approx, mild T dependence ignored)

# ----------------------------------------------------------------------------
# Fluid properties (documented correlations, no hidden magic)
# ----------------------------------------------------------------------------
T_K = T_C + 273.15
# Water density: simple near-ambient fit (kg/m^3), ~997 at 25 C
rho_l = 999.84 - 0.20 * (T_C - 20.0) - 0.0045 * (T_C - 20.0) ** 2
# Water viscosity: Vogel-type correlation (Pa s)
mu_l = 2.414e-5 * 10 ** (247.8 / (T_K - 140.0))
# Air: ideal gas + Sutherland viscosity
rho_g = (P_kPa * 1000.0) / (287.05 * T_K)
mu_g = 1.716e-5 * (T_K / 273.15) ** 1.5 * (273.15 + 111.0) / (T_K + 111.0)

# Homogeneous mixture properties: volume-weighted bookkeeping (Theory, step 4)
rho_m = alpha_in * rho_g + (1 - alpha_in) * rho_l
# Cicchitti-style volume-weighted viscosity
mu_m = alpha_in * mu_g + (1 - alpha_in) * mu_l

Re_m = rho_m * j * D / mu_m if mu_m > 0 else np.inf
Bo = abs(rho_l - rho_g) * g * D**2 / sigma if sigma > 0 else 0.0   # Bond number
We = rho_m * j**2 * D / sigma

# Regime + blend weight (0 = laminar, 1 = turbulent)
if regime_mode == "Laminar":
    w_turb = 0.0
elif regime_mode == "Turbulent":
    w_turb = 1.0
else:
    w_turb = float(np.clip((Re_m - 2300.0) / (4000.0 - 2300.0), 0.0, 1.0))
regime_label = "laminar" if w_turb == 0 else ("turbulent" if w_turb == 1 else "transitional (blended)")

# Power-law exponent for turbulent profile, n grows slowly with Re (Theory, step 7)
n_pow = float(np.clip(4.0 + 1.2 * np.log10(max(Re_m, 10.0)), 5.0, 10.0))

# ----------------------------------------------------------------------------
# Radial grid and profile shapes -- each shape is normalised so its
# area average over the cross-section is exactly 1, then scaled by j.
# ----------------------------------------------------------------------------
r = np.linspace(0.0, R, 500)
eta = r / R


def area_mean(y):
    """(2/R^2) * integral_0^R y(r) r dr  -- area average over a disc."""
    return 2.0 * np.trapezoid(y * r, r) / R**2


# Laminar parabola:  shape = 2(1 - eta^2), area mean is exactly 1 analytically
shape_lam = 2.0 * (1.0 - eta**2)
# Turbulent power law in wall distance y = R - r:  (y/R)^(1/n), normalised numerically
shape_turb_raw = np.clip(1.0 - eta, 0.0, None) ** (1.0 / n_pow)
shape_turb = shape_turb_raw / max(area_mean(shape_turb_raw), 1e-12)

shape = (1 - w_turb) * shape_lam + w_turb * shape_turb
shape = shape / max(area_mean(shape), 1e-12)
u = j * shape                        # local total volumetric flux / mixture velocity, m/s
u_max = float(u.max())

# ----------------------------------------------------------------------------
# Void-fraction profile alpha(r): zero at the wall (liquid wets the wall),
# peaked at the centre. Area average must reproduce alpha_in exactly.
#   alpha(r) ~ (1 - eta^p): area mean of (1-eta^p) is p/(p+2), so the
#   prefactor (p+2)/p normalises it. Turbulent mixing flattens it (larger p).
# ----------------------------------------------------------------------------
p_alpha = (1 - w_turb) * 2.0 + w_turb * 6.0
alpha_raw = (1.0 - eta**p_alpha)
alpha_prof = alpha_in * (p_alpha + 2.0) / p_alpha * alpha_raw if alpha_in > 0 else np.zeros_like(r)
# Clip to a physical packing limit and renormalise once (keeps the mean honest)
alpha_prof = np.clip(alpha_prof, 0.0, 0.92)
if alpha_in > 0 and area_mean(alpha_prof) > 0:
    alpha_prof = alpha_prof * (alpha_in / area_mean(alpha_prof))
    alpha_prof = np.clip(alpha_prof, 0.0, 0.95)

# ----------------------------------------------------------------------------
# Drift velocity (buoyancy rise of a bubble, Harmathy-style scaling).
# Vanishes with g -- in microgravity there is essentially no drift.
# ----------------------------------------------------------------------------
V_inf = 1.53 * (g * sigma * max(rho_l - rho_g, 0.0) / rho_l**2) ** 0.25 if g > 0 else 0.0
V_drift = V_inf * (1.0 - alpha_in) ** 1.5     # hindered rise in a swarm

# Local phase velocities, constructed so the volume bookkeeping is exact:
#   alpha * v_g + (1-alpha) * v_l = u(r)      at every radius
#   v_g = u + V_drift ,  v_l = u - alpha/(1-alpha) * V_drift
with np.errstate(divide="ignore", invalid="ignore"):
    vl_offset = np.where(alpha_prof < 0.95, alpha_prof / np.maximum(1 - alpha_prof, 0.05), 0.0) * V_drift
v_g_prof = u + V_drift
v_l_prof = u - vl_offset

# Area / void weighted phase means (the averages an instrument would report)
alpha_mean_check = area_mean(alpha_prof)
if alpha_mean_check > 1e-9:
    v_g_mean = area_mean(alpha_prof * v_g_prof) / alpha_mean_check
    # distribution parameter: how much faster the void-weighted gas samples the flow
    C0 = area_mean(alpha_prof * u) / (alpha_mean_check * j) if j > 0 else 1.0
else:
    v_g_mean, C0 = j, 1.0
liq_frac = max(1.0 - alpha_mean_check, 1e-9)
v_l_mean = area_mean((1 - alpha_prof) * v_l_prof) / liq_frac
slip = v_g_mean / v_l_mean if v_l_mean > 0 else np.nan

# Phase volumetric + mass fluxes
Q_g = area_mean(alpha_prof * v_g_prof) * A_pipe
Q_l = area_mean((1 - alpha_prof) * v_l_prof) * A_pipe
x_quality = (rho_g * Q_g) / (rho_g * Q_g + rho_l * Q_l) if (rho_g * Q_g + rho_l * Q_l) > 0 else 0.0
j_g = Q_g / A_pipe
j_l = Q_l / A_pipe

# Shear stress from the shell balance is linear in r (Theory, step 2);
# wall value follows from the global pressure/friction balance below.
# Numerical shear rate of the mixture profile (for plotting)
dudr = np.gradient(u, r)
shear_rate = np.abs(dudr)

# ----------------------------------------------------------------------------
# Pressure drop: laminar = exact result of the parabola (Theory, step 8);
# turbulent = Darcy friction with Blasius scaling; blend by regime weight.
# ----------------------------------------------------------------------------
dp_lam = 32.0 * mu_m * L * j / D**2
f_blasius = 0.316 * Re_m**-0.25 if Re_m > 0 else 0.0
dp_turb = f_blasius * (L / D) * rho_m * j**2 / 2.0 if Re_m > 4000 else dp_lam
dp = (1 - w_turb) * dp_lam + w_turb * dp_turb
f_eff = dp / ((L / D) * rho_m * j**2 / 2.0) if j > 0 and rho_m > 0 else 0.0
tau_wall = dp * R / (2 * L) if L > 0 else 0.0       # global balance: dp*pi R^2 = tau_w * 2 pi R L
tau_prof = tau_wall * eta                           # linear in r -- shell balance
pump_power = Q * dp
L_entr = (0.05 * Re_m * D) if w_turb < 0.5 else (10 * D)   # entrance length estimate

# Flow-pattern label (microgravity-flavoured, heuristic -- labelled as such in the UI)
if alpha_in < 0.02:
    pattern = "essentially single-phase water"
elif alpha_in < 0.30:
    pattern = "dispersed bubbly flow"
elif alpha_in < 0.65:
    pattern = "slug / churn (transitional)"
else:
    pattern = "annular-like (gas core, liquid film at wall)"


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def vector_field_fig():
    """Side view (meridional slice): z along the pipe, r across it.
    Arrows point downstream (+z), length and colour encode local mixture speed.
    Explicit arrow lengths in data units (scale_units='xy', scale=1) so
    visibility never depends on quiver auto-scaling.
    """
    z_show = min(L, 6 * D)                      # show a representative window
    nz = 16
    radii = np.linspace(-0.96 * R, 0.96 * R, 13)
    zs = np.linspace(0.04 * z_show, 0.96 * z_show, nz)
    X, Y, S = [], [], []
    for rr in radii:
        uu = np.interp(abs(rr), r, u)
        X.append(zs)
        Y.append(np.full(nz, rr))
        S.append(np.full(nz, uu))
    X = np.concatenate(X); Y = np.concatenate(Y); S = np.concatenate(S)
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.axhspan(R, R * 1.22, color="0.82"); ax.axhspan(-R * 1.22, -R, color="0.82")
    ax.axhline(R, color="black", lw=2.2); ax.axhline(-R, color="black", lw=2.2)
    ax.text(z_show * 0.99, R * 1.10, "pipe wall", ha="right", fontsize=9, color="0.3")
    vmax = S.max()
    if vmax > 0:
        Lmax = 0.055 * z_show
        Ln = Lmax * S / vmax
        q = ax.quiver(X, Y, Ln, np.zeros_like(Ln), S, cmap="viridis",
                      scale=1, scale_units="xy", width=0.006,
                      headwidth=3.0, headlength=4.2, zorder=4)
        cbar = fig.colorbar(q, ax=ax, shrink=0.9, pad=0.015)
        cbar.set_label("mixture speed u(r)  (m/s)")
    ax.set_xlim(0, z_show); ax.set_ylim(-1.25 * R, 1.25 * R)
    ax.set_xlabel("z — downstream along pipe axis (m)")
    ax.set_ylabel("r (m)  — 0 is the centreline")
    ax.set_title(f"Axial velocity field in a diametral slice — {pattern}, {regime_label}, "
                 f"α = {alpha_in:.2f}, centreline {u_max:.2f} m/s vs mean {j:.2f} m/s")
    fig.tight_layout()
    return fig


def cross_section_fig():
    """End-on view: void fraction alpha(r) as colour, speed as colour, on a
    plain Cartesian grid (radial fields, masked outside the pipe)."""
    xs = np.linspace(-R, R, 160)
    xx, yy = np.meshgrid(xs, xs)
    rr_grid = np.sqrt(xx**2 + yy**2)
    inside = rr_grid <= R
    alpha_grid = np.where(inside, np.interp(np.minimum(rr_grid, R), r, alpha_prof), np.nan)
    u_grid = np.where(inside, np.interp(np.minimum(rr_grid, R), r, u), np.nan)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.0))
    c0 = axes[0].imshow(alpha_grid, origin="lower", extent=[-R, R, -R, R],
                        cmap="Blues", vmin=0, vmax=max(0.5, float(np.nanmax(alpha_grid))))
    axes[0].add_patch(Circle((0, 0), R, fill=False, edgecolor="black", lw=2.2))
    axes[0].set_aspect("equal"); axes[0].set_xticks([]); axes[0].set_yticks([])
    axes[0].set_title("Void fraction α(r)\n(0 at wall — liquid wets the wall)")
    fig.colorbar(c0, ax=axes[0], shrink=0.85, label="α")
    c1 = axes[1].imshow(u_grid, origin="lower", extent=[-R, R, -R, R], cmap="viridis")
    axes[1].add_patch(Circle((0, 0), R, fill=False, edgecolor="black", lw=2.2))
    axes[1].set_aspect("equal"); axes[1].set_xticks([]); axes[1].set_yticks([])
    axes[1].set_title("Mixture speed u(r)\n(fast core, no-slip at wall)")
    fig.colorbar(c1, ax=axes[1], shrink=0.85, label="u (m/s)")
    fig.tight_layout()
    return fig


def profiles_fig():
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4), sharex=True)
    axes[0].plot(eta, u, lw=2.6, color="#1f77b4", label="mixture u(r)")
    axes[0].plot(eta, v_g_prof, lw=2.2, ls="--", color="#d62728", label="air  v_g(r)")
    axes[0].plot(eta, v_l_prof, lw=2.2, ls="--", color="#2ca02c", label="water  v_l(r)")
    axes[0].axhline(j, color="0.5", lw=1.2, ls=":")
    axes[0].text(0.03, j * 1.05, "mean j", color="0.4", fontsize=9)
    axes[0].set_xlabel("r / R"); axes[0].set_ylabel("velocity (m/s)")
    axes[0].set_title("Velocity profiles by phase"); axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8.5)

    axes[1].plot(eta, alpha_prof, lw=2.6, color="#9467bd")
    axes[1].axhline(alpha_in, color="0.5", lw=1.2, ls=":")
    axes[1].set_xlabel("r / R"); axes[1].set_ylabel("α(r)")
    axes[1].set_title("Void-fraction profile"); axes[1].grid(alpha=0.3)

    axes[2].plot(eta, tau_prof, lw=2.6, color="#ff7f0e", label="τ(r) — shell balance, ∝ r")
    ax2b = axes[2].twinx()
    ax2b.plot(eta, shear_rate, lw=2.0, ls="--", color="#17becf", label="|du/dr| (1/s)")
    axes[2].set_xlabel("r / R"); axes[2].set_ylabel("τ (Pa)", color="#ff7f0e")
    ax2b.set_ylabel("|du/dr| (1/s)", color="#17becf")
    axes[2].set_title("Shear stress & shear rate"); axes[2].grid(alpha=0.3)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------------
tab_field, tab_prof, tab_system, tab_theory = st.tabs(
    ["🌊 Velocity field", "📈 Profiles", "⚙️ Loop / system", "📐 Theory (no Navier–Stokes)"]
)

with tab_field:
    st.pyplot(vector_field_fig())
    st.pyplot(cross_section_fig())
    with st.expander("How to read these plots"):
        st.markdown(
            "Top: a slice through the pipe axis. Every arrow points downstream; its **length and colour "
            "are the local mixture speed** at that radius. The profile is blunt in the middle and falls to "
            "zero at the walls (no-slip) — a parabola when laminar, noticeably flatter when turbulent. "
            "Bottom: end-on views. Air lives preferentially in the fast core (α peaks at the centre, "
            "α = 0 at the wall where a liquid film wets the surface) — that single geometric fact is why "
            "the gas phase, on average, outruns the liquid even when bubbles barely slip locally."
        )

with tab_prof:
    st.pyplot(profiles_fig())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Centreline speed u_max", f"{u_max:.3f} m/s")
    c2.metric("u_max / mean ratio", f"{(u_max / j if j > 0 else 0):.2f}", help="Exactly 2.00 for a laminar parabola; ~1.2 for turbulent flow.")
    c3.metric("Gas mean velocity", f"{v_g_mean:.3f} m/s")
    c4.metric("Liquid mean velocity", f"{v_l_mean:.3f} m/s")
    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Slip ratio S = v_g / v_l", f"{slip:.2f}" if np.isfinite(slip) else "—")
    c6.metric("Distribution parameter C₀", f"{C0:.2f}", help="Void-weighted sampling of the velocity profile. 1.00 = perfectly uniform α.")
    c7.metric("Drift velocity V_drift", f"{V_drift:.3f} m/s", help="Buoyancy drift of bubbles relative to the mixture. → 0 in microgravity.")
    c8.metric("Bubble rise scale V∞ (1 bubble)", f"{V_inf:.3f} m/s")

with tab_system:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mixture density ρ_m", f"{rho_m:.1f} kg/m³")
    c2.metric("Mixture viscosity μ_m", f"{mu_m*1000:.3f} mPa·s")
    c3.metric("Mixture Reynolds Re_m", f"{Re_m:,.0f}")
    c4.metric("Regime", regime_label)
    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Pressure drop Δp (whole pipe)", f"{dp:.1f} Pa  ({dp/1000:.3f} kPa)")
    c6.metric("Wall shear stress τ_w", f"{tau_wall:.3f} Pa")
    c7.metric("Pump hydraulic power Q·Δp", f"{pump_power:.2f} W")
    c8.metric("Effective friction factor f", f"{f_eff:.4f}")
    st.divider()
    c9, c10, c11, c12 = st.columns(4)
    c9.metric("Water: ρ_l / μ_l", f"{rho_l:.0f} kg/m³ / {mu_l*1000:.2f} mPa·s")
    c10.metric("Air: ρ_g / μ_g", f"{rho_g:.2f} kg/m³ / {mu_g*1e3:.3f} mPa·s")
    c11.metric("Superficial velocities j_g / j_l", f"{j_g:.3f} / {j_l:.3f} m/s")
    c12.metric("Mass quality x (air mass fraction)", f"{x_quality:.4f}")
    c13, c14, c15, c16 = st.columns(4)
    c13.metric("Bond number Bo = Δρ g D²/σ", f"{Bo:.3g}", help="Buoyancy vs surface tension. Bo ≪ 1 in orbit: surface tension runs the geometry, gravity does not stratify the flow.")
    c14.metric("Weber number We = ρ_m j² D/σ", f"{We:.2f}")
    c15.metric("Entrance length (est.)", f"{L_entr:.2f} m", help="Profiles above are for fully developed flow, downstream of this length.")
    c16.metric("Flow pattern (heuristic)", pattern)
    if Bo < 0.1:
        st.success("Bo ≪ 1 — surface tension dominates gravity. Expect no top/bottom stratification: "
                   "the axisymmetric picture in this app is the right geometry in orbit.")
    elif Bo < 10:
        st.info("Bo of order 1–10 — gravity and surface tension compete; some asymmetry would appear in reality.")
    else:
        st.warning("Bo ≫ 1 — gravity dominates (ground test). Real flow would stratify/slug asymmetrically; "
                   "the axisymmetric profile here is then only a first approximation.")
    if Re_m > 4000 and alpha_in > 0.05:
        st.info("Turbulent mixing also flattens α(r) in this model (profile exponent p rises from 2 to 6) — "
                "eddies stir bubbles outward almost as fast as the fast core collects them.")

with tab_theory:
    st.header("Theory: the mixture profile without Navier–Stokes")
    st.markdown(
        "Everything below uses four tools only: **symmetry + mass conservation**, a **force balance on a "
        "cylindrical shell** (Newton's 2nd law, nothing more), **Newton's law of viscosity**, and "
        "**geometric averaging** over the cross-section. The PDE machinery would return the same answers — "
        "we are using its physical content directly."
    )
    st.markdown("**The answers, up front:**")
    st.latex(r"""u(r) = \frac{\Delta p}{4\mu_m L}\left(R^2 - r^2\right)
    = u_{\max}\left(1-\frac{r^2}{R^2}\right),\qquad
    u_{\max} = 2\,j,\qquad j \equiv \frac{Q}{\pi R^2}""")
    st.latex(r"""\rho_m = \alpha\rho_g + (1-\alpha)\rho_l,\qquad
    \alpha(r)\ \text{peaked at the centre},\qquad
    \bar v_g = C_0\, j + V_{\mathrm{drift}},\qquad V_{\mathrm{drift}}\xrightarrow[g\to 0]{} 0""")

    st.subheader("Step 0 — What space changes (and what it doesn't)")
    st.markdown(
        "On Earth a horizontal water–air pipe stratifies: buoyancy lifts bubbles to the top wall, and there "
        "is no axisymmetric profile to compute. In free fall the hydrostatic term simply disappears — "
        "a force balance has no $\\rho g$ contribution when $g \\approx 0$ — and buoyancy, which scales with $g$, "
        "disappears with it. What survives is **surface tension**, measured against gravity by the Bond number:"
    )
    st.latex(r"""\mathrm{Bo} = \frac{(\rho_l-\rho_g)\,g\,D^2}{\sigma}""")
    st.markdown(
        f"Right now Bo ≈ **{Bo:.3g}**. For Bo ≪ 1 bubbles keep the shape surface tension gives them, stay "
        "distributed around the axis, and the flow recovers the clean symmetry of a single-phase pipe flow. "
        "That symmetry — not a detail of any equation — is what makes everything below possible. "
        "(Set g/g₀ = 1 in the sidebar and watch Bo, and the drift velocity, grow back.)"
    )

    st.subheader("Step 1 — Symmetry and mass conservation leave one unknown")
    st.markdown(
        "Steady, fully developed flow in a featureless round pipe: nothing can depend on time, on the angle "
        "θ, or — far enough downstream of the inlet — on the axial position z. The axial speed can only be "
        "$u(r)$. Radial speed must vanish: the mass flux through every cylindrical surface "
        "$\\dot m = \\rho\\, v_r \\cdot 2\\pi r L$ must be the same at every $r$ (steady flow accumulates "
        "nothing), and the wall is impermeable, so that flux is zero everywhere. One unknown function, $u(r)$, "
        "two conditions waiting for it: **no-slip at the wall**, $u(R)=0$, and **smoothness at the centre**, "
        "where the profile must be flat by symmetry (the centre has no preferred sideways direction)."
    )

    st.subheader("Step 2 — Shell balance: shear stress is forced to be linear in r")
    st.markdown(
        "Isolate the solid cylinder of fluid of radius $r$ and length $L$ — picture a fluid 'rod' inside the pipe. "
        "Pressure pushes its two end faces; viscous shear on its curved surface holds it back. It is not "
        "accelerating (steady, fully developed), so the forces balance exactly:"
    )
    st.latex(r"""\underbrace{\Delta p \cdot \pi r^2}_{\text{pressure push on the ends}} = \underbrace{\tau(r)\cdot 2\pi r L}_{\text{shear drag on the curved surface}}\quad\Longrightarrow\quad \tau(r) = \frac{\Delta p}{2L}\,r""")
    st.markdown(
        "Read it geometrically: the push grows with the **area** ($\\propto r^2$) while the surface that must "
        "resist it grows only with the **circumference** ($\\propto r$). The leftover factor of $r$ is the whole "
        "result: stress is zero on the centreline (a vanishingly thin rod needs almost no holding) and maximal "
        "at the wall. No constitutive law was used — this is statics, and it holds for *any* fluid, mixture included."
    )

    st.subheader("Step 3 — Newton's viscosity turns stress into the parabola")
    st.markdown(
        "Newton's law says the shear stress is viscosity times how fast neighbouring layers slide past each "
        "other. Neighbouring cylindrical layers here slide axially, so the shear rate is simply the slope of "
        "the profile, $-du/dr$ (positive because speed falls toward the wall):"
    )
    st.latex(r"""\tau = -\mu\,\frac{du}{dr}""")
    st.markdown("Insert step 2 and integrate once, from the wall inward:")
    st.latex(r"""-\mu\frac{du}{dr} = \frac{\Delta p}{2L}r
    \;\Longrightarrow\;
    u(r) = \frac{\Delta p}{4\mu L}\left(R^2-r^2\right)""")
    st.markdown(
        "The integration constant is fixed by no-slip, $u(R)=0$; the centreline-flatness condition is satisfied "
        "automatically — a good sign the symmetry argument and the force balance agree. Averaging the parabola "
        "over the disc (weight each ring by its area, $2\\pi r\\,dr$ — pure geometry) gives $j = u_{\\max}/2$, "
        "and the wall stress form $\\tau_w = \\Delta p\\,R/2L$ is just step 2 evaluated at $r=R$, i.e. the global "
        "statement 'pressure force on the whole cross-section = shear force on the whole wall'."
    )

    st.subheader("Step 4 — The mixture as a material: bookkeeping, not magic")
    st.markdown(
        "Zoom out until bubbles look small compared with the pipe. In any small volume, a fraction $\\alpha$ "
        "is air and $1-\\alpha$ is water, so the mass in that volume — hence the density the shell balance "
        "'feels' — is the volume-weighted sum:"
    )
    st.latex(r"""\rho_m = \alpha\rho_g + (1-\alpha)\rho_l""")
    st.markdown(
        "The same volume-weighting applied to viscosity (the Cicchitti choice, "
        "$\\mu_m = \\alpha\\mu_g + (1-\\alpha)\\mu_l$) is an *interpolation*, honest about being one: air is "
        "~55× less viscous than water, so even modest $\\alpha$ thins the mixture, raises "
        f"Re (currently Re_m ≈ {Re_m:,.0f}) and pushes the loop toward turbulence. "
        "Distinguish two fractions students routinely conflate: **void fraction** $\\alpha$ is a *volume* "
        "fraction (what the eye sees), while **quality** $x$ is a *mass* fraction (what a scale sees). "
        "Because $\\rho_g \\ll \\rho_l$, a mixture that is 25% air by volume is well under 1% air by mass — "
        f"here x ≈ {x_quality:.4f}. Confusing them mis-sizes a pump by orders of magnitude."
    )

    st.subheader("Step 5 — Why the air outruns the water, even if no bubble ever slips")
    st.markdown(
        "Watch where the air *lives*: the liquid must wet the wall (a dry wall patch costs surface energy), "
        "and the shear is gentlest in the core, so $\\alpha(r)$ peaks at the centre and vanishes at the wall — "
        "in this model $\\alpha(r) \\propto (1-(r/R)^p)$, normalised so its area average is exactly the inlet "
        "$\\alpha$. Now ask what 'the gas velocity' reported by an instrument means: it is the **void-weighted** "
        "average of the local speed — average $u$ weighting each ring by how much gas is in it:"
    )
    st.latex(r"""\bar v_g \;=\; \frac{\displaystyle\int \alpha(r)\,u(r)\;2\pi r\,dr}{\displaystyle\int \alpha(r)\;2\pi r\,dr} \;=\; C_0\, j""")
    st.markdown(
        "Both $\\alpha(r)$ and $u(r)$ peak in the same place — the fast core — so their product averages to "
        "*more* than the product of their averages. The gas appears faster than the mixture **purely by "
        f"sampling**: it rides the fast streamlines preferentially. That correlation factor is $C_0$ "
        f"(here ≈ {C0:.2f}). No bubble needs to slip through the liquid for this effect; it is geometry. "
        "Turbulence fights it — eddies stir bubbles outward, flattening both profiles (the model raises $p$ "
        "from 2 toward 6), so $C_0$ falls toward 1 as mixing wins."
    )

    st.subheader("Step 6 — True slip: the drift that gravity provides and space removes")
    st.markdown(
        "On top of the sampling effect, a bubble genuinely rises through liquid when buoyancy (push ∝ volume, "
        "$\\propto (\\rho_l-\\rho_g)g\\,d^3$) fights surface tension and drag. Balancing those scales gives the "
        "Harmathy rise speed — note it is a *scaling* result, obtained by dimensional bookkeeping, not by "
        "solving any PDE:"
    )
    st.latex(r"""V_\infty \approx 1.53\left(\frac{g\,\sigma\,(\rho_l-\rho_g)}{\rho_l^2}\right)^{1/4},\qquad V_{\mathrm{drift}} = V_\infty\,(1-\alpha)^{3/2}""")
    st.markdown(
        "The $(1-\\alpha)^{3/2}$ factor is crowding: in a swarm each bubble rises in the wake-hindered liquid "
        "left by its neighbours. The key life-support fact is the $g^{1/4}$ out front: "
        f"at the current setting $V_{{\\mathrm{{drift}}}}$ ≈ {V_drift:.3f} m/s, essentially zero — in orbit the "
        "drift-flux relation $\\bar v_g = C_0 j + V_{\\mathrm{drift}}$ collapses to its sampling term alone. "
        "Set g/g₀ back to 1 and the same pipe on a ground-test rig shows genuine slip "
        f"(slip ratio now S ≈ {slip:.2f}). Same hardware, different physics — the difference is one term, "
        "and it is the term gravity owned."
    )
    st.markdown(
        "Locally the phases are tied together by exact volume bookkeeping — what the gas gains, the liquid "
        "must return, ring by ring:"
    )
    st.latex(r"""\alpha(r)\,v_g(r) + \bigl(1-\alpha(r)\bigr)\,v_l(r) = u(r),\qquad v_g = u + V_{\mathrm{drift}},\quad v_l = u - \frac{\alpha}{1-\alpha}V_{\mathrm{drift}}""")

    st.subheader("Step 7 — Turbulence: why the profile flattens")
    st.markdown(
        "Raise Re past ~4000 and the orderly layers break into eddies. Picture an eddy as a parcel that ferries "
        "fast core fluid outward and slow wall fluid inward before dissolving — a random walk for momentum. "
        "Momentum gets *mixed*, so the core can no longer sustain a steep gradient: the profile flattens in "
        "the middle and steepens only in a thin wall layer where eddies cannot fit (an eddy bigger than its "
        "distance from the wall would intersect the wall — a purely geometric size limit, which is why the "
        "relevant length is the wall distance $y = R-r$). The result is the power law used in this app:"
    )
    st.latex(r"""\frac{u(r)}{u_{\max}} = \left(\frac{y}{R}\right)^{1/n} = \left(1-\frac{r}{R}\right)^{1/n},\qquad n \approx 7\ \text{at}\ \mathrm{Re}\sim 10^5,\qquad \frac{j}{u_{\max}} = \frac{2n^2}{(n+1)(2n+1)}""")
    st.markdown(
        "The last relation is again just area-averaging a known shape over a disc. Compare the diagnostics in "
        "the Profiles tab: $u_{\\max}/j$ is exactly 2 for the parabola and only ≈1.22 for $n=7$ — one number "
        "that tells you which regime you are looking at before you inspect any curve."
    )

    st.subheader("Step 8 — Pressure drop and the pump: energy bookkeeping")
    st.markdown(
        "The pump must pay, per second, (volume flow) × (pressure drop) — that product *is* a power, "
        "$P = Q\\,\\Delta p$, and it all ends as heat the loop's radiator must reject. For laminar flow the "
        "parabola of step 3, averaged, gives the exact bill:"
    )
    st.latex(r"""\Delta p = \frac{32\,\mu_m L\, j}{D^2}\qquad\text{(laminar, exact from the profile)}""")
    st.markdown(
        "Note the $D^{-2}$ at fixed mean speed — or $D^{-4}$ at fixed $Q$: halving a life-support line "
        "multiplies its pressure drop sixteen-fold at fixed flow. That single scaling drives most pipe-sizing "
        "arguments in spacecraft plumbing. In turbulence the bill is written with a friction factor, "
        "$\\Delta p = f\\,(L/D)\\,\\rho_m j^2/2$, with Blasius' empirical-but-robust $f \\approx 0.316\\,"
        "\\mathrm{Re}^{-1/4}$ — the $j^2$ (not $j$) dependence is the signature that momentum is now being "
        "spent on eddy kinetic energy, not just on sliding layers."
    )

    st.subheader("Step 9 — What we assumed, and where it breaks")
    st.markdown(
        """
- **Fully developed, steady, axisymmetric, no-slip, Newtonian mixture** with bubbles small compared with $R$.
  Near the inlet the profile is still developing (entrance length in the System tab); near a bend or a
  separator, symmetry is gone and so is this solution.
- **Homogeneous properties, separated velocities.** Density/viscosity are volume-averaged (step 4), but the
  phases keep distinct mean velocities (steps 5–6). That hybrid — the drift-flux viewpoint — is the minimal
  model that captures slip without tracking every bubble.
- **The flow-pattern label is a heuristic**, not a theorem: in microgravity the Earth pattern maps
  (which lean on stratification) do not transfer, and bubbly / slug / annular-like regimes persist to
  different $\alpha$ than on the ground. Treat the boundaries as orientation, not law.
- **What the full equations would add:** entrance development, bend losses, bubble-size dynamics,
  coalescence and breakup, and transient slug forces on the pipework. For the fully developed core
  question — *what does the profile look like, and who outruns whom, and why* — the shell balance and
  the averaging geometry above already contain the answer.
        """
    )

st.caption("Built to be interrogated — change g, α and Q and watch which terms in the Theory tab respond, and which refuse to.")
