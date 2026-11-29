# Pipe Mixture Lab — water–air in a cylindrical pipe (life-support, microgravity)

Streamlit app computing and visualising the axial velocity profile of a
water–air mixture in a round pipe: mixture, gas and liquid profiles,
radial void-fraction profile, meridional vector field, cross-section
maps, pressure drop / pump power, and a full theory panel derived from a
cylindrical-shell force balance and geometric averaging — deliberately
avoiding Navier–Stokes.

Run:
```bash
pip install -r requirements.txt
streamlit run app.py
```

Model in one line: shell balance → τ ∝ r → parabola (laminar) or
power-law (turbulent); volume-averaged mixture properties; α(r) peaked
at the centre; gas mean velocity = C₀·j + V_drift (drift-flux), with
V_drift → 0 as g → 0.
