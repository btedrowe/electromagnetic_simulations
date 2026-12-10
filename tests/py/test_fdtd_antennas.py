import numpy as np

# Measure impedance upon known lumped resistor
def test_known_load(run):
	pass

# Measure real impedance upon a dipole to ensure Re(Z) is positive, X < 0 below
# resonance and X > 0 above resonance, and Re(Z) is proportional to frequency
# squared at low frequency.
def test_dipole_impedance_trend(run):
	pass

# Measure energy through closed box within the PML and compare to the energy
# delivered by the source
def test_poynting_flux(run):
	pass

# Compare resonant frequency and R @ resonance to NEC
def test_external_library(run):
	pass
