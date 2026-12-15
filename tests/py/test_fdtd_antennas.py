import numpy as np
import pytest

# Measure impedance upon known lumped resistor
def test_known_load(run):
	pytest.skip("Not implemented")

# Measure real impedance upon a dipole to ensure Re(Z) is positive, X < 0 below
# resonance and X > 0 above resonance, and Re(Z) is proportional to frequency
# squared at low frequency.
def test_dipole_impedance_trend(run):
	pytest.skip("Not implemented")

# Measure energy through closed box within the PML and compare to the energy
# delivered by the source
def test_poynting_flux(run):
	pytest.skip("Not implemented")

# Compare resonant frequency and R @ resonance to NEC
def test_external_library(run):
	pytest.skip("Not implemented")
