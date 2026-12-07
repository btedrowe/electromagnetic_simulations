import numpy as np

def test_threads_are_bitwise_identical(run):
	a = run("fdtd_dipole", threads=1, N=64, steps=500)
	b = run("fdtd_dipole", threads=4, N=64, steps=500)
	assert np.array_equal(a, b)

# Test wave phase at two points to ensure wave speed matches ideal calculations
def test_wave_speed(run):
	dx = 5e-3
	C0 = 299792458.0
	probe_d = 5

	t, Ez1, Ez2 = run("fdtd_plane", N=64, dx=dx, probe_d=probe_d).reshape(-1, 3).T
	dt = t[1] - t[0]

	S = C0 * dt / dx

	nfft = 2**int(np.ceil(np.log2(len(t))))
	f = np.fft.rfftfreq(nfft, dt)
	F1 = np.fft.rfft(Ez1, nfft)
	F2 = np.fft.rfft(Ez2, nfft)

	A = np.minimum(np.abs(F1), np.abs(F2))
	inband = (A > 1e-3 * A.max()) & (f > 0) & (f < C0 / (15 * dx))
	idx = np.flatnonzero(inband)
	lo, hi = idx[0], idx[-1]
	assert inband[lo:hi + 1].all(), "band is not contiguous; check the spectra"

	phase = np.unwrap(np.angle(F1[lo:hi + 1] * np.conj(F2[lo:hi + 1])))
	k_num = phase / (probe_d * dx)

	w = 2 * np.pi * f[lo:hi + 1]
	k_exact = (2 / dx) * np.arcsin(np.sin(w * dt / 2) / S)

	err = k_num / k_exact - 1

	fb = f[lo:hi+1]
	r  = np.abs(F2[lo:hi+1] / F1[lo:hi+1])

	Delta = probe_d * dx
	kD    = k_exact * Delta
	mask  = (kD > 0.5) & (A[lo:hi+1] > 1e-2 * A.max())
	
	assert np.abs(err[mask]).max() < 1e-3

# Test Ez(i, j, k) is equal to Ez(j, i, k)
def test_symmetry_x_y_swap(run):
	N = 50
	ez = run("fdtd_point", N=N, steps=90).reshape(N,N,N)
	err = np.abs(ez - ez.transpose(1, 0, 2)).max() / np.abs(ez).max()
	assert err < 1e-5

def test_energy_conservation(run):
	pass

def test_omnidirectional_spreading(run):
	pass
