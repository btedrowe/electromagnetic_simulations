import numpy as np
import pytest

# Check thread safety
def test_threads_are_bitwise_identical(run):
	N = 64
	steps = 500
	
	_, baseline = run(
		"fdtd_point_time",
		dtype=np.float32, 
		threads=1, 
		N=N, 
		steps=steps
	)
	
	for threads in (4, 4, 4, 3, 3, 3):
		_, mt_test = run(
			"fdtd_point_time", 
			cache=False,
			dtype=np.float32, 
			threads=threads, 
			N=N, 
			steps=steps
		)
		assert np.array_equal(baseline, mt_test)

# Test wave phase at two points to ensure wave speed matches ideal calculations
def test_wave_speed(run):
	N = 128
	dx = 5e-3
	x0 = 64
	C0 = 299792458.0
	probe_d = 10

	#t, Ez1, Ez2 = 
	sidecar, test_data = run(
		"fdtd_plane", 
		N=N, 
		dx=dx, 
		x0=x0, 
		probe_d=probe_d
	)
	t, Ez1, Ez2 = test_data.reshape(-1, 3).T
	
	S = sidecar['S']
	dt = sidecar['dt']
	
	#dt = t[1] - t[0]
	#S = C0 * dt / dx

	nfft = 2**int(np.ceil(np.log2(len(t))))
	f = np.fft.rfftfreq(nfft, dt)
	F1 = np.fft.rfft(Ez1, nfft)
	F2 = np.fft.rfft(Ez2, nfft)

	A = np.minimum(np.abs(F1), np.abs(F2))
	inband = (A > 1e-3 * A.max()) & (f > 0) & (f < C0 / (15 * dx))
	idx = np.flatnonzero(inband)
	lo, hi = idx[0], idx[-1]
	assert inband[lo:hi + 1].all(), "Band is not contiguous; check the spectra"

	phase = np.unwrap(np.angle(F1[lo:hi + 1] * np.conj(F2[lo:hi + 1])))
	k_num = phase / (probe_d * dx)

	w = 2 * np.pi * f[lo:hi + 1]
	k_exact = (2 / dx) * np.arcsin(np.sin(w * dt / 2) / S)

	err = k_num / k_exact - 1

	Delta = probe_d * dx
	kD = k_exact * Delta
	dphi = phase - k_exact * Delta
	mask = A[lo:hi+1] > 0.08 * A.max()
	tol = np.maximum(1e-3 *kD, 5e-4)
	
	assert (np.abs(dphi[mask]) < tol[mask]).all()
	
	k_meas = phase / Delta
	vp_c0 = w / (k_meas * C0) - 1
	lam = C0 / (f[lo:hi + 1] * dx)
	k_dx = 2 * np.pi / lam
	pred = -(k_dx**2) * (1 - S**2) / 24
	
	c0_band = (lam >= 20) & (lam <= 60) & (A[lo:hi + 1] > 0.08 * A.max())
	assert c0_band.sum() >= 10, f"c0 cross check has only {c0_band.sum()} bins"
	
	dev = np.abs(vp_c0[c0_band] - pred[c0_band])
	worst = np.argmax(dev)
	assert dev.max() < 1e-4, (
		f"vp/c0 - 1 off the Yee prediction by {dev.max():.2e} "
		f"at lam = {lam[c0_band][worst]:.1f} cells "
		f"(measured {vp_c0[c0_band][worst]:+.3e}, predicted {pred[c0_band][worst]:+.3e})"
	)

# Test Ez(i, j, k) is equal to Ez(j, i, k)
def test_symmetry_x_y_swap(run):
	N = 64
	ez = run("fdtd_point", N=N, steps=90, srcaxis=2, outfield=2)[1].reshape(N,N,N)
	ex = run("fdtd_point", N=N, steps=90, srcaxis=0, outfield=0)[1].reshape(N,N,N)
	ey = run("fdtd_point", N=N, steps=90, srcaxis=1, outfield=1)[1].reshape(N,N,N)
	
	assert np.array_equal(ez, ex.transpose(1, 2, 0))
	assert np.array_equal(ez, ey.transpose(2, 0, 1))
	
	err = np.abs(ez - ez.transpose(1, 0, 2)).max() / np.abs(ez).max()
	assert err < 2e-6

# Check energy is constant during transmission in PEC cavity
def test_energy_conservation_PEC(run):
	N = 40
	NPML = 0
	tau = 4.0
	t0 = 25
	steps = 5000
	
	sidecar, test_data = run("fdtd_energy", N=N, npml=NPML, tau=tau, t0=t0, steps=steps)
	t, W = test_data.reshape(-1, 2).T
	
	S = sidecar['S']
	f = sidecar['f']
	
	d_PML = min(f - NPML, (N - 1 - NPML) - f)
	
	i0 = int(t0 + 6*tau)
	
	drift = np.abs(W[i0:] / W[i0] - 1).max()
	assert drift < 1e-7, f"Drift exceeds 1e-7: {drift}"

# Check energy is constant during transmission in vacuum, ignoring near field
# reactive energy and PML decay
def test_energy_conservation_PML(run):
	N = 160
	NPML = 16
	tau = 4.0
	t0 = 25
	steps = 500
	
	sidecar, test_data = run("fdtd_energy", N=N, npml=NPML, tau=tau, t0=t0, steps=steps)
	t, W = test_data.reshape(-1, 2).T
	
	S = sidecar['S']
	f = sidecar['f']
	
	d_PML = min(f - NPML, (N - 1 - NPML) - f)
	
	a = np.abs(np.diff(W)) / W.max()
	ipk = np.argmax(a)
	run_t, floor = 10, 1e-6
	roll = np.array([a[k:k+run_t].max() for k in range(len(a)-run_t)])
	quiet = roll[ipk:] < floor
	assert quiet.any(), "No quiet window found"
	
	i0 = int(t0 + 6*tau)
	i1 = int((t0 - 4*tau) + 0.9 * d_PML / S)
	
	assert i1 - i0 >= 10
	drift = np.abs(W[i0:i1+1] / W[i0] - 1).max()
	assert drift < 1e-5, f"Drift exceeds 0.0001: {drift}"

# Compare Ez pattern against Green's function in XZ and XY plane. Green's function:
# g(r, μ) = e^{-jkr}/r · [ (1−μ²)(1 − j/x − 1/x²) + μ²(2j/x + 2/x²) ]
# where x = kr, μ = cos(θ)
@pytest.mark.parametrize("lam", [ 40, 20, 15])
def test_omnidirectional_spreading(run, lam):
	N = 140
	C0 = 299792458.0
	#c = N // 2
	
	sidecar_xz, test_xz = run("fdtd_point_time", dtype=np.float32, N=N, plane=0)
	Exz = test_xz.reshape(-1,N,N)
	sidecar_xy, test_xy = run("fdtd_point_time", dtype=np.float32, N=N, plane=1)
	Exy = test_xy.reshape(-1,N,N)
	
	S = sidecar_xz['S']
	c = sidecar_xy['f']
	
	a, b = np.meshgrid(np.arange(N) - c, np.arange(N) - c, indexing="ij")
	r = np.hypot(a,b)
	mu = np.divide(b,r,out=np.zeros_like(r), where=r > 0)
	sel = (r >= 10) & (r <= 35)

	def shape(k, r, mu):
		x = k * r
		return np.exp(-1j*x) / r * ((1-mu**2) * (1-1j/x-1/x**2) + mu**2 * (2j/x+2/x**2))
		
	def dft(E,f):
		w = np.exp(-2j*np.pi*f*np.arange(E.shape[0]))
		return np.tensordot(w, E, axes=(0,0))
	
	def residual(E, mu, lam):
		F = dft(E, S / lam)
		meas = (F*r)[sel]
		model = (shape(2*np.pi/lam, r[sel], mu[sel]) * r[sel])
		C = np.vdot(model, meas) / np.vdot(model, model)
		return np.linalg.norm(meas - C * model) / np.linalg.norm(meas)
		
	def eps(lam, S):
		k = 2*np.pi/lam
		return k**2 * (1 - S**2) / 24
		
	def near(lam, r):
		x = 2*np.pi/lam * r
		return (1/r)**2 / x**2
		
	def tol_residual(lam, S, w=12.5, rmin=10):
		return 2.0*(eps(lam,S) * 2*np.pi/lam * w/np.sqrt(3) + near(lam, rmin)) + 1e-3
	
	def tol_spread(lam, r0=10, r1=24):
		return 1.5*(1/r0**2 - 1/r1**2) + near(lam, r0) + 1e-3
	
	# RMS Ez vs phasor field of short dipole
	resXZ = residual(Exz, mu, lam); assert resXZ < tol_residual(lam, S)
	resXY = residual(Exy, np.zeros_like(r), lam); assert resXY < tol_residual(lam, S)
	
	F_xz = dft(Exz, S/lam)
	F_xy = dft(Exy, S/lam)
	
	# Energy is constant along ray
	k = 2*np.pi/lam
	rr = np.arange(10, 25)
	ratio = np.abs(F_xz[c + rr, c]) / np.abs(shape(k, rr, 0.0))
	spread = np.ptp(ratio) / ratio.mean()
	assert spread < tol_spread(lam)
	
	# XY is uniform ring and matches xz equator
	kdx2 = k**2
	ring = (np.abs(r - 20) < 0.5)
	phi = np.arctan2(b,a)[ring]
	q = np.abs(F_xy[ring]) / np.abs(shape(k, r[ring], 0.0))
	q /= q.mean()
	X = np.c_[np.ones_like(phi), np.cos(phi), np.sin(phi),
		  np.cos(2*phi), np.sin(2*phi), np.cos(4*phi), np.sin(4*phi)]
	co, *_ = np.linalg.lstsq(X, q, rcond=None)
	h1, h2 = np.hypot(co[1], co[2]), np.hypot(co[3], co[4])
	c4 = co[5] / kdx2
	rms = np.sqrt(np.mean((q - X @ co)**2))
	assert h1 < 1e-5, f"lam={lam}: 1st harmonic {h1:.1e} (one side differs)"
	assert h2 < 1e-5, f"lam={lam}: 2nd harmonic {h2:.1e} (x and y differ)"
	assert rms < 1e-3, f"lam={lam}: ring residual {rms:.1e} after harmonic fit"
	if lam <= 20:
		assert -0.09 < c4 < -0.03, f"lam={lam}: cos(4phi) = {c4:+.3f}*(k*dx)^2, expected approx -0.06"
	
	# Ez(+x, z) == Ez(-x, z) in xz plane
	assert np.abs(
		F_xz[c+1:c+25, :] - \
		F_xz[c-1:c-25:-1, :]
	).max() < 1e-5 * np.abs(F_xz).max()
	
	R = 15
	meas_ratio = np.abs(F_xz[c, c + R]) / np.abs(F_xz[c + R, c])
	model_ratio = abs(shape(2*np.pi/lam, R, 1.0)) / abs(shape(2*np.pi/lam, R, 0.0))
	assert abs(meas_ratio / model_ratio - 1) < 0.05
