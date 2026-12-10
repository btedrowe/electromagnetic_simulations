import hashlib, json, os, subprocess
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "build" / "opt" / "bin"
RUNS = ROOT / "runs"; RUNS.mkdir(exist_ok=True)

def pytest_sessionstart(session):
	if hasattr(session.config, "workerinput"):
		return
	
	try:
		subprocess.run(
			["make", "opt"],
			check=True,
			capture_output=True,
			text=True,
		)
	except subprocess.CalledProcessError as exc:
		pytest.exit(
			f"C build failed (exit code {exc.returncode}):\n{exc.stderr}",
			returncode=1,
		)

@pytest.fixture(scope="session")
def run():
	def _run(prog, threads=1, dtype=np.float64, **params):
		key = json.dumps([prog, threads, params], sort_keys=True)
		tag = hashlib.sha1(key.encode()).hexdigest()[:10]
		out = RUNS / f"{prog}_{tag}.bin"
		if not out.exists():
			args = [str(EXE / prog), f"out={out}"] + [f"{k}={v}" for k, v in params.items()]
			env = dict(os.environ, OMP_NUM_THREADS=str(threads))
			r = subprocess.run(args, env=env, capture_output=True, text=True, timeout=600)
			assert r.returncode == 0, f"{prog} failed:\n{r.stderr}"
		return np.fromfile(out, dtype=dtype)
	return _run
