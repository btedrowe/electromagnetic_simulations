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
			cwd=ROOT,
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
	TYPE_PARSERS = {
		"int": int,
		"float": float.fromhex,
		"str": str,
	}
	def _hash_executable(path):
		h = hashlib.sha1()
		with path.open("rb") as f:
			for chunk in iter(lambda: f.read(65536), b""):
				h.update(chunk)
		return h.hexdigest()[:10]
	def _load_sidecar(path):
		data: dict[str, int | float | str] = {}
		with open(path, "r", encoding="utf-8") as f:
			for line in f:
				line = line.strip()
				if not line or line.startswith("#"):
					continue
				type_tag, rest = line.split(":", 1)
				key, raw_val = rest.split("=", 1)
				parser = TYPE_PARSERS[type_tag.strip()]
				data[key.strip()] = parser(raw_val.strip())
		return data
		
	def _run(prog, cache=True, threads=1, dtype=np.float64, **params):
		key = json.dumps([prog, threads, params], sort_keys=True)
		tag = hashlib.sha1(key.encode()).hexdigest()[:10]
		
		exe_path = EXE / prog
		exe_hash = _hash_executable(exe_path)
		
		out = RUNS / f"{prog}_{exe_hash}_{tag}"
		
		if not cache or not (Path(f"{out}.bin").exists() and Path(f"{out}.txt").exists()):
			args = [str(EXE / prog), f"out={out}"] + [f"{k}={v}" for k, v in params.items()]
			env = dict(os.environ, OMP_NUM_THREADS=str(threads))
			r = subprocess.run(args, env=env, capture_output=True, text=True, timeout=600)
			assert r.returncode == 0, f"{prog} failed:\n{r.stderr}"
		return _load_sidecar(f"{out}.txt"), np.fromfile(f"{out}.bin", dtype=dtype)

	return _run
