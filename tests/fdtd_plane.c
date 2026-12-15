#include "fdtd.h"
#include "cpml.h"
#include "units.h"
#include "cli.h"

#include "setup.h"

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <limits.h>
#include <float.h>

#define PROBE_OFFSET 20

typedef struct {
	int	N, steps, x0, probe_d, npml;
	double	dx;
	const char *out;
} cfg_t;

static int validate(cfg_t *c) {
	if (c->npml > (c->N - 1) / 2) {
		fprintf(stderr, "npml=%d is too big\n", c->npml);
		return 1;
	}
	
	if (strlen(c->out) >= 256 - 4) {
		fprintf(stderr, "filename '%s' is too big\n", c->out);
		return 1;
	}

	int lo = c->npml + MARGIN;
	int hi = c->N - 1 - c->npml - MARGIN;
	
	if (c->x0 < 0) c->x0 = lo;
	
	if (c->x0 < lo || c->x0 > hi) {
		fprintf(stderr, "x0=%d out of range for N=%d: need %d <= x0 <= %d\n",
			c->x0, c->N, lo, hi);
		return 1;
	}
	
	int p2 = c->x0 + PROBE_OFFSET + c->probe_d;
	if (p2 > hi) {
		fprintf(stderr, "probes reach x=%d, past the PML clearance limit %d; \
			lower x0 or probe_d, or raise N\n", p2, hi);
		return 1;
	}
	
	int need = EXTENT + 2 * (c->npml + MARGIN);
	if (c->N < need) {
		fprintf(stderr, "N=%d too small, need >= %d\n", c->N, need);
		return 1;
	}
	
	return 0;
}

static const opt_t OPTS[] = {
	OPT(cfg_t, N,		1, INT_MAX,	"grid cells per side"),
	OPT(cfg_t, steps,	1, INT_MAX,	"time steps"),
	OPT(cfg_t, npml,	0, INT_MAX,	"no of cells in CPML, 0 = no PML"),
	OPT(cfg_t, x0,		-1, INT_MAX,	"grid yz plane location (-1 = auto)"),
	OPT(cfg_t, probe_d,	1, INT_MAX,	"spacing between two probes"),
	OPT(cfg_t, dx,		DBL_MIN, 1.0,	"cell size, m"),
	OPT(cfg_t, out,		0, 0,		"output file name")
};
#define NOPTS (sizeof OPTS / sizeof OPTS[0])

int write_bin(cfg_t* cfg, double* rec) {
	char buffer[256];
	int written = snprintf(buffer, sizeof(buffer), "%s.bin", cfg->out);
	
	if (written < 0 || (size_t)written >= sizeof(buffer)) {
		fprintf(stderr, "Filename is too long\n");
		return 1;
	}
	
	FILE *fp = fopen(buffer, "wb");
	if (!fp) { return 1; }
	size_t n = (size_t)cfg->steps * 3;
	
	if (fwrite(rec, sizeof(double), n, fp) != n) {
		fprintf(stderr, "Write failed\n");
		fclose(fp);
		return 1;
	}
	
	fclose(fp);
	
	return 0;
}

int write_sidecar(cfg_t* cfg, float dt, float S, float tau, int t0, int x0) {
	char buffer[256];
	int written = snprintf(buffer, sizeof(buffer), "%s.txt", cfg->out);
	
	if (written < 0 || (size_t)written >= sizeof(buffer)) {
		fprintf(stderr, "Filename is too long\n");
		return 1;
	}

	FILE *fp = fopen(buffer, "w");
	if (!fp) { return 1; }
	
	fprintf(fp, "float:dt=%a\n", dt);
	fprintf(fp, "float:dx=%a\n", cfg->dx);
	fprintf(fp, "float:S=%a\n", S);
	fprintf(fp, "float:tau=%a\n", tau);
	fprintf(fp, "int:N=%d\n", cfg->N);
	fprintf(fp, "int:x0=%d\n", x0);
	fprintf(fp, "int:NPML=%d\n", cfg->npml);
	fprintf(fp, "int:steps=%d\n", cfg->steps);
	fprintf(fp, "int:t0=%d\n", t0);
	
	fclose(fp);
	return 0;
}

int main(int argc, char **argv) {
	cfg_t cfg = { 
		.N = 128,
		.steps = 3000,
		.x0 = 64,
		.probe_d = 10,
		.npml = 16,
		.dx = 5e-3,
		.out = "plane_ez"
	};
	
	int rc = cli_parse(argc, argv, &cfg, OPTS, NOPTS);
	if (rc) {
		return rc == 2 ? 0 : 1;
	}
	
	if (validate(&cfg)) { return 1; }
	
	int status = 1;
	
	float S = 0.90 / sqrtf(3);
	float dt = S * cfg.dx / C0;
	float k = (float)(C0 * dt / cfg.dx);

	int t0 = 25;
	float tau = 8.0;

	int f = cfg.N / 2;

	pml_params_t pp = {
		.npml = cfg.npml,
		.m = 3,
		.sigma_max = 0.8 * (3 + 1) / (ETA0 * cfg.dx),
		.kappa_max = 5.0,
		.alpha_max = 0.1 / (ETA0 * cfg.dx),
		.eps0 = EPS0
	};
	
	double *rec = malloc((size_t)cfg.steps * 3 * sizeof(double));
	if (!rec) {
		fprintf(stderr, "Allocation failed\n");
		return 1;
	}

	grid_t g = create_grid(cfg.N);
	cpml_t pml = create_cpml(&g, k, (double)dt, &pp);
	/*
	const int x0 = cfg.x0, x1 = g.nx - cfg.x0;
	const int y0 = cfg.x0, y1 = g.ny - cfg.x0;
	const int z0 = cfg.x0, z1 = g.nz - cfg.x0;
	
	const int off = 2;*/

	for (int i = 0; i < cfg.steps; i++) {
		update_H(&g, k);
		cpml_H(&g, &pml);
		
		update_E(&g, k);
		cpml_E(&g, &pml);

		float u = (float)(i - t0) / tau;

		for (int j = 1; j < g.ny - 1; j++) {
			for (int kk = 1; kk < g.nz - 1; kk++) {
				g.Ez[cfg.x0*g.sx + j*g.sy + kk] += -2.0f * u * expf(-u*u);
			}
		}
		
		const int p1 = cfg.x0 + PROBE_OFFSET;
		const int p2 = p1 + cfg.probe_d;
		
		rec[3*i + 0] = (i + 0.5) * dt;
		rec[3*i + 1] = g.Ez[p1*g.sx + f*g.sy + f];
		rec[3*i + 2] = g.Ez[p2*g.sx + f*g.sy + f];
	}

	if (write_bin(&cfg, rec)) {
		goto done;
	}
	
	if (write_sidecar(&cfg, dt, S, tau, t0, cfg.x0)) {
		goto done;
	}
	
	status = 0;
	
	done: 
		free(rec);
		
		destroy_cpml(&pml);
		destroy_grid(&g);

		return status;
}
