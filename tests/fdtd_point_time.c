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

typedef struct {
	int	N, steps, plane, npml, outfield, axis;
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

	int need = EXTENT + 2 * (c->npml + MARGIN);
	if (c->N < need) {
		fprintf(stderr, "N=%d too small, need >= %d\n", c->N, need);
		return 1;
	}

	return 0;
};

static const opt_t OPTS[] = {
	OPT(cfg_t, N,		1, INT_MAX,	"grid cells per side"),
	OPT(cfg_t, steps,	1, INT_MAX,	"time steps"),
	OPT(cfg_t, plane,	0, 1,		"0 = xz plane, 1 = xy plane"),
	OPT(cfg_t, npml,	0, INT_MAX,	"no of cells in CPML, 0 = no PML"),
	OPT(cfg_t, outfield,	0, 1,		"0 = E, 1 = H"),
	OPT(cfg_t, axis,	0, 2,		"0 = X, 1 = Y, 2 = Z"),
	OPT(cfg_t, dx,		DBL_MIN, 1.0,	"cell size, m"),
	OPT(cfg_t, out,		0, 0,		"output file name")
};
#define NOPTS (sizeof OPTS / sizeof OPTS[0])

static int write_bin(cfg_t* cfg, float* rec) {
	char buffer[256];
	int written = snprintf(buffer, sizeof(buffer), "%s.bin", cfg->out);
	
	if (written < 0 || (size_t)written >= sizeof(buffer)) {
		fprintf(stderr, "Filename is too long\n");
		return 1;
	}
	
	FILE *fp = fopen(buffer, "wb");
	if (!fp) { perror(buffer); return 1; }
	
	fwrite(rec, sizeof(float), (size_t)cfg->steps * cfg->N * cfg->N, fp);
	
	
	int err = ferror(fp);
	if (fclose(fp) != 0) {
		err = 1;
	}
	
	if (err) {
		fprintf(stderr, "%s: write failed\n", buffer);
		return 1;
	}
	
	return 0;
}

static int write_sidecar(cfg_t* cfg, float dt, float S, float tau, int t0, int f) {
	char buffer[256];
	int written = snprintf(buffer, sizeof(buffer), "%s.txt", cfg->out);
	
	if (written < 0 || (size_t)written >= sizeof(buffer)) {
		fprintf(stderr, "Filename is too long\n");
		return 1;
	}

	FILE *fp = fopen(buffer, "w");
	if (!fp) { perror(buffer); return 1; }
	
	fprintf(fp, "float:dt=%a\n", dt);
	fprintf(fp, "float:dx=%a\n", cfg->dx);
	fprintf(fp, "float:S=%a\n", S);
	fprintf(fp, "float:tau=%a\n", tau);
	fprintf(fp, "int:N=%d\n", cfg->N);
	fprintf(fp, "int:NPML=%d\n", cfg->npml);
	fprintf(fp, "int:outfield=%d\n", cfg->outfield);
	fprintf(fp, "int:axis=%d\n", cfg->axis);
	fprintf(fp, "int:steps=%d\n", cfg->steps);
	fprintf(fp, "int:plane=%d\n", cfg->plane);
	fprintf(fp, "int:t0=%d\n", t0);
	fprintf(fp, "int:f=%d\n", f);
	
	int err = ferror(fp);
	if (fclose(fp) != 0) {
		err = 1;
	}
	
	if (err) {
		fprintf(stderr, "%s: write failed\n", buffer);
		return 1;
	}
	
	return 0;
}

int main(int argc, char **argv) {
	cfg_t cfg = { 
		.N = 100,
		.steps = 200,
		.plane = 0,
		.npml = 16,
		.outfield = 0,
		.axis = 2,
		.dx = 5e-3,
		.out = "point_plane"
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
	
	float *rec = malloc((size_t)cfg.steps * cfg.N * cfg.N * sizeof(float));
	if (!rec) {
		fprintf(stderr, "Allocation failed\n");
		return 1;
	}

	grid_t g = create_grid(cfg.N);
	cpml_t pml = create_cpml(&g, k, (double)dt, &pp);
	
	float *written_field;
	if (cfg.outfield == 0) {
		written_field = (cfg.axis == 0) ? g.Ex : (cfg.axis == 1) ? g.Ey : g.Ez;
	} else  {
		written_field = cfg.axis == 0 ? g.Hx : cfg.axis == 1 ? g.Hy : g.Hz;
	}

	for (int i = 0; i < cfg.steps; i++) {
		update_H(&g, k);
		cpml_H(&g, &pml);
		update_E(&g, k);
		cpml_E(&g, &pml);

		float u = (float)(i - t0) / tau;

		g.Ez[f*g.sx + f*g.sy + f] += -2.0f * u * expf(-u*u);
		
		for (int a = 0; a < cfg.N; a++) {
			for (int b = 0; b < cfg.N; b++) {
				size_t cell = cfg.plane == 0 ? a*g.sx + f*g.sy + b
							     : a*g.sx + b*g.sy + f;
				rec[((size_t)i*cfg.N + a)*cfg.N + b] = written_field[cell];
			}
		}
	}
	
	if (write_bin(&cfg, rec)) {
		goto done;
	}
	
	if (write_sidecar(&cfg, dt, S, tau, t0, f)) {
		goto done;
	}

	status = 0;
	
	done:
		free(rec);
		
		destroy_cpml(&pml);
		destroy_grid(&g);

		return status;
}
