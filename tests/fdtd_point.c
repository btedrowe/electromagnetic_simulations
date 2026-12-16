#include "fdtd.h"
#include "cpml.h"
#include "units.h"
#include "cli.h"

#include "setup.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <limits.h>
#include <float.h>

typedef struct {
	int	N, steps, npml, srcaxis, outfield;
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
}

static const opt_t OPTS[] = {
	OPT(cfg_t, N,		1, INT_MAX,	"grid cells per side"),
	OPT(cfg_t, steps,	1, INT_MAX,	"time steps"),
	OPT(cfg_t, npml,	0, INT_MAX,	"no of cells in CPML, 0 = no PML"),
	OPT(cfg_t, srcaxis,	0, 2,		"E field axis driven by soft source, 0 = X, 1 = Y, 2 = Z"),
	OPT(cfg_t, outfield,	0, 2,		"Field saved to .bin, 0 = Ex, 1 = Ey, 2 = Ez"),
	OPT(cfg_t, dx,		DBL_MIN, 1.0,	"cell size, m"),
	OPT(cfg_t, out,		0, 0,		"output file name for .bin data and .txt parameters")
};
#define NOPTS (sizeof OPTS / sizeof OPTS[0])

int write_bin(cfg_t* cfg, grid_t* g) {
	char buffer[256];
	int written = snprintf(buffer, sizeof(buffer), "%s.bin", cfg->out);
	
	if (written < 0 || (size_t)written >= sizeof(buffer)) {
		fprintf(stderr, "Filename is too long\n");
		return 1;
	}
	
	FILE *fp = fopen(buffer, "wb");
	if (!fp) { perror(buffer); return 1; }
	double *row = malloc((size_t)g->nz * sizeof(double));
	if (!row) { fclose(fp); return 1; }
	
	float *E = (cfg->outfield == 0) ? g->Ex : \
		   (cfg->outfield == 1) ? g->Ey : g->Ez;
	
	for (int i = 0; i < cfg->N; i++) {
		for (int j = 0; j < cfg->N; j++) {
			const float *src = &E[i*g->sx + j*g->sy];
			for (int k = 0; k < g->nz; k++) {
				row[k] = src[k];
			}
			if (fwrite(row, sizeof(double), (size_t)g->nz, fp) != (size_t)g->nz) {
				fclose(fp);
				free(row);
				return 1;
			}
		}
	}
	
	int err = ferror(fp);
	if (fclose(fp) != 0) {
		err = 1;
	}
	
	if (err) {
		fprintf(stderr, "%s: write failed\n", buffer);
		free(row);
		return 1;
	}

	free(row);
	
	return 0;
}

int write_sidecar(cfg_t* cfg, float dt, float S, float tau, int t0, int f) {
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
	fprintf(fp, "int:srcaxis=%d\n", cfg->srcaxis);
	fprintf(fp, "int:outfield=%d\n", cfg->outfield);
	fprintf(fp, "int:steps=%d\n", cfg->steps);
	fprintf(fp, "int:f=%d\n", f);
	fprintf(fp, "int:t0=%d\n", t0);
	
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
		.N = 64,
		.npml = 16,
		.steps = 3000,
		.srcaxis = 2,
		.outfield = 2,
		.dx = 5e-3,
		.out = "point_ez"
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

	grid_t g = create_grid(cfg.N);
	cpml_t pml = create_cpml(&g, k, (double)dt, &pp);
	float *E = (cfg.srcaxis == 0) ? g.Ex : \
		   (cfg.srcaxis == 1) ? g.Ey : g.Ez;

	for (int i = 0; i < cfg.steps; i++) {
		update_H(&g, k);
		cpml_H(&g, &pml);
		update_E(&g, k);
		cpml_E(&g, &pml);

		float u = (float)(i - t0) / tau;

		E[f*g.sx + f*g.sy + f] += -2.0f * u * expf(-u*u);
	}
	
	if (write_bin(&cfg, &g)) {
		goto done;
	}
	
	if (write_sidecar(&cfg, dt, S, tau, t0, f)) {
		goto done;
	}
	
	status = 0;
	
	done:
		destroy_cpml(&pml);
		destroy_grid(&g);
		
		return status;
}
