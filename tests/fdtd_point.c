#include "fdtd.h"
#include "cpml.h"
#include "energy.h"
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
	int	N, steps, t0, npml, plane, srcaxis, outaxis, outfield, outrecord, every;
	double	tau, dx;
	const char *out;
} cfg_t;

static int validate(cfg_t *c) {
	if (c->tau <= 0.0) {
		fprintf(stderr, "tau must greater than 0.0\n");
		return 1;
	}
	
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
	OPT(cfg_t, t0,		0, INT_MAX,	"pulse start"),
	OPT(cfg_t, tau,		0.0, DBL_MAX,	"tau"),
	OPT(cfg_t, plane,	0, 1,		"0 = xz plane, 1 = xy plane"),
	OPT(cfg_t, srcaxis,	0, 2,		"E field axis driven by soft source, 0 = X, 1 = Y, 2 = Z"),
	OPT(cfg_t, outaxis,	0, 2,		"Field axis written to .bin, 0 = X, 1 = Y, 2 = Z"),
	OPT(cfg_t, outfield,	0, 1,		"Field saved to .bin, 0 = E, 1 = H"),
	OPT(cfg_t, outrecord,	0, 2,		"How much of EM field to save, 0 = energy, 1 = plane slice, 2 = 3D field"),
	OPT(cfg_t, every,	0, INT_MAX,	"Save every kth frame, 0 = only save last frame"),
	OPT(cfg_t, dx,		DBL_MIN, 1.0,	"cell size, m"),
	OPT(cfg_t, out,		0, 0,		"output file name for .bin data and .txt parameters")
};
#define NOPTS (sizeof OPTS / sizeof OPTS[0])

static int rec_volume(FILE *fp, const grid_t *g, const float *F, int N) {
	for (int i = 0; i < N; i++) {
		for (int j = 0; j < N; j++) {
			if (fwrite(&F[i*g->sx + j*g->sy], sizeof(float), N, fp) != (size_t)N) {
				return 1;
			}
		}
	}
	return 0;
}

static int rec_plane(FILE *fp, const grid_t *g, const float *F, int N, int plane, int f) {
	for (int i = 0; i < N; i++) {
		if (plane == 1) {
			for (int j = 0; j < N; j++) {
				if (fwrite(&F[i*g->sx + j*g->sy + f], sizeof(float), 1, fp) != 1) {
					return 1;
				}
			}
		
		} else {
			if (fwrite(&F[i*g->sx + f*g->sy], sizeof(float), N, fp) != (size_t)N) {
				return 1;
			}
		}
	}
	return 0;
}

static int write_sidecar(cfg_t* cfg, float dt, float S, int f) {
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
	fprintf(fp, "float:tau=%a\n", cfg->tau);
	fprintf(fp, "int:N=%d\n", cfg->N);
	fprintf(fp, "int:NPML=%d\n", cfg->npml);
	fprintf(fp, "int:plane=%d\n", cfg->plane);
	fprintf(fp, "int:srcaxis=%d\n", cfg->srcaxis);
	fprintf(fp, "int:outaxis=%d\n", cfg->outaxis);
	fprintf(fp, "int:outfield=%d\n", cfg->outfield);
	fprintf(fp, "int:outrecord=%d\n", cfg->outrecord);
	fprintf(fp, "int:every=%d\n", cfg->every);
	fprintf(fp, "int:steps=%d\n", cfg->steps);
	fprintf(fp, "int:f=%d\n", f);
	fprintf(fp, "int:t0=%d\n", cfg->t0);
	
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
		.t0 = 25,
		.plane = 0,
		.steps = 3000,
		.srcaxis = 2,
		.outaxis = 2,
		.outfield = 0,
		.outrecord = 2,
		.every = 0,
		.tau = 8.0,
		.dx = 5e-3,
		.out = "point"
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
	float *src_E = (cfg.srcaxis == 0) ? g.Ex : \
		   (cfg.srcaxis == 1) ? g.Ey : g.Ez;
	float *out_F = (cfg.outfield == 0) ?
		((cfg.outaxis == 0) ? g.Ex : (cfg.outaxis == 1) ? g.Ey : g.Ez) :
		((cfg.outaxis == 0) ? g.Hx : (cfg.outaxis == 1) ? g.Hy : g.Hz);
	
	FILE *fp = NULL;
	hsnap_t hs = { 0 };
	if (cfg.outrecord == 0) { hs = create_hsnap(&g); }
	
	char buffer[256];
	int written = snprintf(buffer, sizeof(buffer), "%s.bin", cfg.out);
	
	if (written < 0 || (size_t)written >= sizeof(buffer)) {
		fprintf(stderr, "Filename is too long\n");
		goto done;
	}
	
	fp = fopen(buffer, "wb");
	if (!fp) { perror(buffer); goto done; }

	for (int i = 0; i < cfg.steps; i++) {
		int last = (i == cfg.steps - 1);
		int take = cfg.every ? (i % cfg.every == 0) || last : last;
		int want_energy = take && cfg.outrecord == 0; // 0 -> energy
		
		if (want_energy) { hsnap_save(&hs, &g); }
		
		update_H(&g, k);
		cpml_H(&g, &pml);
		
		double W = want_energy ? energy(&g, &hs) : 0.0;
		
		update_E(&g, k);
		cpml_E(&g, &pml);

		float u = (float)(i - cfg.t0) / cfg.tau;
		src_E[f*g.sx + f*g.sy + f] += -2.0f * u * expf(-u*u);
		
		if (!take) continue;
		int err = 0;
		switch (cfg.outrecord) {
		case 2: err = rec_volume(fp, &g, out_F, cfg.N); break;
		case 1: err = rec_plane(fp, &g, out_F, cfg.N, cfg.plane, f); break;
		case 0: {
			double row[2] = { (i + 0.5) * dt, W };
			err = fwrite(row, sizeof row, 1, fp) != 1;
		}}
		
		if (err) {
			fprintf(stderr, "%s: write failed at step %d\n", buffer, i);
			
			goto done;
		}
	}
	
	int err = ferror(fp);
	if (fclose(fp) != 0) { err = 1; }
	fp = NULL;
	
	if (err) {
		fprintf(stderr, "%s: fclose failed\n", buffer);
		goto done;
	}
	
	if (write_sidecar(&cfg, dt, S, f)) {
		goto done;
	}
	
	status = 0;
	
	done:
		if (fp) { fclose(fp); }
		destroy_hsnap(&hs);
		destroy_cpml(&pml);
		destroy_grid(&g);
		
		return status;
}
