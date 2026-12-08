#include "energy.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static int layout_matches(const grid_t *g, const hsnap_t *s) {
	return \
		(s->nx == g->nx) && \
		(s->ny == g->ny) && \
		(s->nz == g->nz) && \
		(s->nzp == g->nzp);
}

hsnap_t create_hsnap(const grid_t *g) {
	hsnap_t s = {
		.nx = g->nx,
		.ny = g->ny,
		.nz = g->nz,
		.nzp = g->nzp,
		.count = (size_t)g->nx * g->ny * g->nzp
	};
	s.Hx = calloc(s.count, sizeof(float));
	s.Hy = calloc(s.count, sizeof(float));
	s.Hz = calloc(s.count, sizeof(float));
	
	if (!s.Hx || !s.Hy || !s.Hz) {
		fprintf(stderr, "Allocation failed\n");
		exit(1);
	}
	
	return s;
}

void destroy_hsnap(hsnap_t *s) {
	free(s->Hx);
	free(s->Hy);
	free(s->Hz);
	s->Hx = s->Hy = s->Hz = NULL;
}

void hsnap_save(hsnap_t *s, const grid_t *g) {
	if (!layout_matches(g,s)) {
		fprintf(stderr, "hsnap_save: layout mismatch\n");
		exit(1);
	}
	size_t bytes = s->count * sizeof(float);
	memcpy(s->Hx, g->Hx, bytes);
	memcpy(s->Hy, g->Hy, bytes);
	memcpy(s->Hz, g->Hz, bytes);
}

double energy(const grid_t *g, const hsnap_t *s) {
	if (
		!layout_matches(g,s) || \
		s->Hx == g->Hx || \
		s->Hy == g->Hz || \
		s->Hz == g->Hy
	) { return NAN; }

	double sum = 0.0;
	#pragma omp parallel for reduction(+:sum) schedule(static)
	for (int i = 0; i < g->nx; i++) {
		for (int j = 0; j < g->ny; j++) {
			size_t base = (size_t)i*g->sx + (size_t)j*g->sy;
			for (int k = 0; k < g->nz; k++) {
				size_t c = base + k;
				double ex = g->Ex[c], ey = g->Ey[c], ez = g->Ez[c];
				sum += ex*ex + ey*ey + ez*ez \
					+ (double)s->Hx[c] * g->Hx[c] \
					+ (double)s->Hy[c] * g->Hy[c] \
					+ (double)s->Hz[c] * g->Hz[c];
			}
		}
	}
	
	return 0.5 * sum;
}
