#ifndef ENERGY_H
#define ENERGY_H

#include "fdtd.h"

typedef struct {
	int	nx, ny, nz, nzp;
	size_t	count;
	float	*Hx, *Hy, *Hz;
} hsnap_t;

hsnap_t create_hsnap(const grid_t *g);
void destroy_hsnap(hsnap_t *s);

void hsnap_save(hsnap_t *s, const grid_t *g);
double energy(const grid_t *g, const hsnap_t *s);

#endif
