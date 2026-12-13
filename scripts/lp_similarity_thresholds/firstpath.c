#include <stdlib.h>
#include <stdint.h>

/* Global affine-gap DP matching Bio.Align's first optimal path.
 * Scores are scaled by two; ties prefer M, then Ix, then Iy at every
 * predecessor and at the endpoint. Packed statistics require n1+n2<65536.
 */
typedef struct { int s; uint32_t ml; } state;
static inline state best(state m, state x, state y) {
    if (x.s > m.s) m = x;
    if (y.s > m.s) m = y;
    return m;
}

int firstpath(const unsigned char *a, int na, const unsigned char *b, int nb,
              const int *mat, int stride, int *out) {
    const int NEG = -1000000000;
    if (na <= 0 || nb <= 0 || na + nb >= 65536) return -2;
    state *m = malloc((nb+1)*sizeof(state));
    state *x = malloc((nb+1)*sizeof(state));
    state *y = malloc((nb+1)*sizeof(state));
    if (!m || !x || !y) { free(m); free(x); free(y); return -1; }
    m[0] = (state){0,0}; x[0] = y[0] = (state){NEG,0};
    for (int j=1; j<=nb; j++) {
        m[j] = x[j] = (state){NEG,0};
        y[j] = (state){-20-(j-1),(uint32_t)j};
    }
    for (int i=1; i<=na; i++) {
        state dm=m[0], dx=x[0], dy=y[0];
        m[0] = y[0] = (state){NEG,0};
        x[0] = (state){-20-(i-1),(uint32_t)i};
        for (int j=1; j<=nb; j++) {
            state om=m[j], ox=x[j], oy=y[j];
            state nm=best(dm,dx,dy);
            nm.s += mat[a[i-1]*stride+b[j-1]];
            nm.ml += 1+((uint32_t)(a[i-1]==b[j-1])<<16);
            state px=om, qx=ox, rx=oy;
            px.s-=20; qx.s-=1; rx.s-=20;
            state nx=best(px,qx,rx); nx.ml++;
            state py=m[j-1], qy=x[j-1], ry=y[j-1];
            py.s-=20; qy.s-=20; ry.s-=1;
            state ny=best(py,qy,ry); ny.ml++;
            m[j]=nm; x[j]=nx; y[j]=ny;
            dm=om; dx=ox; dy=oy;
        }
    }
    state z=best(m[nb],x[nb],y[nb]);
    out[0]=z.s; out[1]=z.ml>>16; out[2]=z.ml&65535;
    free(m); free(x); free(y); return 0;
}
