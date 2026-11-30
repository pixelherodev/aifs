#include <cpuid.h>
#include <u.h>
#include <libc.h>
#include "port_p9p.h"
#include "dat.h"
#include "fns.h"

void
cpuid(ulong ax, ulong cx, Res *r)
{
	unsigned int a = 0, b = 0, c = 0, d = 0;

	__cpuid_count((unsigned int)ax, (unsigned int)cx, a, b, c, d);
	r->ax = a;
	r->bx = b;
	r->cx = c;
	r->dx = d;
}

void
cpupause(void)
{
	__asm__ __volatile__("pause" ::: "memory");
}

uvlong
p9pcycles(void)
{
	unsigned int lo, hi;
	__asm__ __volatile__("rdtsc" : "=a"(lo), "=d"(hi));
	return ((uvlong)hi << 32) | lo;
}

uvlong
xgetbv0(void)
{
	unsigned int lo, hi;
	__asm__ __volatile__("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
	return ((uvlong)hi << 32) | lo;
}

void
monitorx(void *addr)
{
	USED(addr);
}

void
mwaitx(void)
{
	cpupause();
}

int
iounit(int fd)
{
	USED(fd);
	return 0;
}

void
corewire(int core)
{
	USED(core);
}

/* SSE fallback stubs (unused on AVX2 CPUs; AVX2 kernels come from avx.s) */
void cvecaddf32(Tensor *dst, Tensor *src);
void crmsnormf32(Tensor *out, Tensor *in, Tensor *w, float scale);
float cvecsumsqf32(Tensor *src);

void vecaddf32_sse(Tensor *dst, Tensor *src) { cvecaddf32(dst, src); }
void rmsnormf32_sse(Tensor *out, Tensor *in, Tensor *w, float scale) { crmsnormf32(out, in, w, scale); }
float vecsumsqf32_sse(Tensor *src) { return cvecsumsqf32(src); }
