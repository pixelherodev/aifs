#define _GNU_SOURCE
#include <sched.h>
#undef _XOPEN_SOURCE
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
	cpu_set_t set;

	if(core < 0 || core >= CPU_SETSIZE)
		return;
	CPU_ZERO(&set);
	CPU_SET(core, &set);
	sched_setaffinity(0, sizeof(set), &set);
}
