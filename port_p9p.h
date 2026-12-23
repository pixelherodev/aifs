#ifndef PORT_P9P_H
#define PORT_P9P_H

#define PLAN9PORT 1

#include <u.h>
#include <libc.h>

/* sysfatal() never returns. The portable libc.h declares it without the
 * attribute, so GCC 16's -Warray-bounds flags guarded array reads such as
 * kindinfo[kind] after an `if(kind<0||kind>=Nkind) sysfatal(...)` check as
 * false positives. Declaring it noreturn here restores the invariant. */
extern void sysfatal(char*, ...) __attribute__((noreturn));

extern void cpupause(void);
extern uvlong p9pcycles(void);

#define pause cpupause
#define cycles(p) (*(p) = p9pcycles())
#define coherence() __sync_synchronize()
#define ainc(p) __sync_add_and_fetch((p), 1)

static inline int
isdigitrune(Rune r)
{
	return r >= '0' && r <= '9';
}

#endif
