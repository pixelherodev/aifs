#include <u.h>
#include <libc.h>
#include "gpu.h"

int
gpuinit(signed char *q4lut, float *log5lut)
{
	USED(q4lut); USED(log5lut);
	return -1;
}

int
gpuactive(void)
{
	return 0;
}

int
gpusupports(int kind, int rows, int cols)
{
	USED(kind); USED(rows); USED(cols);
	return 0;
}

int
gpuupload(int kind, int rows, int cols, int gsize, int ngroups, void *src, long long bbytes, long long tbytes)
{
	USED(kind); USED(rows); USED(cols); USED(gsize); USED(ngroups);
	USED(src); USED(bbytes); USED(tbytes);
	return 0;
}

int
gpuuploadfd(int kind, int rows, int cols, int gsize, int ngroups, int fd, long long fileoff, long long bbytes, long long tbytes, void *stage, long long stagesz)
{
	USED(kind); USED(rows); USED(cols); USED(gsize); USED(ngroups);
	USED(fd); USED(fileoff); USED(bbytes); USED(tbytes); USED(stage); USED(stagesz);
	return 0;
}

int
gpuuploadf32(float *src, long long nfloats)
{
	USED(src); USED(nfloats);
	return 0;
}

void
gpustats(long long *vrambytes, int *ntensors)
{
	*vrambytes = 0;
	*ntensors = 0;
}

int
gpusessioninit(GpuSessionCfg *cfg)
{
	USED(cfg);
	return 0;
}

void
gpusessionreset(int sessid)
{
	USED(sessid);
}

void
gpusessionfree(int sessid)
{
	USED(sessid);
}

void
gpusnapsave(int sessid, float *gdnstate, long long statesz, float *gdnconv, long long convsz)
{
	USED(sessid); USED(gdnstate); USED(statesz); USED(gdnconv); USED(convsz);
}

void
gpusnaprestore(int sessid, float *gdnstate, long long statesz, float *gdnconv, long long convsz)
{
	USED(sessid); USED(gdnstate); USED(statesz); USED(gdnconv); USED(convsz);
}

void
gpusnapkvsave(int sessid, unsigned short *kvpacked, unsigned short *mtpkvpacked, int npos, int mtpnpos)
{
	USED(sessid); USED(kvpacked); USED(mtpkvpacked); USED(npos); USED(mtpnpos);
}

void
gpusnapkvrestore(int sessid, unsigned short *kvpacked, unsigned short *mtpkvpacked, int npos, int mtpnpos)
{
	USED(sessid); USED(kvpacked); USED(mtpkvpacked); USED(npos); USED(mtpnpos);
}

void
gpugdnrollback(int sessid, int slot)
{
	USED(sessid); USED(slot);
}

void
gpuxupload(float *x, int dmodel, int ntok)
{
	USED(x); USED(dmodel); USED(ntok);
}

void
gpugdnlayer(GpuGdnDesc *d)
{
	USED(d);
}

void
gpuattnlayer(GpuAttnDesc *d)
{
	USED(d);
}

void
gpumoecommit(float *moedelta, float *shgate, int hasshared, int dmodel, int ntok)
{
	USED(moedelta); USED(shgate); USED(hasshared); USED(dmodel); USED(ntok);
}

void
gpufinalnormcls(GpuClsDesc *d)
{
	USED(d);
}

void
gpugemv1(float *out, long long outstride, int gpuid, void *xq8, int xq8stride, int ntok)
{
	USED(out); USED(outstride); USED(gpuid); USED(xq8); USED(xq8stride); USED(ntok);
}

void
gpugemv2(float *o1, long long s1, int id1, float *o2, long long s2, int id2, void *xq8, int xq8stride, int ntok)
{
	USED(o1); USED(s1); USED(id1); USED(o2); USED(s2); USED(id2);
	USED(xq8); USED(xq8stride); USED(ntok);
}

void
gpugemv3(float *o1, long long s1, int id1, float *o2, long long s2, int id2, float *o3, long long s3, int id3, void *xq8, int xq8stride, int ntok)
{
	USED(o1); USED(s1); USED(id1); USED(o2); USED(s2); USED(id2);
	USED(o3); USED(s3); USED(id3); USED(xq8); USED(xq8stride); USED(ntok);
}

void
gpusharedstart(int idw1, int idw3, int idw2, void *xq8, int xq8stride, int ntok)
{
	USED(idw1); USED(idw3); USED(idw2); USED(xq8); USED(xq8stride); USED(ntok);
}

void
gpusharedfinish(float *out, int dmodel, int ntok)
{
	USED(out); USED(dmodel); USED(ntok);
}

void
gpucls(float *logits, int nvocab, int gpuid, void *xq8, int xq8stride, int ntok, int r0a, int r1a, int r0b, int r1b)
{
	USED(logits); USED(nvocab); USED(gpuid); USED(xq8); USED(xq8stride);
	USED(ntok); USED(r0a); USED(r1a); USED(r0b); USED(r1b);
}
