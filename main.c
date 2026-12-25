#include <u.h>
#include <libc.h>
#include <thread.h>
#include "dat.h"
#include "fns.h"

AISessionConfig config;
int mainstacksize = 1024*1024;
static char *prompt;
static int maxctx;
static int mtp_k = -1;
static int mtp_fixed = 0;
static int draftvocab = 32768;
static int usegpu = 0;
static char *plepath;
static char *mtpfile;
static char *pplfile;
static char *logitsout;
static char *logitscmp;

static void
usage(void)
{
	fprint(2, "usage: ai/infer [-T temp] [-p topp] [-k topk] [-r reppen] [-n maxsteps] [-c maxctx] [-t threads] [-M mtp_k] [-V draft_vocab] [-F] [-G] [-X] [-Q quant|bf16] [-E plefile|none] [-W mtpfile] [-s sysprompt] [-P pplfile] [-L logits_out] [-K logits_ref] -m model [sysprompt] [prompt]\n");
	threadexitsall("usage");
}

static void
argparse(int argc, char **argv)
{
	memset(&config, 0, sizeof(config));
	config.° = 0.7f;
	config.topp = 0.8f;
	config.topk = 20;
	config.reppen = 1.0f;
	config.nthreads = 1;
	config.maxsteps = 256;

	ARGBEGIN {
	case 'T':
	case '°':
		config.° = (float)atof(EARGF(usage()));
		break;
	case 'p':
		config.topp = (float)atof(EARGF(usage()));
		break;
	case 'k':
		config.topk = atoi(EARGF(usage()));
		break;
	case 'r':
		config.reppen = (float)atof(EARGF(usage()));
		break;
	case 'n':
		config.maxsteps = atoi(EARGF(usage()));
		break;
	case 'c':
		maxctx = atoi(EARGF(usage()));
		break;
	case 't':
		config.nthreads = atoi(EARGF(usage()));
		break;
	case 'M':
		mtp_k = atoi(EARGF(usage()));
		break;
	case 'V':
		draftvocab = atoi(EARGF(usage()));
		break;
	case 'F':
		mtp_fixed = 1;
		break;
	case 'G':
		usegpu = 1;
		break;
	case 'X':
		config.phasesplit = 1;
		break;
	case 'E':
		plepath = EARGF(usage());
		break;
	case 'W':
		mtpfile = EARGF(usage());
		break;
	case 'm':
		config.model = EARGF(usage());
		break;
	case 's':
		config.sysprompt = EARGF(usage());
		break;
	case 'P':
		pplfile = EARGF(usage());
		break;
	case 'L':
		logitsout = EARGF(usage());
		break;
	case 'K':
		logitscmp = EARGF(usage());
		break;
	case 'Q':
		{
			char *a = EARGF(usage());
			if(strcmp(a, "quant") == 0)
				config.kvprec = KVQUANT;
			else if(strcmp(a, "bf16") == 0)
				config.kvprec = KVBF16;
			else
				usage();
		}
		break;
	default:
		usage();
	} ARGEND

	if(config.model == nil)
		usage();

	if(argc >= 2){
		config.sysprompt = argv[0];
		prompt = argv[1];
	}else if(argc == 1){
		prompt = argv[0];
	}else{
		prompt = nil;
	}
}

static long
readline(int fd, char *buf, long max)
{
	long i = 0, n;
	char c;

	while(i < max - 1){
		n = read(fd, &c, 1);
		if(n <= 0){
			if(i == 0)
				return -1;
			break;
		}
		if(c == '\n' || c == '\r')
			break;
		buf[i++] = c;
	}
	buf[i] = '\0';
	return i;
}

static void
metricsprint(AISession *session, vlong nprefill, vlong ngen, vlong starttime, vlong prefilltime, vlong endtime, int baseslot)
{
	char buf[2048];
	int n;

	n = metricscsvformatline(buf, sizeof(buf), 0, 0, endtime, session,
		nprefill, ngen, starttime, prefilltime, endtime, 0, 0, nil, baseslot);
	if(n > 0)
		write(2, buf, n);
	if(gpu.profformat != nil && getenv("AIGPU_PROF") != nil){
		char pbuf[4096];
		double genms = (double)(endtime - prefilltime) * 1e-6;
		gpu.profformat(pbuf, sizeof(pbuf), ngen, genms);
		if(pbuf[0] != '\0')
			write(2, pbuf, strlen(pbuf));
	}
}

static void
runprompt(AI *model, AISession *session, char *pbuf, int is_first_turn)
{
	vlong tok, starttime, prefilltime, endtime, ngen, pos0, nprefill;
	int i, maxs, baseslot;
	char *str;

	if(pbuf == nil || pbuf[0] == '\0')
		return;

	pos0 = (vlong)session->pos;
	starttime = nsec();
	metricsresetprefill();
	baseslot = metricsbaselineacquire();
	metricsbaselinetake(baseslot);
	poolsetgenerating(1);

	/* Only pass sysprompt on the first session turn */
	if(aichatprompt(session, is_first_turn ? config.sysprompt : nil, pbuf) < 0){
		poolsetgenerating(0);
		fprint(2, "aichatprompt prefill failed for '%s'\n", pbuf);
		metricsbaselinedrop(baseslot);
		return;
	}

	if(aichatthink(session) < 0){
		poolsetgenerating(0);
		fprint(2, "aichatthink prefill failed\n");
		metricsbaselinedrop(baseslot);
		return;
	}

	prefilltime = nsec();
	nprefill = (vlong)session->pos - pos0;
	if(gpu.profformat != nil && getenv("AIGPU_PROF_PF") != nil){
		char pbuf[4096];
		double pfms = (double)(prefilltime - starttime) * 1e-6;
		fprint(2, "=== PREFILL GPU PROFILE (%.1f ms, %lld tok, %.1f tok/s) ===\n",
			pfms, nprefill, pfms > 0 ? (double)nprefill * 1000.0 / pfms : 0.0);
		gpu.profformat(pbuf, sizeof(pbuf), nprefill, pfms);
		if(pbuf[0] != '\0')
			write(2, pbuf, strlen(pbuf));
	}
	metricsreset();
	metricsbaselinetake(baseslot);
	metricsresetmtp(session);

	maxs = session->config.maxsteps;
	if(maxs <= 0 || maxs > (int)model->maxseq)
		maxs = model->maxseq;

	ngen = 0;
	for(i = 0; i < maxs; i++){
		tok = aistep(session);
		if(tok < 0){
			fprint(2, "aistep failed\n");
			break;
		}
		if((u32int)tok == model->eos || (u32int)tok == model->imend)
			break;
		str = aidecode(model, (u32int)tok);
		if(str != nil)
			print("%s", str);
		ngen++;
		if(session->pos >= model->maxseq)
			break;
	}
	print("\n");

	endtime = nsec();
	metricsprint(session, nprefill, ngen, starttime, prefilltime, endtime, baseslot);
	metricsbaselinedrop(baseslot);
	metricsresetmtp(session);
	poolsetgenerating(0);
}

static int
dblcmp(const void *a, const void *b)
{
	double da, db;

	da = *(double*)a;
	db = *(double*)b;
	if(da < db)
		return -1;
	if(da > db)
		return 1;
	return 0;
}

static void
top20indices(float *arr, int n, int *out)
{
	int i, k, minidx;
	float minval;

	minidx = 0;
	minval = arr[0];
	for(k = 0; k < 20; k++){
		out[k] = k;
		if(arr[k] < minval){
			minval = arr[k];
			minidx = k;
		}
	}
	for(i = 20; i < n; i++){
		if(arr[i] > minval){
			out[minidx] = i;
			minidx = 0;
			minval = arr[out[0]];
			for(k = 1; k < 20; k++){
				if(arr[out[k]] < minval){
					minval = arr[out[k]];
					minidx = k;
				}
			}
		}
	}
}

static double
logsumexp(float *v, int n, int *top1)
{
	double m, s;
	int i, best;

	m = (double)v[0];
	best = 0;
	for(i = 1; i < n; i++){
		double x = (double)v[i];
		if(x > m){
			m = x;
			best = i;
		}
	}
	s = 0.0;
	for(i = 0; i < n; i++)
		s += exp((double)v[i] - m);
	if(top1 != nil)
		*top1 = best;
	return m + log(s);
}

static u32int*
pplloadtokens(AISession *session, AI *model, int *ntokout)
{
	int fd, maxtok, ntok;
	vlong flen;
	char *text;
	u32int *toks;

	fd = open(pplfile, OREAD);
	if(fd < 0)
		sysfatal("cannot open ppl file %s: %r", pplfile);
	flen = seek(fd, 0, 2);
	if(flen <= 0)
		sysfatal("empty ppl file %s", pplfile);
	seek(fd, 0, 0);
	text = malloc((ulong)flen + 1);
	if(text == nil)
		sysfatal("OOM reading ppl file");
	if(readn(fd, text, (long)flen) != flen)
		sysfatal("short read on %s: %r", pplfile);
	text[flen] = '\0';
	close(fd);

	maxtok = (int)flen + 16;
	toks = malloc((ulong)maxtok * sizeof(u32int));
	if(toks == nil)
		sysfatal("OOM allocating ppl tokens");
	ntok = aitokenize(session, text, toks, maxtok);
	free(text);
	if(ntok < 2)
		sysfatal("ppl file %s produced %d tokens (need >= 2)", pplfile, ntok);
	if(ntok > (int)model->maxseq){
		fprint(2, "ppl: truncating %d tokens to maxseq %ud\n", ntok, model->maxseq);
		ntok = (int)model->maxseq;
	}
	*ntokout = ntok;
	return toks;
}

static double
pplcomparestep(float *logits, float *ref, int nvocab, double logzq, long *top1hit, long *top20hit)
{
	double logzr, kl, qreftop;
	int reftop1, rank, v, a, b;
	int rtop20[20], qtop20[20];

	logzr = logsumexp(ref, nvocab, &reftop1);
	kl = 0.0;
	rank = 0;
	qreftop = (double)logits[reftop1];
	for(v = 0; v < nvocab; v++){
		double pr = exp((double)ref[v] - logzr);
		if(pr > 0.0)
			kl += pr * (((double)ref[v] - logzr) - ((double)logits[v] - logzq));
		if((double)logits[v] > qreftop)
			rank++;
	}
	if(kl < 0.0)
		kl = 0.0;
	if(rank == 0)
		(*top1hit)++;
	top20indices(ref, nvocab, rtop20);
	top20indices(logits, nvocab, qtop20);
	for(a = 0; a < 20; a++){
		for(b = 0; b < 20; b++){
			if(rtop20[a] == qtop20[b]){
				(*top20hit)++;
				break;
			}
		}
	}
	return kl;
}

static int
pplopenout(int nsteps, int nvocab)
{
	u32int hdr[3] = { 0x4C4F4731U, (u32int)nsteps, (u32int)nvocab };
	int fd;

	if(logitsout == nil)
		return -1;
	fd = create(logitsout, OWRITE, 0666);
	if(fd < 0)
		sysfatal("cannot create logits out %s: %r", logitsout);
	if(writenbytes(fd, hdr, sizeof(hdr)) < 0)
		sysfatal("write header failed on %s: %r", logitsout);
	return fd;
}

static int
pplopencmp(int *nsteps, int nvocab, vlong lbytes, float **refout, double **klsout)
{
	u32int hdr[3];
	int fd;

	if(logitscmp == nil)
		return -1;
	fd = open(logitscmp, OREAD);
	if(fd < 0)
		sysfatal("cannot open reference logits %s: %r", logitscmp);
	if(readn(fd, hdr, sizeof(hdr)) != sizeof(hdr))
		sysfatal("short header read on %s: %r", logitscmp);
	if(hdr[0] != 0x4C4F4731U || (int)hdr[2] != nvocab)
		sysfatal("logits header mismatch on %s (magic=%#ux nvocab=%ud vs %d)", logitscmp, hdr[0], hdr[2], nvocab);
	if((int)hdr[1] < *nsteps){
		fprint(2, "ppl: reference has %ud steps, clamping eval from %d\n", hdr[1], *nsteps);
		*nsteps = (int)hdr[1];
	}
	*refout = malloc((ulong)lbytes);
	*klsout = malloc((ulong)(*nsteps) * sizeof(double));
	if(*refout == nil || *klsout == nil)
		sysfatal("OOM allocating logits compare buffers");
	return fd;
}

static void
pplprintcmp(double *kls, int nsteps, double totkl, double maxkl, int maxkltok, long top1hit, long top20hit)
{
	int p99idx = (int)(0.99 * (double)(nsteps - 1)), trimn = nsteps - (nsteps / 100), ti;
	double trimsum = 0.0;

	qsort(kls, nsteps, sizeof(double), dblcmp);
	if(trimn < 1)
		trimn = 1;
	for(ti = 0; ti < trimn; ti++)
		trimsum += kls[ti];
	print("KL(P||Q): mean=%.6f  trim=%.6f  p99=%.6f  max=%.6f (@%d)  Top1=%.1f%% (%ld/%d)  Top20=%.1f%% (%ld/%d)\n",
		totkl / (double)nsteps, trimsum / (double)trimn, kls[p99idx], maxkl, maxkltok,
		100.0 * (double)top1hit / (double)nsteps, top1hit, nsteps,
		100.0 * (double)top20hit / (20.0 * (double)nsteps), top20hit, 20 * nsteps);
}

static void
runppl(AI *model, AISession *session)
{
	int outfd, cmpfd, ntok, nsteps, t, nvocab = (int)model->nvocab, maxkltok = 0;
	vlong t0, t1, lbytes = (vlong)nvocab * (vlong)sizeof(float);
	u32int *toks;
	float *logits, *ref = nil;
	double *kls = nil, totnll = 0.0, totkl = 0.0, maxkl = 0.0;
	long top1hit = 0, top20hit = 0;

	toks = pplloadtokens(session, model, &ntok);
	nsteps = ntok - 1;
	outfd = pplopenout(nsteps, nvocab);
	cmpfd = pplopencmp(&nsteps, nvocab, lbytes, &ref, &kls);

	aisessionreset(session);
	fprint(2, "ppl: evaluating %d steps (%d tokens, vocab=%d)...\n", nsteps, nsteps + 1, nvocab);
	t0 = nsec();
	poolsetgenerating(1);

	for(t = 0; t < nsteps; t++){
		double logzq, kl;

		logits = aiforward(session, &toks[t], 1, t);
		if(logits == nil)
			sysfatal("aiforward failed at step %d", t);
		if(outfd >= 0 && writenbytes(outfd, logits, lbytes) < 0)
			sysfatal("write logits failed at step %d: %r", t);

		logzq = logsumexp(logits, nvocab, nil);
		totnll += logzq - (double)logits[toks[t + 1]];

		if(cmpfd >= 0){
			if(readn(cmpfd, ref, (long)lbytes) != lbytes)
				sysfatal("short read on reference logits at step %d: %r", t);
			kl = pplcomparestep(logits, ref, nvocab, logzq, &top1hit, &top20hit);
			kls[t] = kl;
			totkl += kl;
			if(kl > maxkl){
				maxkl = kl;
				maxkltok = t;
			}
		}

		if(((t + 1) % 32) == 0 || t + 1 == nsteps){
			fprint(2, "\rstep %d/%d  PPL=%.4f", t + 1, nsteps, exp(totnll / (double)(t + 1)));
			if(cmpfd >= 0)
				fprint(2, "  KL=%.5f  Top1=%.1f%%  Top20=%.1f%%",
					totkl / (double)(t + 1),
					100.0 * (double)top1hit / (double)(t + 1),
					100.0 * (double)top20hit / (20.0 * (double)(t + 1)));
		}
	}

	poolsetgenerating(0);
	t1 = nsec();
	fprint(2, "\n");
	print("PPL (%d steps): %.4f (mean NLL %.6f, %.2f tok/s)\n",
		nsteps, exp(totnll / (double)nsteps), totnll / (double)nsteps,
		(double)nsteps / ((double)(t1 - t0) / 1e9));

	if(cmpfd >= 0){
		pplprintcmp(kls, nsteps, totkl, maxkl, maxkltok, top1hit, top20hit);
		close(cmpfd);
		free(ref);
		free(kls);
	}
	if(outfd >= 0)
		close(outfd);
	free(toks);
}

void
threadmain(int argc, char **argv)
{
	AI model;
	AISession session;
	static char linebuf[262144];
	vlong tstart, tload, tinit, tpool, twarm;
	int first;

	tstart = nsec();

	argparse(argc, argv);
	dispatchinit();
	if(usegpu){
		if(gpu.init == nil)
			sysfatal("GPU offload not compiled in");
		if(gpu.init(v3q4sub2bi8[0], v3log5e8) < 0)
			sysfatal("failed to initialize GPU offload");
	}

	poolinit(config.nthreads);
	tpool = nsec();

	if(aiload(&model, config.model, mtpfile) < 0)
		sysfatal("failed to load model %s: %r", config.model);
	model.krowb = (config.kvprec == KVBF16) ? 2 * (vlong)model.dhead : KVKROWBYTES(model.dhead);
	model.vrowb = (config.kvprec == KVBF16) ? 2 * (vlong)model.dhead : KVVROWBYTES(model.dhead);
	if(aipleopen(&model, plepath, config.model) < 0)
		sysfatal("failed to open PLE table: %r");
	if(maxctx > 0 && maxctx < model.maxseq)
		model.maxseq = maxctx;
	tload = nsec();

	if(aisessioninit(&session, &model, &config) < 0)
		sysfatal("failed to initialize session: %r");
	if(mtp_k >= 0)
		session.mtp_k = mtp_k;
	session.mtp_fixed = mtp_fixed;
	session.draftvocab = (draftvocab > 0) ? draftvocab : 0;
	tinit = nsec();

	aiwarmup(&session);
	twarm = nsec();

	fprint(2, "\n================ LOADER WALL-CLOCK TIMING BREAKDOWN ================\n");
	fprint(2, "init thread pool (%2d) : %8.3f s\n", config.nthreads, (double)(tpool - tstart) / 1e9);
	fprint(2, "load model (%s)  : %8.3f s\n", config.model, (double)(tload - tpool) / 1e9);
	fprint(2, "init runstate buffers  : %8.3f s\n", (double)(tinit - tload) / 1e9);
	fprint(2, "warmup runstate        : %8.3f s\n", (double)(twarm - tinit) / 1e9);
	fprint(2, "total startup delay    : %8.3f s\n", (double)(twarm - tstart) / 1e9);
	if(model.mtp_nlayers > 0)
		fprint(2, "MTP                    : %ud layers, draft=%d, vocab=%d (spec=%ud..%ud)\n",
			model.mtp_nlayers, session.mtp_k, session.draftvocab, model.specstart, model.nvocab);
	if(model.dflash != nil)
		fprint(2, "DFlash2                : %ud layers, block=%ud, draft=%d, swin=%ud, taps=%ud\n",
			model.dflash->nlayers, model.dflash->block_size, session.mtp_k,
			model.dflash->sliding_window, model.dflash->ntargetlayers);
	if(gpu.active != nil && gpu.active()){
		vlong vram = 0;
		int ngpu = 0;
		gpu.stats(&vram, &ngpu);
		fprint(2, "GPU spine offload      : %d tensors, %.2f GiB VRAM\n", ngpu, (double)vram / (1024.0 * 1024.0 * 1024.0));
	}
	fprint(2, "====================================================================\n\n");

	first = 1;

	if(pplfile != nil){
		runppl(&model, &session);
	} else if(prompt != nil){
		runprompt(&model, &session, prompt, first);
	} else {
		for(;;){
			print(">>> ");
			if(readline(0, linebuf, sizeof(linebuf)) < 0){
				print("\n");
				break;
			}

			if(linebuf[0] == '\0')
				continue;

			if(strcmp(linebuf, "/q") == 0 || strcmp(linebuf, "quit") == 0 || strcmp(linebuf, "exit") == 0)
				break;

			runprompt(&model, &session, linebuf, first);
			first = 0;
		}
	}
	aisessionfree(&session);
	aifree(&model);
	threadexitsall(nil);
}