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
static char *pplfile;
static char *logitsout;
static char *logitscmp;

static void
usage(void)
{
	fprint(2, "usage: ai/infer [-T temp] [-p topp] [-k topk] [-r reppen] [-n maxsteps] [-c maxctx] [-t threads] [-M mtp_k] [-V draft_vocab] [-F] [-s sysprompt] [-P pplfile] [-L logits_out] [-K logits_ref] -m model [sysprompt] [prompt]\n");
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
metricsprint(AI *model, AISession *session, vlong nprefill, vlong ngen, vlong starttime, vlong prefilltime, vlong endtime)
{
	char *buf;
	int n;

	buf = malloc(16384);
	if(buf == nil)
		return;
	n = metricsformat(buf, 16384, model, session, nprefill, ngen, starttime, prefilltime, endtime, 0);
	if(n > 0)
		write(2, buf, n);
	free(buf);
}

static void
runprompt(AI *model, AISession *session, AISessionSnapshot *snap, u32int *gentokens, u32int *nonthinktokens, char *pbuf, int is_first_turn)
{
	vlong tok, starttime, prefilltime, endtime, ngen, pos0, nprefill;
	int i, maxs;
	char *str;

	if(pbuf == nil || pbuf[0] == '\0')
		return;

	pos0 = (vlong)session->pos;
	starttime = nsec();
	poolsetgenerating(1);

	/* Only pass sysprompt on the first session turn */
	if(aichatprompt(session, is_first_turn ? config.sysprompt : nil, pbuf) < 0){
		poolsetgenerating(0);
		fprint(2, "aichatprompt prefill failed for '%s'\n", pbuf);
		return;
	}

	/* Snapshot before <think>\n so aistripthink rolls back to <|im_start|>assistant\n. */
	aisnapsave(session, snap);
	if(aichatthink(session) < 0){
		poolsetgenerating(0);
		fprint(2, "aichatthink prefill failed\n");
		return;
	}

	prefilltime = nsec();
	nprefill = (vlong)session->pos - pos0;
	metricsreset();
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
		gentokens[ngen] = (u32int)tok;
		str = aidecode(model, (u32int)tok);
		if(str != nil)
			print("%s", str);
		ngen++;
		if(session->pos >= model->maxseq)
			break;
	}
	print("\n");

	endtime = nsec();
	metricsprint(model, session, nprefill, ngen, starttime, prefilltime, endtime);
	metricsresetmtp(session);

	if(aistripthink(session, snap, gentokens, (int)ngen, nonthinktokens) < 0)
		fprint(2, "non-thinking prefill rollback failed: %r\n");
	poolsetgenerating(0);
}

static int
writeall(int fd, void *buf, vlong n)
{
	uchar *p;
	vlong left;
	long w, chunk;

	p = buf;
	left = n;
	while(left > 0){
		chunk = left > 1048576 ? 1048576 : (long)left;
		w = write(fd, p, chunk);
		if(w <= 0)
			return -1;
		p += w;
		left -= w;
	}
	return 0;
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

static void
runppl(AI *model, AISession *session)
{
	int fd, outfd, cmpfd;
	vlong flen, t0, t1, lbytes;
	char *text;
	u32int *toks;
	u32int hdr[3];
	int maxtok, ntok, nsteps, t, v, nvocab;
	float *logits, *ref;
	double *kls;
	double tot_nll, tot_kl, max_kl, p99_kl;
	int max_kl_tok;
	long top1_hit, top20_hit;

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
	nsteps = ntok - 1;
	nvocab = (int)model->nvocab;
	lbytes = (vlong)nvocab * (vlong)sizeof(float);

	outfd = -1;
	if(logitsout != nil){
		outfd = create(logitsout, OWRITE, 0666);
		if(outfd < 0)
			sysfatal("cannot create logits out %s: %r", logitsout);
		hdr[0] = 0x4C4F4731U;
		hdr[1] = (u32int)nsteps;
		hdr[2] = (u32int)nvocab;
		if(writeall(outfd, hdr, sizeof(hdr)) < 0)
			sysfatal("write header failed on %s: %r", logitsout);
	}

	cmpfd = -1;
	ref = nil;
	kls = nil;
	if(logitscmp != nil){
		cmpfd = open(logitscmp, OREAD);
		if(cmpfd < 0)
			sysfatal("cannot open reference logits %s: %r", logitscmp);
		if(readn(cmpfd, hdr, sizeof(hdr)) != sizeof(hdr))
			sysfatal("short header read on %s: %r", logitscmp);
		if(hdr[0] != 0x4C4F4731U || (int)hdr[2] != nvocab)
			sysfatal("logits header mismatch on %s (magic=%#ux nvocab=%ud vs %d)", logitscmp, hdr[0], hdr[2], nvocab);
		if((int)hdr[1] < nsteps){
			fprint(2, "ppl: reference has %ud steps, clamping eval from %d\n", hdr[1], nsteps);
			nsteps = (int)hdr[1];
		}
		ref = malloc((ulong)lbytes);
		kls = malloc((ulong)nsteps * sizeof(double));
		if(ref == nil || kls == nil)
			sysfatal("OOM allocating logits compare buffers");
	}

	aisessionreset(session);
	tot_nll = 0.0;
	tot_kl = 0.0;
	max_kl = 0.0;
	max_kl_tok = 0;
	top1_hit = 0;
	top20_hit = 0;

	fprint(2, "ppl: evaluating %d steps (%d tokens, vocab=%d)...\n", nsteps, nsteps + 1, nvocab);
	t0 = nsec();
	poolsetgenerating(1);

	for(t = 0; t < nsteps; t++){
		double logzq, nll;

		logits = aiforward(session, &toks[t], 1, t);
		if(logits == nil)
			sysfatal("aiforward failed at step %d", t);

		if(outfd >= 0){
			if(writeall(outfd, logits, lbytes) < 0)
				sysfatal("write logits failed at step %d: %r", t);
		}

		logzq = logsumexp(logits, nvocab, nil);
		nll = logzq - (double)logits[toks[t + 1]];
		tot_nll += nll;

		if(cmpfd >= 0){
			double logzr, kl;
			int ref_top1, rank;

			if(readn(cmpfd, ref, (long)lbytes) != lbytes)
				sysfatal("short read on reference logits at step %d: %r", t);

			logzr = logsumexp(ref, nvocab, &ref_top1);

			kl = 0.0;
			rank = 0;
			{
				double q_reftop = (double)logits[ref_top1];
				for(v = 0; v < nvocab; v++){
					double pr = exp((double)ref[v] - logzr);
					double logpq = (double)logits[v] - logzq;
					double logpr = (double)ref[v] - logzr;
					if(pr > 0.0)
						kl += pr * (logpr - logpq);
					if((double)logits[v] > q_reftop)
						rank++;
				}
			}
			if(kl < 0.0)
				kl = 0.0;
			kls[t] = kl;
			tot_kl += kl;
			if(kl > max_kl){
				max_kl = kl;
				max_kl_tok = t;
			}
			if(rank == 0)
				top1_hit++;
			{
				int rtop20[20], qtop20[20], a, b;
				top20indices(ref, nvocab, rtop20);
				top20indices(logits, nvocab, qtop20);
				for(a = 0; a < 20; a++){
					for(b = 0; b < 20; b++){
						if(rtop20[a] == qtop20[b]){
							top20_hit++;
							break;
						}
					}
				}
			}
		}

		if(((t + 1) % 32) == 0 || t + 1 == nsteps){
			double cur_ppl = exp(tot_nll / (double)(t + 1));
			fprint(2, "\rstep %d/%d  PPL=%.4f", t + 1, nsteps, cur_ppl);
			if(cmpfd >= 0)
				fprint(2, "  KL=%.5f  Top1=%.1f%%  Top20=%.1f%%",
					tot_kl / (double)(t + 1),
					100.0 * (double)top1_hit / (double)(t + 1),
					100.0 * (double)top20_hit / (20.0 * (double)(t + 1)));
		}
	}

	poolsetgenerating(0);
	t1 = nsec();
	fprint(2, "\n");
	print("PPL (%d steps): %.4f (mean NLL %.6f, %.2f tok/s)\n",
		nsteps, exp(tot_nll / (double)nsteps), tot_nll / (double)nsteps,
		(double)nsteps / ((double)(t1 - t0) / 1e9));

	if(cmpfd >= 0){
		int p99idx, trimn, ti;
		double trimsum = 0.0;
		qsort(kls, nsteps, sizeof(double), dblcmp);
		p99idx = (int)(0.99 * (double)(nsteps - 1));
		p99_kl = kls[p99idx];
		trimn = nsteps - (nsteps / 100);
		if(trimn < 1) trimn = 1;
		for(ti = 0; ti < trimn; ti++)
			trimsum += kls[ti];
		print("KL(P||Q): mean=%.6f  trim=%.6f  p99=%.6f  max=%.6f (@%d)  Top1=%.1f%% (%ld/%d)  Top20=%.1f%% (%ld/%d)\n",
			tot_kl / (double)nsteps, trimsum / (double)trimn, p99_kl, max_kl, max_kl_tok,
			100.0 * (double)top1_hit / (double)nsteps, top1_hit, nsteps,
			100.0 * (double)top20_hit / (20.0 * (double)nsteps), top20_hit, 20 * nsteps);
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
	AISessionSnapshot snap;
	u32int *gentokens, *nonthinktokens;
	static char linebuf[65536];
	vlong tstart, tload, tinit, tpool, twarm;
	int first;

	tstart = nsec();

	argparse(argc, argv);
	dispatchinit();
	if(usegpu){
		v3lutsinit();
		if(gpuinit(v3q4sub2bi8[0], v3log5e8) < 0)
			sysfatal("failed to initialize GPU offload");
	}

	poolinit(config.nthreads);
	tpool = nsec();

	if(aiload(&model, config.model) < 0)
		sysfatal("failed to load model %s: %r", config.model);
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
	if(gpuactive()){
		vlong vram = 0;
		int ngpu = 0;
		gpustats(&vram, &ngpu);
		fprint(2, "GPU spine offload      : %d tensors, %.2f GiB VRAM\n", ngpu, (double)vram / (1024.0 * 1024.0 * 1024.0));
	}
	fprint(2, "====================================================================\n\n");

	if(aisnapinit(&session, &snap) < 0)
		sysfatal("failed to initialize session snapshot: %r");
	gentokens = mallocz((vlong)model.maxseq * sizeof(u32int), 0);
	nonthinktokens = mallocz((vlong)model.maxseq * sizeof(u32int), 0);
	if(gentokens == nil || nonthinktokens == nil)
		sysfatal("OOM allocating token rollback buffers");

	first = 1;

	if(pplfile != nil){
		runppl(&model, &session);
	} else if(prompt != nil){
		runprompt(&model, &session, &snap, gentokens, nonthinktokens, prompt, first);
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

			runprompt(&model, &session, &snap, gentokens, nonthinktokens, linebuf, first);
			first = 0;
		}
	}
	free(gentokens);
	free(nonthinktokens);
	aisnapfree(&snap);
	aisessionfree(&session);
	aifree(&model);
	threadexitsall(nil);
}