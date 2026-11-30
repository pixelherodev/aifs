#include <u.h>
#include <libc.h>

static char *mtpt = "/mnt/ai";
static char sessdir[512];
static int clonefd = -1;
static char *sysprompt;
static char *prompt;
static int maxsteps = -1;

static void
usage(void)
{
	fprint(2, "usage: ai/infer [-m mtpt] [-M mtpt] [-n maxsteps] [-s sysprompt] [sysprompt] [prompt]\n");
	exits("usage");
}

static void
argparse(int argc, char **argv)
{
	ARGBEGIN {
	case 'm':
	case 'M':
		mtpt = EARGF(usage());
		break;
	case 'n':
		maxsteps = atoi(EARGF(usage()));
		break;
	case 's':
		sysprompt = EARGF(usage());
		break;
	default:
		usage();
	} ARGEND;

	if(argc >= 2){
		sysprompt = argv[0];
		prompt = argv[1];
	}else if(argc == 1){
		prompt = argv[0];
	}else{
		prompt = nil;
	}
}

static int
opensession(void)
{
	char path[512], buf[64];
	long n;
	int id;

	snprint(path, sizeof(path), "%s/clone", mtpt);
	clonefd = open(path, OREAD|ORCLOSE);
	if(clonefd < 0){
		fprint(2, "ai/infer: open %s: %r\n", path);
		return -1;
	}
	n = read(clonefd, buf, sizeof(buf) - 1);
	if(n <= 0){
		fprint(2, "ai/infer: read %s: %r\n", path);
		close(clonefd);
		clonefd = -1;
		return -1;
	}
	buf[n] = '\0';
	id = atoi(buf);
	snprint(sessdir, sizeof(sessdir), "%s/%d", mtpt, id);
	return 0;
}

static int
writectl(char *cmd)
{
	char path[512];
	int fd;
	long n, len;

	snprint(path, sizeof(path), "%s/ctl", sessdir);
	fd = open(path, OWRITE);
	if(fd < 0){
		fprint(2, "ai/infer: open %s: %r\n", path);
		return -1;
	}
	len = strlen(cmd);
	n = write(fd, cmd, len);
	if(n != len){
		fprint(2, "ai/infer: write %s: %r\n", path);
		close(fd);
		return -1;
	}
	close(fd);
	return 0;
}

static int
writesysprompt(char *sp)
{
	char *buf, *p;
	long cap, len;
	int rc;

	/* Quote with Plan 9 single quotes so parsecmd/tokenize keeps spaces in cb->f[1] */
	len = strlen(sp);
	cap = 16 + 2 * len;
	buf = malloc(cap);
	if(buf == nil)
		sysfatal("out of memory");
	p = buf;
	strcpy(p, "sysprompt '");
	p += 11;
	while(*sp != '\0'){
		if(*sp == '\''){
			*p++ = '\'';
			*p++ = '\'';
		}else{
			*p++ = *sp;
		}
		sp++;
	}
	*p++ = '\'';
	*p++ = '\n';
	*p = '\0';

	rc = writectl(buf);
	free(buf);
	return rc;
}

static long
readline(int fd, char *buf, long max)
{
	long i, n;
	char c;

	i = 0;
	n = 0;
	while(i < max - 1){
		n = read(fd, &c, 1);
		if(n <= 0)
			break;
		if(c == '\n' || c == '\r')
			break;
		buf[i++] = c;
	}
	buf[i] = '\0';
	if(i == 0 && n <= 0)
		return -1;
	return i;
}

static int
runprompt(char *pbuf)
{
	char path[512];
	char buf[4096];
	int fd;
	long n, off, len;

	if(pbuf == nil || pbuf[0] == '\0')
		return 0;

	snprint(path, sizeof(path), "%s/prompt", sessdir);
	fd = open(path, OWRITE);
	if(fd < 0){
		fprint(2, "ai/infer: open %s: %r\n", path);
		return -1;
	}
	len = strlen(pbuf);
	off = 0;
	while(off < len){
		n = write(fd, pbuf + off, len - off);
		if(n <= 0){
			fprint(2, "ai/infer: write %s: %r\n", path);
			close(fd);
			return -1;
		}
		off += n;
	}
	close(fd);

	snprint(path, sizeof(path), "%s/response", sessdir);
	fd = open(path, OREAD);
	if(fd < 0){
		fprint(2, "ai/infer: open %s: %r\n", path);
		return -1;
	}
	while((n = read(fd, buf, sizeof(buf))) > 0)
		write(1, buf, n);
	if(n < 0)
		fprint(2, "ai/infer: read %s: %r\n", path);
	close(fd);
	return 0;
}

void
main(int argc, char **argv)
{
	char linebuf[2048];
	char ctlbuf[64];

	argparse(argc, argv);

	if(opensession() < 0)
		exits("clone");

	if(maxsteps >= 0){
		snprint(ctlbuf, sizeof(ctlbuf), "maxsteps %d\n", maxsteps);
		if(writectl(ctlbuf) < 0)
			exits("ctl");
	}
	if(sysprompt != nil){
		if(writesysprompt(sysprompt) < 0)
			exits("ctl");
	}

	if(prompt != nil){
		if(runprompt(prompt) < 0)
			exits("prompt");
	}else{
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
			if(strcmp(linebuf, "/reset") == 0){
				writectl("reset\n");
				continue;
			}
			runprompt(linebuf);
		}
	}
	if(clonefd >= 0)
		close(clonefd);
	exits(nil);
}
