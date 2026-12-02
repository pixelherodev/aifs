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
writefile(char *name, char *data)
{
	char path[512];
	long n, off, len;
	int fd;

	snprint(path, sizeof(path), "%s/%s", sessdir, name);
	fd = open(path, OWRITE);
	if(fd < 0){
		fprint(2, "ai/infer: open %s: %r\n", path);
		return -1;
	}
	len = strlen(data);
	for(off = 0; off < len; off += n){
		n = write(fd, data + off, len - off);
		if(n <= 0){
			fprint(2, "ai/infer: write %s: %r\n", path);
			close(fd);
			return -1;
		}
	}
	close(fd);
	return 0;
}

static long
readline(int fd, char *buf, long max)
{
	long i = 0, n = 0;
	char c;

	while(i < max - 1){
		n = read(fd, &c, 1);
		if(n <= 0 || c == '\n' || c == '\r')
			break;
		buf[i++] = c;
	}
	buf[i] = '\0';
	return (i == 0 && n <= 0) ? -1 : i;
}

static int
runprompt(char *pbuf)
{
	char path[512], buf[4096];
	int fd;
	long n;

	if(pbuf == nil || pbuf[0] == '\0')
		return 0;
	if(writefile("prompt", pbuf) < 0)
		return -1;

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
	char linebuf[2048], ctlbuf[64];

	argparse(argc, argv);

	if(opensession() < 0)
		exits("clone");

	if(maxsteps >= 0){
		snprint(ctlbuf, sizeof(ctlbuf), "maxsteps %d\n", maxsteps);
		if(writefile("ctl", ctlbuf) < 0)
			exits("ctl");
	}
	if(sysprompt != nil && writefile("sysprompt", sysprompt) < 0)
		exits("sysprompt");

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
				writefile("ctl", "reset\n");
				continue;
			}
			runprompt(linebuf);
		}
	}
	if(clonefd >= 0)
		close(clonefd);
	exits(nil);
}
