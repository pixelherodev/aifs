#include <u.h>
#include <libc.h>
#include "dat.h"
#include "fns.h"

static int
appendtok(u32int *dst, int pos, int max, u32int tok)
{
	if(pos < 0 || pos >= max)
		return -1;
	dst[pos] = tok;
	return pos + 1;
}

static int
appendstr(AISession *s, u32int *dst, int pos, int max, char *str)
{
	int n;

	if(pos < 0)
		return -1;
	n = aitokenize(s, str, dst + pos, max - pos);
	if(n < 0)
		return -1;
	return pos + n;
}

static int
chatpackbegin(AISession *s, u32int *buf, int ntok, int maxbuf, char *role)
{
	/* Turn prefix: <|im_start|><role>\n */
	ntok = appendtok(buf, ntok, maxbuf, s->ai->imstart);
	ntok = appendstr(s, buf, ntok, maxbuf, role);
	return appendstr(s, buf, ntok, maxbuf, "\n");
}

static int
chatpackassistant(AISession *s, u32int *buf, int ntok, int maxbuf)
{
	return chatpackbegin(s, buf, ntok, maxbuf, "assistant");
}

int
aichatthink(AISession *s)
{
	u32int tokbuf[16];
	int ntok = 0;

	if(s->ai->thinkstart == 0 || s->ai->thinkstart >= s->ai->nvocab)
		return 0;

	ntok = appendtok(tokbuf, ntok, nelem(tokbuf), s->ai->thinkstart);
	if(s->config.nothink){
		if(s->ai->thinkend == 0 || s->ai->thinkend >= s->ai->nvocab)
			return 0;
		ntok = appendstr(s, tokbuf, ntok, nelem(tokbuf), "\n\n");
		ntok = appendtok(tokbuf, ntok, nelem(tokbuf), s->ai->thinkend);
		ntok = appendstr(s, tokbuf, ntok, nelem(tokbuf), "\n\n");
		s->inthink = 0;
	} else {
		ntok = appendstr(s, tokbuf, ntok, nelem(tokbuf), "\n");
		s->inthink = (s->ai->thinkend > 0 && s->ai->thinkend < s->ai->nvocab);
	}
	if(ntok < 0)
		return -1;
	return aiprefill(s, tokbuf, ntok);
}

static int
chatpack(AISession *s, u32int *buf, int ntok, int maxbuf, char *role, char *content)
{
	if(ntok < 0 || content == nil || content[0] == '\0')
		return ntok;

	/* Full turn: <|im_start|><role>\n<content><|im_end|>\n */
	ntok = chatpackbegin(s, buf, ntok, maxbuf, role);
	ntok = appendstr(s, buf, ntok, maxbuf, content);
	ntok = appendtok(buf, ntok, maxbuf, s->ai->imend);
	return appendstr(s, buf, ntok, maxbuf, "\n");
}

static u32int*
chatallocbuf(AISession *s, int *maxbufout)
{
	int maxbuf = (int)s->ai->maxseq;
	if(maxbuf < 32768)
		maxbuf = 32768;
	*maxbufout = maxbuf;
	return malloc((ulong)maxbuf * sizeof(u32int));
}

int
aichatsys(AISession *s, char *sysprompt)
{
	u32int *tokbuf;
	int maxbuf, ntok, ret;

	if(sysprompt == nil || sysprompt[0] == '\0')
		return 0;

	tokbuf = chatallocbuf(s, &maxbuf);
	if(tokbuf == nil)
		return -1;

	ntok = chatpack(s, tokbuf, 0, maxbuf, "system", sysprompt);
	if(ntok < 0){
		free(tokbuf);
		return -1;
	}
	ret = aiprefill(s, tokbuf, ntok);
	free(tokbuf);
	return ret;
}

int
aichathistory(AISession *s, char **roles, char **texts, int n, int needimend)
{
	u32int *tokbuf;
	int maxbuf, ntok = 0, i, ret;

	if(n <= 0)
		return 0;

	tokbuf = chatallocbuf(s, &maxbuf);
	if(tokbuf == nil)
		return -1;

	if(needimend){
		ntok = appendtok(tokbuf, ntok, maxbuf, s->ai->imend);
		ntok = appendstr(s, tokbuf, ntok, maxbuf, "\n");
	}
	for(i = 0; i < n; i++){
		ntok = chatpack(s, tokbuf, ntok, maxbuf, roles[i], texts[i]);
		if(ntok < 0){
			free(tokbuf);
			return -1;
		}
	}
	ret = (ntok > 0) ? aiprefill(s, tokbuf, ntok) : 0;
	free(tokbuf);
	return ret;
}

int
aichatuser(AISession *s, char *usertext, int needimend)
{
	u32int *tokbuf;
	int maxbuf, ntok = 0, ret;

	if(usertext == nil || usertext[0] == '\0')
		return 0;

	tokbuf = chatallocbuf(s, &maxbuf);
	if(tokbuf == nil)
		return -1;

	if(needimend){
		ntok = appendtok(tokbuf, ntok, maxbuf, s->ai->imend);
		ntok = appendstr(s, tokbuf, ntok, maxbuf, "\n");
	}

	ntok = chatpack(s, tokbuf, ntok, maxbuf, "user", usertext);
	ntok = chatpackassistant(s, tokbuf, ntok, maxbuf);

	if(ntok < 0){
		free(tokbuf);
		return -1;
	}

	ret = aiprefill(s, tokbuf, ntok);
	free(tokbuf);
	return ret;
}

int
aichatpackturn(AISession *s, char *sysprompt, char **roles, char **texts, int nhist, char *usertext, int needimend, u32int **tokout, int *sysendout)
{
	u32int *tokbuf;
	int maxbuf, ntok = 0, sysend = 0, i;

	*tokout = nil;
	if(sysendout != nil)
		*sysendout = 0;

	tokbuf = chatallocbuf(s, &maxbuf);
	if(tokbuf == nil)
		return -1;

	if(s->ai->arch == ACHONK){
		if(s->pos == 0 && nhist == 0)
			ntok = appendtok(tokbuf, ntok, maxbuf, s->ai->bos);
		if(sysprompt != nil && sysprompt[0] != '\0'){
			ntok = appendtok(tokbuf, ntok, maxbuf, 17);	/* [SYSTEM_PROMPT] */
			ntok = appendstr(s, tokbuf, ntok, maxbuf, sysprompt);
			ntok = appendtok(tokbuf, ntok, maxbuf, 18);	/* [/SYSTEM_PROMPT] */
			sysend = ntok;
		}
		for(i = 0; i < nhist; i++){
			if(texts[i] == nil || texts[i][0] == '\0')
				continue;
			if(strcmp(roles[i], "user") == 0){
				ntok = appendtok(tokbuf, ntok, maxbuf, 3);	/* [INST] */
				ntok = appendstr(s, tokbuf, ntok, maxbuf, texts[i]);
				ntok = appendtok(tokbuf, ntok, maxbuf, 4);	/* [/INST] */
			} else {
				ntok = appendstr(s, tokbuf, ntok, maxbuf, texts[i]);
				ntok = appendtok(tokbuf, ntok, maxbuf, s->ai->eos);
			}
			if(ntok < 0){
				free(tokbuf);
				return -1;
			}
		}
		if(usertext != nil && usertext[0] != '\0'){
			ntok = appendtok(tokbuf, ntok, maxbuf, 3);	/* [INST] */
			ntok = appendstr(s, tokbuf, ntok, maxbuf, usertext);
			ntok = appendtok(tokbuf, ntok, maxbuf, 4);	/* [/INST] */
			/* Tekken v15: no newline after [THINK]; fs.c assumes decode starts in think phase. */
			ntok = appendtok(tokbuf, ntok, maxbuf, s->ai->thinkstart);
			if(s->config.nothink)
				ntok = appendtok(tokbuf, ntok, maxbuf, s->ai->thinkend);
			else
				s->inthink = 1;
		}
		if(ntok < 0){
			free(tokbuf);
			return -1;
		}
		*tokout = tokbuf;
		if(sysendout != nil)
			*sysendout = sysend;
		return ntok;
	}

	if(sysprompt != nil && sysprompt[0] != '\0'){
		ntok = chatpack(s, tokbuf, ntok, maxbuf, "system", sysprompt);
		if(ntok < 0){
			free(tokbuf);
			return -1;
		}
		sysend = ntok;
	}
	if(needimend){
		ntok = appendtok(tokbuf, ntok, maxbuf, s->ai->imend);
		ntok = appendstr(s, tokbuf, ntok, maxbuf, "\n");
	}
	for(i = 0; i < nhist; i++){
		ntok = chatpack(s, tokbuf, ntok, maxbuf, roles[i], texts[i]);
		if(ntok < 0){
			free(tokbuf);
			return -1;
		}
	}
	if(usertext != nil && usertext[0] != '\0'){
		ntok = chatpack(s, tokbuf, ntok, maxbuf, "user", usertext);
		ntok = chatpackassistant(s, tokbuf, ntok, maxbuf);
	}
	if(s->ai->thinkstart > 0 && s->ai->thinkstart < s->ai->nvocab){
		ntok = appendtok(tokbuf, ntok, maxbuf, s->ai->thinkstart);
		if(s->config.nothink){
			if(s->ai->thinkend > 0 && s->ai->thinkend < s->ai->nvocab){
				ntok = appendstr(s, tokbuf, ntok, maxbuf, "\n\n");
				ntok = appendtok(tokbuf, ntok, maxbuf, s->ai->thinkend);
				ntok = appendstr(s, tokbuf, ntok, maxbuf, "\n\n");
				s->inthink = 0;
			}
		} else {
			ntok = appendstr(s, tokbuf, ntok, maxbuf, "\n");
			s->inthink = (s->ai->thinkend > 0 && s->ai->thinkend < s->ai->nvocab);
		}
	}
	if(ntok < 0){
		free(tokbuf);
		return -1;
	}
	*tokout = tokbuf;
	if(sysendout != nil)
		*sysendout = sysend;
	return ntok;
}

int
aichatprompt(AISession *s, char *sysprompt, char *usertext)
{
	if(usertext == nil || usertext[0] == '\0')
		return 0;
	if(s->ai->arch == ACHONK){
		u32int *tokbuf;
		int maxbuf, ntok = 0, ret;

		tokbuf = chatallocbuf(s, &maxbuf);
		if(tokbuf == nil)
			return -1;
		if(s->pos == 0)
			ntok = appendtok(tokbuf, ntok, maxbuf, s->ai->bos);
		if(sysprompt != nil && sysprompt[0] != '\0'){
			ntok = appendtok(tokbuf, ntok, maxbuf, 17);	/* [SYSTEM_PROMPT] */
			ntok = appendstr(s, tokbuf, ntok, maxbuf, sysprompt);
			ntok = appendtok(tokbuf, ntok, maxbuf, 18);	/* [/SYSTEM_PROMPT] */
		}
		ntok = appendtok(tokbuf, ntok, maxbuf, 3);	/* [INST] */
		ntok = appendstr(s, tokbuf, ntok, maxbuf, usertext);
		ntok = appendtok(tokbuf, ntok, maxbuf, 4);	/* [/INST] */
		if(ntok < 0){
			free(tokbuf);
			return -1;
		}
		ret = aiprefill(s, tokbuf, ntok);
		free(tokbuf);
		return ret;
	}
	if(s->pos == 0){
		if(aichatsys(s, sysprompt) < 0)
			return -1;
		return aichatuser(s, usertext, 0);
	}
	return aichatuser(s, usertext, 1);
}