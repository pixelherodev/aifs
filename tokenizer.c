#include <u.h>
#include <libc.h>
#include <fcall.h>
#include "dat.h"
#include "fns.h"

typedef struct PretokRule PretokRule;
struct PretokRule {
	u32int flag;
	int (*match)(char *s, int rem, int arg);
	int arg;
};

typedef struct RuneRange RuneRange;
struct RuneRange {
	Rune lo;
	Rune hi;
};

/* Unicode General Category M (Mn | Mc | Me) ranges for \p{M} */
static RuneRange markranges[] = {
	{0x300, 0x36f}, {0x483, 0x489}, {0x591, 0x5bd}, {0x5bf, 0x5bf},
	{0x5c1, 0x5c2}, {0x5c4, 0x5c5}, {0x5c7, 0x5c7}, {0x610, 0x61a},
	{0x64b, 0x65f}, {0x670, 0x670}, {0x6d6, 0x6dc}, {0x6df, 0x6e4},
	{0x6e7, 0x6e8}, {0x6ea, 0x6ed}, {0x711, 0x711}, {0x730, 0x74a},
	{0x7a6, 0x7b0}, {0x7eb, 0x7f3}, {0x7fd, 0x7fd}, {0x816, 0x819},
	{0x81b, 0x823}, {0x825, 0x827}, {0x829, 0x82d}, {0x859, 0x85b},
	{0x897, 0x89f}, {0x8ca, 0x8e1}, {0x8e3, 0x903}, {0x93a, 0x93c},
	{0x93e, 0x94f}, {0x951, 0x957}, {0x962, 0x963}, {0x981, 0x983},
	{0x9bc, 0x9bc}, {0x9be, 0x9c4}, {0x9c7, 0x9c8}, {0x9cb, 0x9cd},
	{0x9d7, 0x9d7}, {0x9e2, 0x9e3}, {0x9fe, 0x9fe}, {0xa01, 0xa03},
	{0xa3c, 0xa3c}, {0xa3e, 0xa42}, {0xa47, 0xa48}, {0xa4b, 0xa4d},
	{0xa51, 0xa51}, {0xa70, 0xa71}, {0xa75, 0xa75}, {0xa81, 0xa83},
	{0xabc, 0xabc}, {0xabe, 0xac5}, {0xac7, 0xac9}, {0xacb, 0xacd},
	{0xae2, 0xae3}, {0xafa, 0xaff}, {0xb01, 0xb03}, {0xb3c, 0xb3c},
	{0xb3e, 0xb44}, {0xb47, 0xb48}, {0xb4b, 0xb4d}, {0xb55, 0xb57},
	{0xb62, 0xb63}, {0xb82, 0xb82}, {0xbbe, 0xbc2}, {0xbc6, 0xbc8},
	{0xbca, 0xbcd}, {0xbd7, 0xbd7}, {0xc00, 0xc04}, {0xc3c, 0xc3c},
	{0xc3e, 0xc44}, {0xc46, 0xc48}, {0xc4a, 0xc4d}, {0xc55, 0xc56},
	{0xc62, 0xc63}, {0xc81, 0xc83}, {0xcbc, 0xcbc}, {0xcbe, 0xcc4},
	{0xcc6, 0xcc8}, {0xcca, 0xccd}, {0xcd5, 0xcd6}, {0xce2, 0xce3},
	{0xcf3, 0xcf3}, {0xd00, 0xd03}, {0xd3b, 0xd3c}, {0xd3e, 0xd44},
	{0xd46, 0xd48}, {0xd4a, 0xd4d}, {0xd57, 0xd57}, {0xd62, 0xd63},
	{0xd81, 0xd83}, {0xdca, 0xdca}, {0xdcf, 0xdd4}, {0xdd6, 0xdd6},
	{0xdd8, 0xddf}, {0xdf2, 0xdf3}, {0xe31, 0xe31}, {0xe34, 0xe3a},
	{0xe47, 0xe4e}, {0xeb1, 0xeb1}, {0xeb4, 0xebc}, {0xec8, 0xece},
	{0xf18, 0xf19}, {0xf35, 0xf35}, {0xf37, 0xf37}, {0xf39, 0xf39},
	{0xf3e, 0xf3f}, {0xf71, 0xf84}, {0xf86, 0xf87}, {0xf8d, 0xf97},
	{0xf99, 0xfbc}, {0xfc6, 0xfc6}, {0x102b, 0x103e}, {0x1056, 0x1059},
	{0x105e, 0x1060}, {0x1062, 0x1064}, {0x1067, 0x106d}, {0x1071, 0x1074},
	{0x1082, 0x108d}, {0x108f, 0x108f}, {0x109a, 0x109d}, {0x135d, 0x135f},
	{0x1712, 0x1715}, {0x1732, 0x1734}, {0x1752, 0x1753}, {0x1772, 0x1773},
	{0x17b4, 0x17d3}, {0x17dd, 0x17dd}, {0x180b, 0x180d}, {0x180f, 0x180f},
	{0x1885, 0x1886}, {0x18a9, 0x18a9}, {0x1920, 0x192b}, {0x1930, 0x193b},
	{0x1a17, 0x1a1b}, {0x1a55, 0x1a5e}, {0x1a60, 0x1a7c}, {0x1a7f, 0x1a7f},
	{0x1ab0, 0x1ace}, {0x1b00, 0x1b04}, {0x1b34, 0x1b44}, {0x1b6b, 0x1b73},
	{0x1b80, 0x1b82}, {0x1ba1, 0x1bad}, {0x1be6, 0x1bf3}, {0x1c24, 0x1c37},
	{0x1cd0, 0x1cd2}, {0x1cd4, 0x1ce8}, {0x1ced, 0x1ced}, {0x1cf4, 0x1cf4},
	{0x1cf7, 0x1cf9}, {0x1dc0, 0x1dff}, {0x20d0, 0x20f0}, {0x2cef, 0x2cf1},
	{0x2d7f, 0x2d7f}, {0x2de0, 0x2dff}, {0x302a, 0x302f}, {0x3099, 0x309a},
	{0xa66f, 0xa672}, {0xa674, 0xa67d}, {0xa69e, 0xa69f}, {0xa6f0, 0xa6f1},
	{0xa802, 0xa802}, {0xa806, 0xa806}, {0xa80b, 0xa80b}, {0xa823, 0xa827},
	{0xa82c, 0xa82c}, {0xa880, 0xa881}, {0xa8b4, 0xa8c5}, {0xa8e0, 0xa8f1},
	{0xa8ff, 0xa8ff}, {0xa926, 0xa92d}, {0xa947, 0xa953}, {0xa980, 0xa983},
	{0xa9b3, 0xa9c0}, {0xa9e5, 0xa9e5}, {0xaa29, 0xaa36}, {0xaa43, 0xaa43},
	{0xaa4c, 0xaa4d}, {0xaa7b, 0xaa7d}, {0xaab0, 0xaab0}, {0xaab2, 0xaab4},
	{0xaab7, 0xaab8}, {0xaabe, 0xaabf}, {0xaac1, 0xaac1}, {0xaaeb, 0xaaef},
	{0xaaf5, 0xaaf6}, {0xabe3, 0xabea}, {0xabec, 0xabed}, {0xfb1e, 0xfb1e},
	{0xfe00, 0xfe0f}, {0xfe20, 0xfe2f}, {0x101fd, 0x101fd}, {0x102e0, 0x102e0},
	{0x10376, 0x1037a}, {0x10a01, 0x10a03}, {0x10a05, 0x10a06}, {0x10a0c, 0x10a0f},
	{0x10a38, 0x10a3a}, {0x10a3f, 0x10a3f}, {0x10ae5, 0x10ae6}, {0x10d24, 0x10d27},
	{0x10d69, 0x10d6d}, {0x10eab, 0x10eac}, {0x10efc, 0x10eff}, {0x10f46, 0x10f50},
	{0x10f82, 0x10f85}, {0x11000, 0x11002}, {0x11038, 0x11046}, {0x11070, 0x11070},
	{0x11073, 0x11074}, {0x1107f, 0x11082}, {0x110b0, 0x110ba}, {0x110c2, 0x110c2},
	{0x11100, 0x11102}, {0x11127, 0x11134}, {0x11145, 0x11146}, {0x11173, 0x11173},
	{0x11180, 0x11182}, {0x111b3, 0x111c0}, {0x111c9, 0x111cc}, {0x111ce, 0x111cf},
	{0x1122c, 0x11237}, {0x1123e, 0x1123e}, {0x11241, 0x11241}, {0x112df, 0x112ea},
	{0x11300, 0x11303}, {0x1133b, 0x1133c}, {0x1133e, 0x11344}, {0x11347, 0x11348},
	{0x1134b, 0x1134d}, {0x11357, 0x11357}, {0x11362, 0x11363}, {0x11366, 0x1136c},
	{0x11370, 0x11374}, {0x113b8, 0x113c0}, {0x113c2, 0x113c2}, {0x113c5, 0x113c5},
	{0x113c7, 0x113ca}, {0x113cc, 0x113d0}, {0x113d2, 0x113d2}, {0x113e1, 0x113e2},
	{0x11435, 0x11446}, {0x1145e, 0x1145e}, {0x114b0, 0x114c3}, {0x115af, 0x115b5},
	{0x115b8, 0x115c0}, {0x115dc, 0x115dd}, {0x11630, 0x11640}, {0x116ab, 0x116b7},
	{0x1171d, 0x1172b}, {0x1182c, 0x1183a}, {0x11930, 0x11935}, {0x11937, 0x11938},
	{0x1193b, 0x1193e}, {0x11940, 0x11940}, {0x11942, 0x11943}, {0x119d1, 0x119d7},
	{0x119da, 0x119e0}, {0x119e4, 0x119e4}, {0x11a01, 0x11a0a}, {0x11a33, 0x11a39},
	{0x11a3b, 0x11a3e}, {0x11a47, 0x11a47}, {0x11a51, 0x11a5b}, {0x11a8a, 0x11a99},
	{0x11c2f, 0x11c36}, {0x11c38, 0x11c3f}, {0x11c92, 0x11ca7}, {0x11ca9, 0x11cb6},
	{0x11d31, 0x11d36}, {0x11d3a, 0x11d3a}, {0x11d3c, 0x11d3d}, {0x11d3f, 0x11d45},
	{0x11d47, 0x11d47}, {0x11d8a, 0x11d8e}, {0x11d90, 0x11d91}, {0x11d93, 0x11d97},
	{0x11ef3, 0x11ef6}, {0x11f00, 0x11f01}, {0x11f03, 0x11f03}, {0x11f34, 0x11f3a},
	{0x11f3e, 0x11f42}, {0x11f5a, 0x11f5a}, {0x13440, 0x13440}, {0x13447, 0x13455},
	{0x1611e, 0x1612f}, {0x16af0, 0x16af4}, {0x16b30, 0x16b36}, {0x16f4f, 0x16f4f},
	{0x16f51, 0x16f87}, {0x16f8f, 0x16f92}, {0x16fe4, 0x16fe4}, {0x16ff0, 0x16ff1},
	{0x1bc9d, 0x1bc9e}, {0x1cf00, 0x1cf2d}, {0x1cf30, 0x1cf46}, {0x1d165, 0x1d169},
	{0x1d16d, 0x1d172}, {0x1d17b, 0x1d182}, {0x1d185, 0x1d18b}, {0x1d1aa, 0x1d1ad},
	{0x1d242, 0x1d244}, {0x1da00, 0x1da36}, {0x1da3b, 0x1da6c}, {0x1da75, 0x1da75},
	{0x1da84, 0x1da84}, {0x1da9b, 0x1da9f}, {0x1daa1, 0x1daaf}, {0x1e000, 0x1e006},
	{0x1e008, 0x1e018}, {0x1e01b, 0x1e021}, {0x1e023, 0x1e024}, {0x1e026, 0x1e02a},
	{0x1e08f, 0x1e08f}, {0x1e130, 0x1e136}, {0x1e2ae, 0x1e2ae}, {0x1e2ec, 0x1e2ef},
	{0x1e4ec, 0x1e4ef}, {0x1e5ee, 0x1e5ef}, {0x1e8d0, 0x1e8d6}, {0x1e944, 0x1e94a},
	{0xe0100, 0xe01ef},
};

static int
ismarkrune(Rune r)
{
	int lo, hi, mid;

	if(r < 0x0300)
		return 0;

	lo = 0;
	hi = nelem(markranges) - 1;
	while(lo <= hi){
		mid = lo + (hi - lo) / 2;
		if(r < markranges[mid].lo)
			hi = mid - 1;
		else if(r > markranges[mid].hi)
			lo = mid + 1;
		else
			return 1;
	}
	return 0;
}

static int runetobyte[512];
static Rune bytetorune[256];
static int bpeinited = 0;

static void
bpedecodeinit(void)
{
	int b, n;
	Rune r;

	for(b = 0; b < 512; b++)
		runetobyte[b] = -1;

	n = 0;
	for(b = 0; b < 256; b++){
		if((b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF))
			r = (Rune)b;
		else
			r = (Rune)(256 + n++);

		bytetorune[b] = r;
		if(r < 512)
			runetobyte[r] = b;
	}
	bpeinited = 1;
}

int
bpedecode(char *dst, int maxdst, char *src)
{
	char *p, *out;
	Rune r;
	int len, b;

	assert(dst != nil && src != nil);
	assert(maxdst > 0);

	if(!bpeinited)
		bpedecodeinit();

	out = dst;
	p = src;
	while(*p != '\0' && (out - dst) < maxdst - 1){
		len = chartorune(&r, p);
		p += len;

		if(r < 512 && runetobyte[r] != -1)
			b = runetobyte[r];
		else
			b = (int)r;

		*out++ = (char)b;
	}
	*out = '\0';
	return out - dst;
}

static void
advance(int *consumed, char **sp, int *remp, int n)
{
	*consumed += n;
	*sp += n;
	*remp -= n;
}

static int
pretokcontract(char *s, int rem, int arg)
{
	int c1, c2;

	USED(arg);
	if(rem < 2 || s[0] != '\'')
		return 0;

	c1 = (uchar)s[1];
	if(c1 >= 'A' && c1 <= 'Z')
		c1 += 32;

	if(c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd')
		return 2;

	if(rem >= 3){
		c2 = (uchar)s[2];
		if(c2 >= 'A' && c2 <= 'Z')
			c2 += 32;

		if((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l'))
			return 3;
	}

	return 0;
}

static int
pretokletters(char *s, int rem, int allowmark)
{
	Rune r;
	int consumed = 0, n, letters = 0;

	n = chartorune(&r, s);
	if(s[0] != '\r' && s[0] != '\n' && !isalpharune(r) && !isdigitrune(r) && !(allowmark && ismarkrune(r)))
		advance(&consumed, &s, &rem, n);

	while(rem > 0){
		n = chartorune(&r, s);
		if(!isalpharune(r) && !(allowmark && ismarkrune(r)))
			break;
		advance(&consumed, &s, &rem, n);
		letters++;
	}

	return letters ? consumed : 0;
}

static int
pretoknum(char *s, int rem, int maxdigits)
{
	Rune r;
	int consumed = 0, n, count = 0;

	while(rem > 0 && count < maxdigits){
		n = chartorune(&r, s);
		if(!isdigitrune(r))
			break;
		advance(&consumed, &s, &rem, n);
		count++;
	}
	return consumed;
}

static int
pretokpunct(char *s, int rem, int allowmark)
{
	Rune r;
	int consumed = 0, n, npunct = 0;

	if(rem > 0 && s[0] == ' ')
		advance(&consumed, &s, &rem, 1);

	while(rem > 0){
		n = chartorune(&r, s);
		if(isspacerune(r) || isalpharune(r) || isdigitrune(r) || (allowmark && ismarkrune(r)))
			break;
		advance(&consumed, &s, &rem, n);
		npunct++;
	}

	if(npunct == 0)
		return 0;

	while(rem > 0 && (s[0] == '\r' || s[0] == '\n'))
		advance(&consumed, &s, &rem, 1);

	return consumed;
}

static int
pretoknewline(char *s, int rem, int arg)
{
	Rune r;
	int consumed = 0, n, hasnl = 0;

	USED(arg);
	while(rem > 0){
		n = chartorune(&r, s);
		if(!isspacerune(r) || s[0] == '\r' || s[0] == '\n')
			break;
		advance(&consumed, &s, &rem, n);
	}

	while(rem > 0 && (s[0] == '\r' || s[0] == '\n')){
		advance(&consumed, &s, &rem, 1);
		hasnl = 1;
	}

	return hasnl ? consumed : 0;
}

static int
pretokspace(char *s, int rem, int trail)
{
	Rune r;
	int consumed = 0, n, lastn = 0;

	while(rem > 0){
		n = chartorune(&r, s);
		if(!isspacerune(r))
			break;
		lastn = n;
		advance(&consumed, &s, &rem, n);
	}

	if(consumed == 0)
		return 0;
	if(trail && rem > 0){
		chartorune(&r, s);
		if(!isspacerune(r))
			return consumed - lastn;
	}
	return consumed;
}

/*
 * tekken v15 case classes. \p{N} maps to ASCII digits only (the port's
 * isdigitrune, same precedent as NUM1/NUM3); \p{L}/\p{M} use the full
 * libc tables. Case-ambiguous letters (Lm/Lo: no case distinction) belong
 * to both classes, marks to both as well.
 */
static int
isuplowrune(Rune r)	/* U-class: Lu | Lt | Lm | Lo | M */
{
	return isupperrune(r) || istitlerune(r) || ismarkrune(r) ||
	       (isalpharune(r) && !islowerrune(r));
}

static int
islowlowrune(Rune r)	/* L-class: Ll | Lm | Lo | M */
{
	return islowerrune(r) || ismarkrune(r) ||
	       (isalpharune(r) && !isupperrune(r) && !istitlerune(r));
}

static int
isalphamarkrune(Rune r)	/* letter-or-mark: the rb-run predicate */
{
	return isalpharune(r) || ismarkrune(r);
}

/* Count the bytes of the leading rune run from s (up to rem bytes) whose
 * runes satisfy pred(r); the chartorune/countdown scan the tekken pretok
 * branches used to open-code twice each. */
static int
runerunlen(char *s, int rem, int (*pred)(Rune)){
	Rune r;
	int n, b = rem, len = 0;
	char *t = s;

	while(b > 0){
		n = chartorune(&r, t);
		if(!pred(r))
			break;
		len += n;
		t += n;
		b -= n;
	}
	return len;
}

/*
 * tekken branch: [^\r\n\p{L}\p{N}]? [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]* [\p{Ll}\p{Lm}\p{Lo}\p{M}]+
 * Greedy U* then L+; when U* swallows the entire letters/marks run (pure
 * upper/title run) the regex backtracks U* to the last L-capable rune, so
 * the match ends one rune early instead of failing outright.
 */
static int
pretokuplow(char *s, int rem, int arg)
{
	Rune r;
	int consumed = 0, n, rb = 0, ub = 0, lb = 0, b, lastl = 0;
	char *t;

	USED(arg);
	n = chartorune(&r, s);
	if(s[0] != '\r' && s[0] != '\n' && !isalpharune(r) && !isdigitrune(r))
		advance(&consumed, &s, &rem, n);

	rb = runerunlen(s, rem, isalphamarkrune);
	ub = runerunlen(s, rem, isuplowrune);
	if(ub < rb){
		/* first non-U rune of the run is Ll, hence in L: L+ is non-empty */
		b = 0;
		t = s;
		while(b < ub){
			n = chartorune(&r, t);
			b += n;
			t += n;
		}
		while(t < s + rb){
			n = chartorune(&r, t);
			if(!islowlowrune(r))
				break;
			lb += n;
			t += n;
		}
		return consumed + ub + lb;
	}
	t = s;
	b = 0;
	while(b < rb){
		n = chartorune(&r, t);
		if(islowlowrune(r))
			lastl = b + n;
		b += n;
		t += n;
	}
	if(lastl == 0)
		return 0;		/* pure upper/title run: branch fails */
	return consumed + lastl;
}

/* tekken branch: [^\r\n\p{L}\p{N}]? [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+ [\p{Ll}\p{Lm}\p{Lo}\p{M}]* */
static int
pretoklowup(char *s, int rem, int arg)
{
	Rune r;
	int consumed = 0, n, rb = 0, ub = 0, lb = 0, b;
	char *t;

	USED(arg);
	n = chartorune(&r, s);
	if(s[0] != '\r' && s[0] != '\n' && !isalpharune(r) && !isdigitrune(r))
		advance(&consumed, &s, &rem, n);

	rb = runerunlen(s, rem, isalphamarkrune);
	ub = runerunlen(s, rem, isuplowrune);
	if(ub == 0)
		return 0;
	b = 0;
	t = s;
	while(b < ub){
		n = chartorune(&r, t);
		b += n;
		t += n;
	}
	while(t < s + rb){
		n = chartorune(&r, t);
		if(!islowlowrune(r))
			break;
		lb += n;
		t += n;
	}
	return consumed + ub + lb;
}

/* tekken branch: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) — right-aligned 3-digit
 * groups: take total%3 digits of a contiguous run (or 3 when total is a
 * multiple of 3), so every chunk ends on a group boundary. */
static int
pretoknum3g(char *s, int rem, int arg)
{
	Rune r;
	int n, total = 0, take, consumed = 0, r2;
	char *t;

	USED(arg);
	t = s;
	r2 = rem;
	while(r2 > 0){
		n = chartorune(&r, t);
		if(!isdigitrune(r))
			break;
		total++;
		t += n;
		r2 -= n;
	}
	if(total == 0)
		return 0;
	take = (total % 3 == 0) ? 3 : (total % 3);
	t = s;
	r2 = rem;
	while(take > 0 && r2 > 0){
		n = chartorune(&r, t);
		advance(&consumed, &t, &r2, n);
		take--;
	}
	return consumed;
}

/* tekken branch:  ?[^\s\p{L}\p{N}]+[\r\n/]* — like PRETOK_PUNCT but the
 * trailing run also swallows slashes. */
static int
pretoktkpunct(char *s, int rem, int arg)
{
	Rune r;
	int consumed = 0, n, npunct = 0;

	USED(arg);
	if(rem > 0 && s[0] == ' ')
		advance(&consumed, &s, &rem, 1);

	while(rem > 0){
		n = chartorune(&r, s);
		if(isspacerune(r) || isalpharune(r) || isdigitrune(r))
			break;
		advance(&consumed, &s, &rem, n);
		npunct++;
	}
	if(npunct == 0)
		return 0;

	while(rem > 0 && (s[0] == '\r' || s[0] == '\n' || s[0] == '/'))
		advance(&consumed, &s, &rem, 1);

	return consumed;
}

static PretokRule pretokrules[] = {
	{ PRETOK_CONTRACT,   pretokcontract, 0 },
	{ PRETOK_LETTERS,    pretokletters,  0 },
	{ PRETOK_LETTERSM,   pretokletters,  1 },
	{ PRETOK_TKUPLOW,    pretokuplow,    0 },
	{ PRETOK_TKLOWUP,    pretoklowup,    0 },
	{ PRETOK_NUM1,       pretoknum,      1 },
	{ PRETOK_NUM3,       pretoknum,      3 },
	{ PRETOK_TKNUM3G,    pretoknum3g,    0 },
	{ PRETOK_TKNUM2,     pretoknum,      2 },
	{ PRETOK_PUNCT,      pretokpunct,    0 },
	{ PRETOK_PUNCTM,     pretokpunct,    1 },
	{ PRETOK_TKPUNCT,    pretoktkpunct,  0 },
	{ PRETOK_NEWLINE,    pretoknewline,  0 },
	{ PRETOK_SPACETRAIL, pretokspace,    1 },
	{ PRETOK_SPACE,      pretokspace,    0 },
};

int
tchunk(AI *ai, char *text, Chunk *chunks, int maxchunks)
{
	char *p;
	int rem, i, len, nchunks;

	assert(ai != nil && text != nil && chunks != nil);
	assert(maxchunks > 0);

	p = text;
	rem = strlen(text);
	nchunks = 0;

	while(*p != '\0' && rem > 0){
		len = 0;
		for(i = 0; i < nelem(pretokrules); i++){
			if((ai->pretokflags & pretokrules[i].flag) == 0)
				continue;
			len = pretokrules[i].match(p, rem, pretokrules[i].arg);
			if(len > 0)
				break;
		}
		if(len <= 0)
			len = 1;
		if(nchunks >= maxchunks){
			werrstr("chunk buffer overflow");
			return -1;
		}
		chunks[nchunks].p = p;
		chunks[nchunks].len = len;
		nchunks++;
		p += len;
		rem -= len;
	}

	return nchunks;
}

static int
bpesearch(AI *ai, u32int id1, u32int id2, u32int *targetout)
{
	u32int start, end;
	uchar *p;

	assert(ai != nil);
	if(ai->csroff == nil || ai->merges == nil || id1 >= ai->nvocab)
		return -1;

	start = ai->csroff[id1];
	end = ai->csroff[id1 + 1];

	while(start < end){
		p = ai->merges + start * 12;
		if(GBIT32(p) == id2){
			if(targetout != nil)
				*targetout = GBIT32(p + 8);
			return (int)GBIT32(p + 4);
		}
		start += 1;
	}
	return -1;
}

/*
 * Static hash table avoids altering AI lifecycle/loader code while keeping
 * whole-piece ignore_merges lookups O(1) instead of scanning nvocab.
 */
static struct {
	Lock lk;
	char *strpool;
	u32int nvocab;
	u32int mask;
	u32int *slots;
} vhash;

static u32int
vhashstr(char *s)
{
	u32int h;

	for(h = 2166136261U; *s != '\0'; s++)
		h = (h ^ (uchar)*s) * 16777619U;
	return h;
}

static void
vocabhashbuild(AI *ai)
{
	u32int sz, i, h;

	assert(ai != nil && ai->strpool != nil && ai->tokoff != nil);

	lock(&vhash.lk);
	if(!bpeinited)
		bpedecodeinit();
	if(vhash.strpool == ai->strpool && vhash.nvocab == ai->nvocab && vhash.slots != nil){
		unlock(&vhash.lk);
		return;
	}

	sz = 1;
	while(sz < ai->nvocab * 2)
		sz <<= 1;

	free(vhash.slots);
	vhash.slots = malloc(sz * sizeof(u32int));
	if(vhash.slots == nil)
		sysfatal("vocab hash table allocation failed");
	memset(vhash.slots, 0xFF, sz * sizeof(u32int));
	vhash.mask = sz - 1;

	for(i = 0; i < ai->nvocab; i++){
		if(ai->tokoff[i] == (u32int)-1 || ai->tokoff[i] >= ai->nstrpool)
			continue;
		h = vhashstr(ai->strpool + ai->tokoff[i]) & vhash.mask;
		while(vhash.slots[h] != (u32int)-1)
			h = (h + 1) & vhash.mask;
		vhash.slots[h] = i;
	}

	vhash.strpool = ai->strpool;
	vhash.nvocab = ai->nvocab;
	unlock(&vhash.lk);
}

static u32int
vocablookup(AI *ai, char *s)
{
	u32int h, id;

	if(vhash.slots == nil)
		return (u32int)-1;

	h = vhashstr(s) & vhash.mask;
	while((id = vhash.slots[h]) != (u32int)-1){
		if(strcmp(ai->strpool + ai->tokoff[id], s) == 0)
			return id;
		h = (h + 1) & vhash.mask;
	}
	return (u32int)-1;
}

/*
 * Tekken v15 (tiktoken) concat-lookup BPE merge.
 * Exact reference semantics (audit/chonk-impl-notes.md Item 7):
 *   - Hash map maps raw token bytes -> token id (only non-special tokens >= base).
 *   - Special tokens (< base) are never merge inputs or targets.
 *   - Whole-chunk fast path: emit directly if the entire chunk is in the vocab.
 *   - Otherwise start with 1-byte spans and repeatedly merge the adjacent pair
 *     whose concatenated bytes exist in the map with strictly smallest id
 *     (leftmost tie-break), identical to tiktoken _byte_pair_merge.
 */
typedef struct TkEnt TkEnt;
struct TkEnt {
	char *s;
	int len;
	u32int id;
};

static TkEnt *tkhash;
static u32int tkmask;
static AI *tkhashai;

static u32int
tkfnv(char *s, int len)
{
	u32int h = 2166136261u;
	int i;

	for(i = 0; i < len; i++){
		h ^= (uchar)s[i];
		h *= 16777619u;
	}
	return h;
}

static void
tkhashbuild(AI *ai)
{
	u32int base, cap, i, slot;
	char *s;
	int len;

	if(tkhashai == ai && tkhash != nil)
		return;
	free(tkhash);
	tkhash = nil;
	tkhashai = ai;

	base = ai->bytetotok[0];
	cap = 1;
	while(cap < (ai->nvocab - base) * 2)
		cap <<= 1;
	tkhash = calloc(cap, sizeof(TkEnt));
	if(tkhash == nil)
		sysfatal("oom building tekken vocab hash");
	tkmask = cap - 1;

	for(i = base; i < ai->nvocab; i++){
		s = ai->strpool + ai->tokoff[i];
		len = (int)strlen(s);
		if(len == 0)
			continue;	/* single raw byte 0x00 handled via bytetotok[0] */
		slot = tkfnv(s, len) & tkmask;
		while(tkhash[slot].s != nil)
			slot = (slot + 1) & tkmask;
		tkhash[slot].s = s;
		tkhash[slot].len = len;
		tkhash[slot].id = i;
	}
}

static int
tklookup(char *s, int len, u32int *idout)
{
	u32int slot;

	if(len == 1){
		*idout = tkhashai->bytetotok[(uchar)s[0]];
		return 1;
	}
	if(memchr(s, 0, len) != nil)
		return 0;	/* only single-byte 0x00 exists in tekken.json */
	slot = tkfnv(s, len) & tkmask;
	while(tkhash[slot].s != nil){
		if(tkhash[slot].len == len && memcmp(tkhash[slot].s, s, len) == 0){
			*idout = tkhash[slot].id;
			return 1;
		}
		slot = (slot + 1) & tkmask;
	}
	return 0;
}

static int
tekkenchunk(AI *ai, Chunk *c, u32int *out, int maxout)
{
	int ststart[512], stlen[512];
	u32int stid[512], id, bestid;
	int *pstart, *plen, np, i, besti;
	u32int *pid;
	void *heap = nil;

	tkhashbuild(ai);
	if(c->len <= 0)
		return 0;
	if(tklookup(c->p, c->len, &id)){
		out[0] = id;
		return 1;
	}
	if(c->len > nelem(ststart)){
		heap = malloc((ulong)c->len * (sizeof(int) * 2 + sizeof(u32int)));
		if(heap == nil){
			werrstr("out of memory for tekken chunk buffer");
			return -1;
		}
		pstart = (int*)heap;
		plen = pstart + c->len;
		pid = (u32int*)(plen + c->len);
	} else {
		pstart = ststart;
		plen = stlen;
		pid = stid;
	}

	np = c->len;
	for(i = 0; i < np; i++){
		pstart[i] = i;
		plen[i] = 1;
		pid[i] = ai->bytetotok[(uchar)c->p[i]];
	}
	while(np > 1){
		besti = -1;
		bestid = 0xffffffffu;
		for(i = 0; i < np - 1; i++){
			if(tklookup(c->p + pstart[i], plen[i] + plen[i + 1], &id) && id < bestid){
				bestid = id;
				besti = i;
			}
		}
		if(besti < 0)
			break;
		plen[besti] += plen[besti + 1];
		pid[besti] = bestid;
		for(i = besti + 1; i < np - 1; i++){
			pstart[i] = pstart[i + 1];
			plen[i] = plen[i + 1];
			pid[i] = pid[i + 1];
		}
		np--;
	}
	if(np > maxout){
		free(heap);
		werrstr("output buffer overflow during tekken BPE merge");
		return -1;
	}
	for(i = 0; i < np; i++)
		out[i] = pid[i];
	free(heap);
	return np;
}

static int
tbpechunk(AI *ai, Chunk *c, u32int *out, int maxout)
{
	u32int stacktok[512], *tokbuf;
	u32int targetid, besttarget;
	int i, ntok, minrank, minidx, rank;
	uchar *src, *alloc = nil;

	assert(ai != nil && c != nil && out != nil);
	assert(maxout > 0);

	if(ai->pretokflags & PRETOK_RAWBYTE)
		return tekkenchunk(ai, c, out, maxout);

	src = (uchar*)c->p;

	/* Chunks past the stack buffer are real input (long unpunctuated
	 * CJK or identifier runs), not a pathological case: one heap
	 * block covers the token buffer (4 bytes per source byte) and
	 * the UTF-8 encode buffer (2 bytes per source byte + NUL). */
	if(c->len > nelem(stacktok)){
		alloc = malloc((ulong)c->len * 6 + 1);
		if(alloc == nil){
			werrstr("out of memory for tokenization buffer");
			return -1;
		}
		tokbuf = (u32int*)alloc;
	} else
		tokbuf = stacktok;

	if(ai->pretokflags & PRETOK_BYTE_LEVEL){
		if(ai->pretokflags & PRETOK_IGNORE_MERGES){
			char stackenc[1025], *enc, *ep;
			u32int wholeid;

			if(alloc != nil)
				enc = (char*)(alloc + (ulong)c->len * 4);
			else
				enc = stackenc;
			ep = enc;
			for(i = 0; i < c->len; i++)
				ep += runetochar(ep, &bytetorune[src[i]]);
			*ep = '\0';
			wholeid = vocablookup(ai, enc);
			if(wholeid != (u32int)-1){
				if(alloc != nil)
					free(alloc);
				out[0] = wholeid;
				return 1;
			}
		}
		for(i = 0; i < c->len; i++)
			tokbuf[i] = ai->bytetotok[src[i]];
	} else {
		sysfatal("We do not support non-bytelevel tokenization right now.");
	}

	ntok = c->len;

	while(ntok > 1){
		minrank = 0x7fffffff;
		minidx = -1;
		besttarget = 0;

		for(i = 0; i < ntok - 1; i++){
			rank = bpesearch(ai, tokbuf[i], tokbuf[i + 1], &targetid);
			if(rank >= 0 && rank < minrank){
				minrank = rank;
				minidx = i;
				besttarget = targetid;
			}
		}

		if(minidx < 0)
			break;

		tokbuf[minidx] = besttarget;
		for(i = minidx + 1; i < ntok - 1; i++)
			tokbuf[i] = tokbuf[i + 1];
		ntok--;
	}

	if(ntok > maxout){
		werrstr("output buffer overflow during chunk BPE merge");
		if(alloc != nil)
			free(alloc);
		return -1;
	}

	for(i = 0; i < ntok; i++)
		out[i] = tokbuf[i];

	if(alloc != nil)
		free(alloc);
	return ntok;
}

int
aitokenize(AISession *s, char *text, u32int *tokbuf, int maxbuf)
{
	AI *ai;
	int i, nchunks, ntok, added;

	if(s == nil || s->ai == nil || tokbuf == nil || maxbuf < 1){
		werrstr("invalid session or token buffer");
		return -1;
	}

	ai = s->ai;

	if((ai->pretokflags & ~PRETOK_KNOWN) != 0)
		sysfatal("unsupported pretokenizer flags in model header: 0x%ux", ai->pretokflags & ~PRETOK_KNOWN);

	if(text == nil || text[0] == '\0')
		return 0;

	if(ai->pretokflags & PRETOK_IGNORE_MERGES)
		vocabhashbuild(ai);

	nchunks = tchunk(ai, text, s->chunks, ai->maxseq);
	if(nchunks < 0)
		return -1;
	ntok = 0;

	for(i = 0; i < nchunks; i++){
		added = tbpechunk(ai, &s->chunks[i], tokbuf + ntok, maxbuf - ntok);
		if(added < 0)
			return -1;
		ntok += added;
	}

	return ntok;
}

char*
aidecode(AI *ai, u32int token)
{
	/* 1088: tekken tokens run to 1024 raw bytes; leave room for the NUL. */
	static char decbuf[1088];

	if(ai == nil || token >= ai->nvocab || ai->strpool == nil || ai->tokoff == nil){
		werrstr("invalid token or uninitialized vocabulary");
		return nil;
	}

	if(ai->pretokflags & PRETOK_RAWBYTE){
		/* Tekken: token bytes are the literal output bytes, no ByteLevel
		 * inverse. The single empty token is raw byte 0x00; every caller
		 * consumes this result as a NUL-terminated string, so it decodes
		 * to nothing rather than an embedded NUL. */
		char *s = ai->strpool + ai->tokoff[token];
		int i = 0;

		while(s[i] != '\0' && i < (int)sizeof(decbuf) - 1){
			decbuf[i] = s[i];
			i++;
		}
		decbuf[i] = '\0';
		return decbuf;
	}
	bpedecode(decbuf, sizeof(decbuf), ai->strpool + ai->tokoff[token]);
	return decbuf;
}