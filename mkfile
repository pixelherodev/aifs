</$objtype/mkfile

TARG=safetensors configgen infer fs infer2 rp

HFILES=\
	dat.h\
	fns.h\

BIN=$home/ai/bin/ai

CFLAGS=$CFLAGS -DARCH$O

</sys/src/cmd/mkmany

safetensors.$O: cfgtable.h

$O.safetensors: safetensors.$O util.$O tensor.$O avx.$O cfgtable.h
	$LD $LDFLAGS -o $target safetensors.$O util.$O tensor.$O avx.$O

cfgtable.h: $O.configgen
	$prereq > $target

ENGINE_OFILES=\
	chat.$O\
	metrics.$O\
	loader.$O\
	tokenizer.$O\
	session.$O\
	dispatch.$O\
	kernel.$O\
	pool.$O\
	attn.$O\
	ffn.$O\
	mtp.$O\
	transformer.$O\
	tensor.$O\
	util.$O\
	util_amd64.$O\
	avx.$O \
	avx512.$O \

INFER_OFILES=main.$O $ENGINE_OFILES
FS_OFILES=fs.$O prefix.$O $ENGINE_OFILES

$O.infer: $INFER_OFILES
	$LD $LDFLAGS -o $target $INFER_OFILES

$O.fs: $FS_OFILES
	$LD $LDFLAGS -o $target $FS_OFILES

$O.infer2: infer.$O
	$LD $LDFLAGS -o $target infer.$O

$O.rp: rp.$O
	$LD $LDFLAGS -o $target rp.$O
