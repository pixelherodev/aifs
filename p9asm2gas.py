#!/usr/bin/env python3
"""Translate Plan 9 6a avx.s + float constants from sse2.s to GNU as (SysV AMD64)."""
import re
import subprocess
import sys

SIGS = {
    "gemvbf16_avx2":         "iii",
    "vecsumsqf32_avx2":      "i",
    "rmsnormf32_avx2":       "iiif",
    "vecaddf32_avx2":        "ii",
    "vecaddscaled_avx2":     "iiif",
    "vecsigmoidmul_avx2":    "iii",
    "hcmix4_avx2":           "iiiiif",
    "gdnconv_avx2":          "iiiiiii",
    "gdnhead_avx2":          "iiiiiiiiifff",
    "gdnchunk_avx2":         "iiiiiiiiff",
    "copynt_avx2":           "iii",
    "attndotkv4gqa_avx2":    "iiiiiif",
    "attnacckv4gqa_avx2":    "iiiiii",
    "attnsmvec_avx2":        "iif",
    "swiglu_avx2":           "ii",
    "gemvbf16_4_avx2":       "iiiii",
    "v3rht32_avx2":          "ii",
    "v3q8pack_avx2":         "iii",
    "v3d25hpack_avx2":       "iiiii",
    "v3q8k64_avx2":          "iiiiii",
    "v3q4k128_avx2":         "iiiiiiiiiii",
    "v3z7k128_avx2":         "iiiiiiiiiii",
    "v3d25h_actlut_avx2":    "iiiiiiiii",
    "mxfp4gemv_avx2":        "iiiiii",
    "lamqq4g64_avx2":        "iiiiiii",
    "lamqdot4_avx2":         "iiiiiii",
    "lamqgemm4x3_avx2":      "iiii",
    "gdnchunk_avx512":       "iiiiiiiiff",
    "gemvbf16_8_avx512":     "iiiiii",
    "vecaddscaled_avx512":   "iiif",
    "attndotkv4gqa_avx512":  "iiiiiif",
    "attnacckv4gqa_avx512":  "iiiiii",
    "vecsumsqf32_avx512":    "i",
    "vecaddf32_avx512":      "ii",
    "rmsnormf32_avx512":     "iiif",
    "v3q8k64_avx512":        "iiiiii",
    "v3q4k128_avx512":       "iiiiiiiii",
    "v3z7k128_avx512":       "iiiiiiiii",
    "v3d25h_avx512":         "iiiiiiiii",
    "mxfp4gemv_avx512":      "iiiiii",
    "mxfp4vnni_avx512":      "iiiiiiii",
    "mxfp4vnni4_avx512":     "iiiiiiiii",
}

REG64 = {
    "AX":"%rax","BX":"%rbx","CX":"%rcx","DX":"%rdx","SI":"%rsi","DI":"%rdi","BP":"%rbp","SP":"%rsp",
    "R8":"%r8","R9":"%r9","R10":"%r10","R11":"%r11","R12":"%r12","R13":"%r13","R14":"%r14","R15":"%r15",
    "CL":"%cl",
}
REG32 = {
    "AX":"%eax","BX":"%ebx","CX":"%ecx","DX":"%edx","SI":"%esi","DI":"%edi","BP":"%ebp","SP":"%esp",
    "R8":"%r8d","R9":"%r9d","R10":"%r10d","R11":"%r11d","R12":"%r12d","R13":"%r13d","R14":"%r14d","R15":"%r15d",
    "CL":"%cl",
}
for _i in range(16):
    REG64[f"X{_i}"] = f"%xmm{_i}"
    REG32[f"X{_i}"] = f"%xmm{_i}"

SYSV_INT = ["%rdi", "%rsi", "%rdx", "%rcx", "%r8", "%r9"]

def cvt_op(op, frame, is32=False):
    op = op.strip()
    if op.startswith("$"):
        return op
    m = re.match(r"^\w+\+(\d+)\(FP\)$", op)
    if m:
        return f"{frame + int(m.group(1))}(%rsp)"
    m = re.match(r"^(\w+)\(SB\)$", op)
    if m:
        return f"{m.group(1)}(%rip)"
    m = re.match(r"^(-?\d*)\((SP|AX|BX|CX|DX|SI|DI|BP|R\d+)\)\((AX|BX|CX|DX|SI|DI|BP|R\d+)\*(\d+)\)$", op)
    if m:
        d, b, ix, sc = m.groups()
        return f"{d}({REG64[b]},{REG64[ix]},{sc})"
    m = re.match(r"^(-?\d*)\((SP|AX|BX|CX|DX|SI|DI|BP|R\d+)\)$", op)
    if m:
        d, b = m.groups()
        return f"{d}({REG64[b]})"
    if is32 and op in REG32:
        return REG32[op]
    if op in REG64:
        return REG64[op]
    return op

def emit_wrapper(fn, sig):
    # Save 6 callee-saved regs (48 bytes). On entry %rsp is 8 mod 16; after 6 pushes + sub $frame it's 8 mod 16 -> aligned after call.
    n = len(sig)
    # Need (n-1)*8 bytes for args 1..n-1; pad to 16 bytes so %rsp stays aligned.
    p9stack = (((max(n - 1, 0) * 8) + 15) // 16) * 16
    if p9stack == 0:
        p9stack = 16
    caller_stack_base = 48 + p9stack + 8  # offset from current %rsp to SysV stack arg 0
    lines = [
        f".globl {fn}",
        f"{fn}:",
        "  pushq %rbp",
        "  pushq %rbx",
        "  pushq %r12",
        "  pushq %r13",
        "  pushq %r14",
        "  pushq %r15",
        f"  subq ${p9stack}, %rsp",
    ]
    iregs = 0
    fregs = 0
    sargs = 0
    for idx, kind in enumerate(sig):
        if kind == "i":
            if iregs < 6:
                src = SYSV_INT[iregs]
                iregs += 1
            else:
                src = f"{caller_stack_base + sargs * 8}(%rsp)"
                sargs += 1
                lines.append(f"  movq {src}, %rax")
                src = "%rax"
            if idx == 0:
                lines.append(f"  movq {src}, %rbp")
            else:
                lines.append(f"  movq {src}, {(idx - 1) * 8}(%rsp)")
        elif kind == "f":
            if fregs < 8:
                src = f"%xmm{fregs}"
                fregs += 1
                lines.append(f"  movss {src}, {(idx - 1) * 8}(%rsp)")
            else:
                src = f"{caller_stack_base + sargs * 8}(%rsp)"
                sargs += 1
                lines.append(f"  movl {src}, %eax")
                lines.append(f"  movl %eax, {(idx - 1) * 8}(%rsp)")
    lines += [
        f"  call _p9_{fn}",
        f"  addq ${p9stack}, %rsp",
        "  popq %r15",
        "  popq %r14",
        "  popq %r13",
        "  popq %r12",
        "  popq %rbx",
        "  popq %rbp",
        "  ret",
    ]
    return lines

def extract_rodata(paths):
    syms = {}
    for p in paths:
        with open(p) as f:
            for line in f:
                m = re.match(r"^\s*DATA\s+(\w+)(?:\+(\d+))?\(SB\)/(\d+),\s*\$(0x[0-9a-fA-F]+|\d+)", line)
                if m:
                    name, off, sz, val = m.group(1), int(m.group(2) or 0), int(m.group(3)), m.group(4)
                    syms.setdefault(name, []).append((off, sz, val))
    out = [".section .rodata", ".align 16"]
    for name, items in syms.items():
        out.append(".align 16")
        out.append(f"{name}:")
        for off, sz, val in sorted(items):
            if sz == 4:
                out.append(f"  .long {val}")
            elif sz == 8:
                out.append(f"  .quad {val}")
            else:
                raise RuntimeError(f"Unsupported DATA size {sz} for {name}")
    return out

def main():
    if len(sys.argv) != 4:
        sys.exit("usage: p9asm2gas.py avx.s sse2.s out.s")
    avx_path, sse2_path, out_path = sys.argv[1:4]
    incdir = avx_path.rsplit("/", 1)[0] if "/" in avx_path else "."
    pp = subprocess.check_output(["cpp", "-P", f"-I{incdir}", avx_path]).decode()

    out = extract_rodata([sse2_path, avx_path])
    out.append("  .zero 12")
    out.append(".text")

    cur = None
    frame = 0
    for line in pp.splitlines():
        m = re.match(r"^\s*TEXT\s+(\w+)\(SB\),\s*0,\s*\$(\d+)", line)
        if m:
            cur = m.group(1)
            frame = int(m.group(2))
            if cur not in SIGS:
                raise RuntimeError(f"Missing SysV signature for {cur}")
            out.extend(emit_wrapper(cur, SIGS[cur]))
            out.append(f"_p9_{cur}:")
            if frame > 0:
                out.append(f"  subq ${frame}, %rsp")
            continue
        if cur is None:
            continue
        for stmt in line.split(";"):
            s = stmt.strip()
            if not s or s.startswith("/*"):
                continue
            if s.endswith(":"):
                out.append(s)
                continue
            lm = re.match(r"^([A-Za-z_]\w*:)\s*(.+)$", s)
            if lm:
                out.append(lm.group(1))
                s = lm.group(2)
            parts = s.split(None, 1)
            mn = parts[0]
            rest = parts[1] if len(parts) > 1 else ""
            if mn in ("DATA", "GLOBL"):
                continue
            elif mn == "BYTE":
                out.append(f"  .byte {rest.lstrip('$')}")
            elif mn == "VZEROUPPER":
                out.append("  vzeroupper")
            elif mn == "RET":
                if frame > 0:
                    out.append(f"  addq ${frame}, %rsp")
                out.append("  ret")
            elif mn in ("JL","JLE","JG","JGE","JZ","JNZ","JE","JNE","JBE","JA","JAE","JB","JMP"):
                out.append(f"  {mn.lower()} {rest}")
            elif mn == "CMPL":
                a, b = [x.strip() for x in rest.split(",")]
                out.append(f"  cmpl {cvt_op(b, frame, True)}, {cvt_op(a, frame, True)}")
            elif mn == "CMPQ":
                a, b = [x.strip() for x in rest.split(",")]
                out.append(f"  cmpq {cvt_op(b, frame)}, {cvt_op(a, frame)}")
            elif mn in ("MOVQ","ADDQ","SUBQ","ORQ","ANDQ","XORQ","SHLQ","SHRQ","SARQ","LEAQ","IMULQ","TESTQ"):
                a, b = [x.strip() for x in rest.split(",")]
                out.append(f"  {mn.lower()} {cvt_op(a, frame)}, {cvt_op(b, frame)}")
            elif mn == "MOVL":
                a, b = [x.strip() for x in rest.split(",")]
                ca, cb = cvt_op(a, frame, True), cvt_op(b, frame, True)
                if ca.startswith("%xmm") or cb.startswith("%xmm"):
                    out.append(f"  movd {ca}, {cb}")
                else:
                    out.append(f"  movl {ca}, {cb}")
            elif mn == "MOVW":
                a, b = [x.strip() for x in rest.split(",")]
                wmap = {"AX":"%ax","BX":"%bx","CX":"%cx","DX":"%dx","SI":"%si","DI":"%di"}
                ca = wmap.get(a, cvt_op(a, frame))
                cb = wmap.get(b, cvt_op(b, frame))
                out.append(f"  movw {ca}, {cb}")
            elif mn in ("ADDL","SUBL","ORL","ANDL","XORL","TESTL","SHLL","SHRL","SARL","LEAL","IMULL"):
                a, b = [x.strip() for x in rest.split(",")]
                out.append(f"  {mn.lower()} {cvt_op(a, frame, True)}, {cvt_op(b, frame, True)}")
            elif mn in ("INCL","DECL","NEGL"):
                out.append(f"  {mn.lower()} {cvt_op(rest, frame, True)}")
            elif mn in ("INCQ","DECQ"):
                out.append(f"  {mn.lower()} {cvt_op(rest, frame)}")
            elif mn == "MOVWLZX":
                a, b = [x.strip() for x in rest.split(",")]
                out.append(f"  movzwl {cvt_op(a, frame)}, {cvt_op(b, frame, True)}")
            elif mn == "MOVBLZX":
                a, b = [x.strip() for x in rest.split(",")]
                out.append(f"  movzbl {cvt_op(a, frame)}, {cvt_op(b, frame, True)}")
            elif mn == "MOVLQSX":
                a, b = [x.strip() for x in rest.split(",")]
                out.append(f"  movslq {cvt_op(a, frame, True)}, {cvt_op(b, frame)}")
            elif mn == "MOVD":
                a, b = [x.strip() for x in rest.split(",")]
                out.append(f"  movd {cvt_op(a, frame, True)}, {cvt_op(b, frame, True)}")
            elif mn == "PSHUFL":
                imm, a, b = [x.strip() for x in rest.split(",")]
                out.append(f"  pshufd {imm}, {cvt_op(a, frame)}, {cvt_op(b, frame)}")
            elif mn in ("MOVSS","ADDSS","SUBSS","MULSS","DIVSS","MAXSS","MINSS","SQRTSS","MOVUPS","MOVAPS","MOVHLPS","XORPS","ANDPS","MAXPS","ADDPS","SUBPS","MULPS","DIVPS"):
                a, b = [x.strip() for x in rest.split(",")]
                out.append(f"  {mn.lower()} {cvt_op(a, frame)}, {cvt_op(b, frame)}")
            elif mn == "CVTTSS2SL":
                a, b = [x.strip() for x in rest.split(",")]
                out.append(f"  cvttss2si {cvt_op(a, frame)}, {cvt_op(b, frame, True)}")
            elif mn == "CVTSL2SS":
                a, b = [x.strip() for x in rest.split(",")]
                out.append(f"  cvtsi2ssl {cvt_op(a, frame, True)}, {cvt_op(b, frame)}")
            elif mn == "UCOMISS":
                a, b = [x.strip() for x in rest.split(",")]
                # Plan 9 UCOMISS a, b compares a - b -> AT&T ucomiss b, a
                out.append(f"  ucomiss {cvt_op(b, frame)}, {cvt_op(a, frame)}")
            elif mn == "PXOR":
                a, b = [x.strip() for x in rest.split(",")]
                out.append(f"  pxor {cvt_op(a, frame)}, {cvt_op(b, frame)}")
            else:
                raise RuntimeError(f"Unhandled in {cur}: {s}")

    with open(out_path, "w") as f:
        f.write("\n".join(out) + "\n")

if __name__ == "__main__":
    main()
