#!/usr/bin/env python3
"""
Gemini v1beta HTTP/SSE bridge backed by p9.aifs (9P2000 over TCP).
Allows Antigravity CLI (agy) to run against local .ai models (e.g., Qwen3.5).
"""

import argparse
import codecs
import http.server
import json
import os
import re
import socket
import socketserver
import struct
import sys
import threading
import time
import urllib.parse


def logts() -> str:
    now = time.time()
    return time.strftime("%H:%M:%S", time.localtime(now)) + f".{int((now % 1) * 1000):03d}"

# --- Minimal 9P2000 TCP client ---

P9_TVERSION = 100
P9_RVERSION = 101
P9_TATTACH = 104
P9_RATTACH = 105
P9_RERROR = 107
P9_TWALK = 110
P9_RWALK = 111
P9_TOPEN = 112
P9_ROPEN = 113
P9_TREAD = 116
P9_RREAD = 117
P9_TWRITE = 118
P9_RWRITE = 119
P9_TCLUNK = 120
P9_RCLUNK = 121

P9_OREAD = 0
P9_OWRITE = 1
P9_NOTAG = 0xFFFF
P9_NOFID = 0xFFFFFFFF


class P9Error(Exception):
    pass


class P9Client:
    def __init__(self, host: str, port: int, msize: int = 65536):
        self.sock = socket.create_connection((host, port), timeout=10)
        self.sock.settimeout(None)
        self.msize = msize
        self.next_tag = 1
        self.next_fid = 1
        self.root_fid = 0
        self._version()
        self._attach()

    def close(self):
        try:
            self.sock.close()
        except Exception:
            pass

    def _alloc_tag(self) -> int:
        t = self.next_tag
        self.next_tag = (self.next_tag % 65000) + 1
        return t

    def _alloc_fid(self) -> int:
        f = self.next_fid
        self.next_fid += 1
        return f

    @staticmethod
    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<H", len(b)) + b

    @staticmethod
    def _unpack_str(buf: bytes, off: int):
        (n,) = struct.unpack_from("<H", buf, off)
        off += 2
        return buf[off : off + n].decode("utf-8", errors="replace"), off + n

    def _recvn(self, n: int) -> bytes:
        chunks = []
        rem = n
        while rem > 0:
            c = self.sock.recv(rem)
            if not c:
                raise P9Error("EOF from 9P server")
            chunks.append(c)
            rem -= len(c)
        return b"".join(chunks)

    def _rpc(self, mtype: int, payload: bytes, tag: int = None):
        if tag is None:
            tag = self._alloc_tag()
        size = 7 + len(payload)
        pkt = struct.pack("<IBH", size, mtype, tag) + payload
        self.sock.sendall(pkt)
        hdr = self._recvn(7)
        rsize, rtype, rtag = struct.unpack("<IBH", hdr)
        body = self._recvn(rsize - 7)
        if rtype == P9_RERROR:
            msg, _ = self._unpack_str(body, 0)
            raise P9Error(msg)
        if rtype != mtype + 1:
            raise P9Error(f"unexpected 9P reply type {rtype} for {mtype}")
        return body

    def _version(self):
        body = self._rpc(
            P9_TVERSION,
            struct.pack("<I", self.msize) + self._pack_str("9P2000"),
            tag=P9_NOTAG,
        )
        (srv_msize,) = struct.unpack_from("<I", body, 0)
        self.msize = min(self.msize, srv_msize)

    def _attach(self):
        self.root_fid = self._alloc_fid()
        self._rpc(
            P9_TATTACH,
            struct.pack("<II", self.root_fid, P9_NOFID)
            + self._pack_str("none")
            + self._pack_str(""),
        )

    def walk(self, path: str) -> int:
        parts = [p for p in path.split("/") if p]
        fid = self._alloc_fid()
        payload = struct.pack("<IIH", self.root_fid, fid, len(parts))
        for p in parts:
            payload += self._pack_str(p)
        body = self._rpc(P9_TWALK, payload)
        (nwqid,) = struct.unpack_from("<H", body, 0)
        if nwqid != len(parts):
            self.clunk(fid)
            raise P9Error(f"walk failed for {path}: {nwqid}/{len(parts)}")
        return fid

    def open(self, fid: int, mode: int):
        self._rpc(P9_TOPEN, struct.pack("<IB", fid, mode))

    def read(self, fid: int, offset: int, count: int) -> bytes:
        body = self._rpc(P9_TREAD, struct.pack("<IQi", fid, offset, count))
        (n,) = struct.unpack_from("<I", body, 0)
        return body[4 : 4 + n]

    def write(self, fid: int, offset: int, data: bytes) -> int:
        body = self._rpc(P9_TWRITE, struct.pack("<IQI", fid, offset, len(data)) + data)
        (n,) = struct.unpack_from("<I", body, 0)
        return n

    def clunk(self, fid: int):
        try:
            self._rpc(P9_TCLUNK, struct.pack("<I", fid))
        except Exception:
            pass

    def read_all(self, path: str) -> bytes:
        fid = self.walk(path)
        try:
            self.open(fid, P9_OREAD)
            off = 0
            out = []
            chunk = self.msize - 24
            while True:
                b = self.read(fid, off, chunk)
                if not b:
                    break
                out.append(b)
                off += len(b)
            return b"".join(out)
        finally:
            self.clunk(fid)

    def write_all(self, path: str, data: bytes):
        fid = self.walk(path)
        try:
            self.open(fid, P9_OWRITE)
            off = 0
            max_w = max(1024, self.msize - 24)
            if len(data) == 0:
                return
            while off < len(data):
                chunk = data[off : off + max_w]
                n = self.write(fid, off, chunk)
                if n <= 0:
                    raise P9Error(f"short write on {path}")
                off += n
        finally:
            self.clunk(fid)


# --- Qwen3.5 Prompt / Tool Formatter & Parser ---

QWEN_TOOL_INSTRUCTIONS = """If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
</IMPORTANT>"""


DEFAULT_ALLOWED_TOOLS = frozenset({"read_file", "ask_question", "search_web"})
ALLOWED_TOOLS = DEFAULT_ALLOWED_TOOLS
DEBUG_LOG = False


def is_tool_allowed(name: str) -> bool:
    return ALLOWED_TOOLS is None or name in ALLOWED_TOOLS


def build_sysprompt(req: dict) -> str:
    sys_parts = []
    si = req.get("systemInstruction")
    if isinstance(si, dict):
        for p in si.get("parts", []):
            if "text" in p:
                sys_parts.append(p["text"])
    sys_text = "\n".join(sys_parts).strip()

    tools = req.get("tools") or []
    fds = []
    for t in tools:
        for fd in t.get("functionDeclarations", []) or []:
            if is_tool_allowed(fd.get("name", "")):
                fds.append(fd)

    if not fds:
        return sys_text

    lines = []
    if sys_text:
        lines.append(sys_text)
        lines.append("")
    lines.extend(["# Tools", "", "You have access to the following functions:", "", "<tools>"])
    for fd in fds:
        params = fd.get("parametersJsonSchema") or fd.get("parameters") or {"type": "object", "properties": {}}
        tool_obj = {
            "type": "function",
            "function": {
                "name": fd["name"],
                "description": fd.get("description", ""),
                "parameters": params,
            },
        }
        lines.append(json.dumps(tool_obj, separators=(",", ":")))
    lines.append("</tools>")
    lines.append("")
    lines.append(QWEN_TOOL_INSTRUCTIONS)
    if ALLOWED_TOOLS is not None:
        allowed_list = ", ".join(sorted(fd["name"] for fd in fds))
        lines.append("")
        lines.append("<TOOL_ACCESS_POLICY>")
        lines.append("You are running in a restricted environment with a limited toolset.")
        lines.append(f"The ONLY tools you may call are: {allowed_list}.")
        lines.append("You do NOT have run_command, bash, shell, write_file, edit_file, or directory-listing tools.")
        lines.append("NEVER output <run_command>, <function=...>, or <tool_call> for any unlisted tool.")
        lines.append("If the user asks for something that requires a tool you do not have (such as running a command or listing a directory), tell them you cannot do that with your current tools.")
        lines.append("</TOOL_ACCESS_POLICY>")
    return "\n".join(lines)


def split_sys_volatile(sys_text: str) -> tuple:
    """
    Strip per-conversation lines (Conversation ID, Artifact Directory Path)
    from sys_text so the remaining system prompt hashes identically across
    conversations for prefix caching.
    """
    if not sys_text:
        return sys_text, ""
    kept = []
    volatile = []
    for line in sys_text.splitlines():
        if line.startswith("Conversation ID: ") or line.startswith("Artifact Directory Path: "):
            volatile.append(line)
        else:
            kept.append(line)
    if not volatile:
        return sys_text, ""
    return "\n".join(kept), "\n".join(volatile)


def build_tool_schemas(req: dict) -> dict:
    schemas = {}
    for t in req.get("tools") or []:
        for fd in t.get("functionDeclarations", []) or []:
            if not is_tool_allowed(fd.get("name", "")):
                continue
            params = fd.get("parametersJsonSchema") or fd.get("parameters") or {}
            schemas[fd["name"]] = params.get("properties", {})
    return schemas


def format_content_turn(turn: dict) -> tuple:
    role = turn.get("role", "user")
    parts = turn.get("parts", []) or []
    chunks = []
    tool_resps = []
    for p in parts:
        if p.get("thought"):
            continue
        if "text" in p and p["text"]:
            chunks.append(p["text"])
        elif "functionCall" in p:
            fc = p["functionCall"]
            name = fc.get("name", "")
            args = fc.get("args", {}) or {}
            lines = [f"<tool_call>\n<function={name}>"]
            for k, v in args.items():
                val = json.dumps(v) if isinstance(v, (dict, list)) else str(v)
                lines.append(f"<parameter={k}>\n{val}\n</parameter>")
            lines.append("</function>\n</tool_call>")
            chunks.append("\n".join(lines))
        elif "functionResponse" in p:
            fr = p["functionResponse"]
            resp = fr.get("response", {})
            body = json.dumps(resp) if isinstance(resp, (dict, list)) else str(resp)
            tool_resps.append(f"<tool_response>\n{body}\n</tool_response>")
    if tool_resps:
        text = "\n".join(tool_resps)
        if chunks:
            text = "\n".join(chunks) + "\n" + text
        return (role, text)
    return (role, "\n".join(chunks))


def coerce_param(val_str: str, prop_schema: dict):
    t = prop_schema.get("type") if isinstance(prop_schema, dict) else None
    if isinstance(t, list):
        t = next((x for x in t if x != "null"), t[0] if t else None)
    s = val_str.strip()
    if t == "integer":
        try:
            return int(s)
        except ValueError:
            return val_str
    if t == "number":
        try:
            return float(s)
        except ValueError:
            return val_str
    if t == "boolean":
        if s.lower() == "true":
            return True
        if s.lower() == "false":
            return False
        return val_str
    if t in ("object", "array"):
        try:
            return json.loads(s)
        except Exception:
            return val_str
    if t != "string" and ((s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]"))):
        try:
            return json.loads(s)
        except Exception:
            pass
    # Strip one leading/trailing newline if present from XML formatting, keep inner content
    if val_str.startswith("\n"):
        val_str = val_str[1:]
    if val_str.endswith("\n"):
        val_str = val_str[:-1]
    return val_str


def parse_tool_calls(block: str, schemas: dict) -> list:
    # Try XML <function=NAME><parameter=K>V</parameter>...</function> (one or more per <tool_call>)
    calls = []
    for m_fn in re.finditer(r"<function=([^\s>]+)>(.*?)</function>", block, re.DOTALL):
        name = m_fn.group(1).strip()
        inner = m_fn.group(2)
        prop_schemas = schemas.get(name, {})
        args = {}
        for m_p in re.finditer(r"<parameter=([^\s>]+)>(.*?)</parameter>", inner, re.DOTALL):
            pname = m_p.group(1).strip()
            pval = m_p.group(2)
            args[pname] = coerce_param(pval, prop_schemas.get(pname, {}))
        calls.append({"name": name, "args": args})
    if calls:
        return calls
    # Fallback shorthand XML: <NAME><parameter=K>V</parameter>...</function> or </NAME>
    for m_fn in re.finditer(r"<([A-Za-z_][A-Za-z0-9_]*)>(\s*<parameter=.*?)</(?:function|\1)>", block, re.DOTALL):
        name = m_fn.group(1).strip()
        if schemas and name not in schemas:
            continue
        inner = m_fn.group(2)
        prop_schemas = schemas.get(name, {})
        args = {}
        for m_p in re.finditer(r"<parameter=([^\s>]+)>(.*?)</parameter>", inner, re.DOTALL):
            pname = m_p.group(1).strip()
            pval = m_p.group(2)
            args[pname] = coerce_param(pval, prop_schemas.get(pname, {}))
        calls.append({"name": name, "args": args})
    if calls:
        return calls
    # Fallback JSON inside <tool_call>...</tool_call>
    inner = re.sub(r"^<tool_call>\s*|\s*</tool_call>$", "", block.strip(), flags=re.DOTALL)
    try:
        obj = json.loads(inner)
        if isinstance(obj, list):
            return [{"name": o["name"], "args": o.get("arguments") or o.get("args") or {}} for o in obj]
        return [{"name": obj["name"], "args": obj.get("arguments") or obj.get("args") or {}}]
    except Exception:
        return []


# --- Session Manager ---

class AifsSessionPool:
    MAX_IDLE_SESSIONS = 2

    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port
        self.lock = threading.Lock()
        self.sessions = {}  # sid -> {"sys", "think", "turns", "in_flight", "last_used"}
        self._seq = 0
        self.turn_checkpoints = []  # list of (sys, think, turns_list, prefix_hex)

    def _new_client(self) -> P9Client:
        return P9Client(self.host, self.port)

    @staticmethod
    def _turns_match(prefix_turns: list, full_turns: list) -> bool:
        return all(
            full_turns[i][0] == prefix_turns[i][0]
            and (full_turns[i][0] == "model" or full_turns[i][1] == prefix_turns[i][1])
            for i in range(len(prefix_turns))
        )

    @staticmethod
    def _first_turn_diff(prefix_turns: list, full_turns: list) -> int:
        for i in range(len(prefix_turns)):
            if full_turns[i][0] != prefix_turns[i][0]:
                return i
            if full_turns[i][0] != "model" and full_turns[i][1] != prefix_turns[i][1]:
                return i
        return -1

    @staticmethod
    def _session_size(entry: dict) -> tuple:
        turns = entry["turns"]
        return (len(turns), sum(len(t) for _, t in turns))

    def _evict_idle_locked(self, p9: P9Client, keep: int):
        idle = [
            (
                0 if entry.get("ephemeral") else 1,
                *self._session_size(entry),
                entry["last_used"],
                sid,
            )
            for sid, entry in self.sessions.items()
            if not entry["in_flight"] and not entry.get("pinned")
        ]
        pinned_idle = sum(
            1 for entry in self.sessions.values()
            if not entry["in_flight"] and entry.get("pinned")
        )
        idle.sort()
        while len(idle) + pinned_idle > keep and idle:
            _, _, _, _, old_sid = idle.pop(0)
            self.sessions.pop(old_sid, None)
            try:
                p9.write_all(f"{old_sid}/ctl", b"close")
            except Exception:
                pass

    def list_sessions(self) -> list:
        with self.lock:
            out = []
            for sid, entry in self.sessions.items():
                nturns, nchars = self._session_size(entry)
                out.append({
                    "sid": sid,
                    "turns": nturns,
                    "chars": nchars,
                    "in_flight": entry["in_flight"],
                    "ephemeral": entry.get("ephemeral", False),
                    "pinned": entry.get("pinned", False),
                    "last_used": entry["last_used"],
                })
            return out

    def set_pinned(self, sid: str, pinned: bool) -> list:
        with self.lock:
            if sid:
                entry = self.sessions.get(sid)
                if entry is None:
                    return []
                entry["pinned"] = pinned
                return [sid]
            if not pinned:
                changed = []
                for s, entry in self.sessions.items():
                    if entry.get("pinned"):
                        entry["pinned"] = False
                        changed.append(s)
                return changed
            candidates = [
                (*self._session_size(entry), entry["last_used"], s)
                for s, entry in self.sessions.items()
                if not entry.get("ephemeral")
            ]
            if not candidates:
                return []
            candidates.sort()
            best_sid = candidates[-1][3]
            self.sessions[best_sid]["pinned"] = True
            return [best_sid]

    def acquire_and_send(self, sys_text: str, think: bool, turns: list, ephemeral: bool = False) -> tuple:
        """
        Returns (P9Client, sid).
        Reuses an idle session if sys_text + prefix turns match; never closes
        concurrently in-flight sessions.
        """
        with self.lock:
            p9 = self._new_client()
            reuse_sid = None
            misses = []
            if not ephemeral:
                for sid, entry in self.sessions.items():
                    if entry.get("ephemeral"):
                        misses.append(f"{sid}:ephemeral")
                    elif entry["in_flight"]:
                        misses.append(f"{sid}:in_flight")
                    elif entry["sys"] != sys_text:
                        misses.append(f"{sid}:sys({len(entry['sys'])}!={len(sys_text)})")
                    elif entry["think"] != think:
                        misses.append(f"{sid}:think({entry['think']}!={think})")
                    elif len(turns) != len(entry["turns"]) + 1:
                        misses.append(f"{sid}:len({len(entry['turns'])}+1!={len(turns)})")
                    else:
                        diff = self._first_turn_diff(entry["turns"], turns)
                        if diff >= 0:
                            misses.append(f"{sid}:turn[{diff}]")
                        else:
                            reuse_sid = sid
                            break

            if reuse_sid is not None:
                sid = reuse_sid
                entry = self.sessions[sid]
                self._seq += 1
                entry["in_flight"] = True
                entry["last_used"] = self._seq
                prompt_text = turns[-1][1]
                if DEBUG_LOG:
                    sys.stderr.write(
                        f"[{logts()}] [bridge-debug] pool=reuse sid={sid} turns={len(turns)}\n"
                    )
                    sys.stderr.flush()
            else:
                if not ephemeral:
                    self._evict_idle_locked(p9, max(0, self.MAX_IDLE_SESSIONS - 1))

                sid = p9.read_all("clone").decode("utf-8").strip()
                p9.write_all(f"{sid}/ctl", f"think {1 if think else 0}".encode("utf-8"))
                if sys_text:
                    p9.write_all(f"{sid}/sysprompt", sys_text.encode("utf-8"))

                matched_cp = None
                if len(turns) == 1:
                    prompt_text = turns[0][1]
                else:
                    rest_start = 0
                    for cp_sys, cp_think, cp_turns, cp_prefix in reversed(self.turn_checkpoints):
                        if (
                            cp_sys == sys_text
                            and cp_think == think
                            and len(cp_turns) < len(turns)
                            and len(cp_turns) >= 2
                            and cp_turns[-1][0] == "model"
                            and self._turns_match(cp_turns, turns)
                        ):
                            try:
                                p9.write_all(f"{sid}/ctl", f"prefix {cp_prefix}".encode("utf-8"))
                                rest_start = len(cp_turns)
                                matched_cp = cp_prefix[:8]
                                break
                            except Exception:
                                pass

                    if rest_start == len(turns) - 1:
                        prompt_text = turns[-1][1]
                    else:
                        # Multi-turn cold start (e.g. --continue): serialize prior context
                        hist_lines = []
                        for r, t in turns[rest_start:-1]:
                            hist_lines.append(f"[{r}]\n{t}")
                        prompt_text = (
                            "<conversation_history>\n"
                            + "\n\n".join(hist_lines)
                            + "\n</conversation_history>\n\n"
                            + turns[-1][1]
                        )
                # All turns[:-1] are now present in the session (either via checkpoint
                # or serialized into <conversation_history>); do not truncate to rest_start.
                base_turns = list(turns[:-1])

                if DEBUG_LOG:
                    miss_str = ",".join(misses) if misses else "none"
                    if matched_cp is not None:
                        sys.stderr.write(
                            f"[{logts()}] [bridge-debug] pool=checkpoint sid={sid} "
                            f"rest={rest_start}/{len(turns)} prefix={matched_cp} "
                            f"ephemeral={ephemeral} misses=[{miss_str}]\n"
                        )
                    else:
                        sys.stderr.write(
                            f"[{logts()}] [bridge-debug] pool=cold sid={sid} "
                            f"turns={len(turns)} ephemeral={ephemeral} misses=[{miss_str}]\n"
                        )
                    sys.stderr.flush()

                self._seq += 1
                self.sessions[sid] = {
                    "sys": sys_text,
                    "think": think,
                    "ephemeral": ephemeral,
                    "pinned": False,
                    "turns": base_turns,
                    "in_flight": True,
                    "last_used": self._seq,
                }

            # Commit prompt (clunk triggers generation in aifs)
            p9.write_all(f"{sid}/prompt", prompt_text.encode("utf-8"))
            self.sessions[sid]["turns"].append(turns[-1])
            return p9, sid

    def record_model_turn(self, sid: str, text: str):
        close_ephemeral = False
        with self.lock:
            entry = self.sessions.get(sid)
            if entry is not None:
                if entry.get("ephemeral"):
                    self.sessions.pop(sid, None)
                    close_ephemeral = True
                else:
                    entry["turns"].append(("model", text))
                    self._seq += 1
                    entry["in_flight"] = False
                    entry["last_used"] = self._seq
                    try:
                        p9 = self._new_client()
                        try:
                            ctl_text = p9.read_all(f"{sid}/ctl").decode("utf-8", errors="replace")
                        finally:
                            p9.close()
                        for line in ctl_text.splitlines():
                            if line.startswith("prefix "):
                                pfx = line.split(" ", 1)[1].strip()
                                if len(pfx) == 32 and pfx != "00000000000000000000000000000000":
                                    self.turn_checkpoints.append(
                                        (entry["sys"], entry["think"], list(entry["turns"]), pfx)
                                    )
                                    if len(self.turn_checkpoints) > 128:
                                        self.turn_checkpoints = self.turn_checkpoints[-128:]
                                break
                    except Exception:
                        pass
        if close_ephemeral:
            try:
                p9 = self._new_client()
                try:
                    p9.write_all(f"{sid}/ctl", b"close")
                finally:
                    p9.close()
            except Exception:
                pass

    def release_on_error(self, sid: str):
        with self.lock:
            entry = self.sessions.pop(sid, None)
            if entry is not None:
                try:
                    p9 = self._new_client()
                    try:
                        p9.write_all(f"{sid}/ctl", b"close")
                    finally:
                        p9.close()
                except Exception:
                    pass


# --- Streaming Response Tag Splitter ---

class QwenStreamParser:
    """
    Incrementally splits raw model output into:
      ("thought", text)
      ("text", text)
      ("tool_call", raw_block)
    """
    def __init__(self, start_in_think: bool, tool_names=None):
        self.state = "THINK" if start_in_think else "TEXT"
        self.buf = ""
        self.saw_any = False
        self._eat_post_think_nl = 0
        self.tool_names = set(tool_names) if tool_names else set()
        self.tool_synthetic = False
        self.tool_end_tag = "</tool_call>"
        if self.tool_names:
            alts = "|".join(re.escape(n) for n in sorted(self.tool_names, key=len, reverse=True))
            self._short_re = re.compile(rf"<({alts})>\s*<parameter=")
            self._short_open_re = re.compile(rf"<({alts})>\s*$")
        else:
            self._short_re = None
            self._short_open_re = None

    def feed(self, chunk: str):
        self.buf += chunk
        out = []
        while self.buf:
            if self.state == "THINK":
                # Strip leading <think> if model emitted a duplicate despite prompt injection
                if not self.saw_any:
                    s = self.buf.lstrip()
                    if not s:
                        break
                    if len(s) < 7 and "<think>".startswith(s):
                        break
                    if s.startswith("<think>"):
                        idx = self.buf.find("<think>")
                        self.buf = self.buf[idx + 7 :]
                        if self.buf.startswith("\n"):
                            self.buf = self.buf[1:]
                        self.saw_any = True
                        continue
                self.saw_any = True
                end = self.buf.find("</think>")
                if end >= 0:
                    if end > 0:
                        out.append(("thought", self.buf[:end]))
                    self.buf = self.buf[end + 8 :]
                    self._eat_post_think_nl = 2
                    self.state = "TEXT"
                    continue
                # Hold back possible partial "</think>"
                safe = len(self.buf) - 8
                if safe > 0:
                    out.append(("thought", self.buf[:safe]))
                    self.buf = self.buf[safe:]
                break

            elif self.state == "TEXT":
                while self._eat_post_think_nl > 0 and self.buf.startswith("\n"):
                    self.buf = self.buf[1:]
                    self._eat_post_think_nl -= 1
                if not self.buf:
                    break
                if self._eat_post_think_nl > 0:
                    self._eat_post_think_nl = 0
                # Check if model opened <think> at start despite nothink
                if not self.saw_any:
                    s = self.buf.lstrip()
                    if not s:
                        break
                    if len(s) < 7 and "<think>".startswith(s):
                        break
                    if s.startswith("<think>"):
                        self.state = "THINK"
                        continue
                self.saw_any = True
                tc = self.buf.find("<tool_call>")
                fn = self.buf.find("<function=")
                sh_m = self._short_re.search(self.buf) if self._short_re else None
                sh = sh_m.start() if sh_m else -1

                cands = []
                if tc >= 0:
                    cands.append((tc, "tc", None))
                if fn >= 0:
                    cands.append((fn, "fn", None))
                if sh >= 0:
                    cands.append((sh, "sh", sh_m))
                if cands:
                    pos, kind, m = min(cands, key=lambda x: x[0])
                    if pos > 0:
                        out.append(("text", self.buf[:pos]))
                    if kind == "tc":
                        self.buf = self.buf[pos:]
                        self.tool_synthetic = False
                        self.tool_end_tag = "</tool_call>"
                    elif kind == "fn":
                        self.buf = "<tool_call>\n" + self.buf[pos:]
                        self.tool_synthetic = True
                        self.tool_end_tag = "</function>"
                    else:
                        name = m.group(1)
                        rest = self.buf[pos + len(name) + 2 :]
                        self.buf = f"<tool_call>\n<function={name}>{rest}"
                        self.tool_synthetic = True
                        self.tool_end_tag = f"</{name}>"
                    self.state = "TOOL"
                    continue

                # Hold back possible partial "<tool_call>", "<function=", or "<tool_name>\n<parameter="
                hold = -1
                if self._short_open_re:
                    om = self._short_open_re.search(self.buf)
                    if om:
                        hold = om.start()
                lt = self.buf.rfind("<")
                if lt >= 0:
                    tail = self.buf[lt:]
                    if self._short_open_re and len(tail) < 11 and "<parameter=".startswith(tail):
                        om2 = self._short_open_re.search(self.buf[:lt])
                        if om2 and (hold < 0 or om2.start() < hold):
                            hold = om2.start()
                    if (
                        (len(tail) < 11 and "<tool_call>".startswith(tail))
                        or (len(tail) < 10 and "<function=".startswith(tail))
                        or any(
                            len(tail) < len(n) + 2 and f"<{n}>".startswith(tail)
                            for n in self.tool_names
                        )
                    ):
                        if hold < 0 or lt < hold:
                            hold = lt
                if hold >= 0:
                    if hold > 0:
                        out.append(("text", self.buf[:hold]))
                        self.buf = self.buf[hold:]
                    break
                out.append(("text", self.buf))
                self.buf = ""
                break

            elif self.state == "TOOL":
                end = self.buf.find("</tool_call>")
                if end >= 0:
                    block = self.buf[: end + 12]
                    out.append(("tool_call", block))
                    self.buf = self.buf[end + 12 :]
                    self.state = "TEXT"
                    continue
                if self.tool_synthetic:
                    e1 = self.buf.find("</function>")
                    e2 = self.buf.find(self.tool_end_tag) if self.tool_end_tag != "</function>" else -1
                    if e1 >= 0 and (e2 < 0 or e1 <= e2):
                        block = self.buf[: e1 + 11] + "\n</tool_call>"
                        out.append(("tool_call", block))
                        self.buf = self.buf[e1 + 11 :]
                        self.state = "TEXT"
                        continue
                    if e2 >= 0:
                        tlen = len(self.tool_end_tag)
                        block = self.buf[:e2] + "</function>\n</tool_call>"
                        out.append(("tool_call", block))
                        self.buf = self.buf[e2 + tlen :]
                        self.state = "TEXT"
                        continue
                break
        return out

    def finish(self):
        out = []
        if self.buf:
            if self.state == "THINK":
                out.append(("thought", self.buf))
            elif self.state == "TOOL":
                if "</function>" in self.buf:
                    out.append(("tool_call", self.buf + "</tool_call>"))
                else:
                    out.append(("text", self.buf))
            else:
                out.append(("text", self.buf))
            self.buf = ""
        return out


# --- HTTP Server ---

POOL: AifsSessionPool = None
MODEL_NAME = "qwen3.5-35b-a3b"
DUMP_DIR = None
_DUMP_SEQ = 0
_DUMP_LOCK = threading.Lock()
_DUMP_MAX_FILES = 64


def dump_exchange(path: str, sid: str, sys_text: str, gen_cfg: dict, turns: list, thoughts: str, out_txt: str) -> str:
    global _DUMP_SEQ
    if not DUMP_DIR:
        return ""
    os.makedirs(DUMP_DIR, exist_ok=True)
    with _DUMP_LOCK:
        _DUMP_SEQ += 1
        seq = _DUMP_SEQ
    model_tag = path.rsplit("/", 1)[-1].split(":")[0]
    fname = f"{seq:04d}_sid{sid}_{model_tag}.txt"
    fpath = os.path.join(DUMP_DIR, fname)
    with open(fpath, "w", encoding="utf-8") as f:
        f.write(f"path: {path}\nsid: {sid}\ngenCfg: {json.dumps(gen_cfg)}\n")
        f.write(f"sys_len: {len(sys_text)}\nturns: {len(turns)}\n")
        if sys_text:
            f.write("\n=== SYSTEM ===\n")
            f.write(sys_text)
            f.write("\n")
        for i, (role, txt) in enumerate(turns):
            f.write(f"\n=== TURN {i} ({role}) ===\n")
            f.write(txt)
            f.write("\n")
        if thoughts:
            f.write("\n=== THOUGHTS ===\n")
            f.write(thoughts)
            f.write("\n")
        f.write("\n=== OUTPUT ===\n")
        f.write(out_txt)
        f.write("\n")
    try:
        files = sorted(f for f in os.listdir(DUMP_DIR) if f.endswith(".txt"))
        for old in files[:-_DUMP_MAX_FILES]:
            os.remove(os.path.join(DUMP_DIR, old))
    except Exception:
        pass
    return fpath


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


class GeminiHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        sys.stderr.write(f"[{logts()}] [bridge] {fmt % args}\n")
        sys.stderr.flush()

    def _send_json(self, code: int, obj: dict):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path.rstrip("/")
        if path == "/v1beta/models":
            self._send_json(200, {"models": [{"name": f"models/{MODEL_NAME}", "displayName": MODEL_NAME}]})
            return
        if path == "/_bridge/sessions":
            self._send_json(200, {"sessions": POOL.list_sessions()})
            return
        self._send_json(404, {"error": {"code": 404, "message": "not found"}})

    def do_POST(self):
        t0 = time.monotonic()
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path.rstrip("/")
        if path == "/_bridge/pin" or path.startswith("/_bridge/pin/"):
            sid = path[len("/_bridge/pin/"):] if path.startswith("/_bridge/pin/") else ""
            pinned = POOL.set_pinned(sid, True)
            self._send_json(200 if pinned else 404, {"pinned": pinned, "sessions": POOL.list_sessions()})
            return
        if path == "/_bridge/unpin" or path.startswith("/_bridge/unpin/"):
            sid = path[len("/_bridge/unpin/"):] if path.startswith("/_bridge/unpin/") else ""
            unpinned = POOL.set_pinned(sid, False)
            self._send_json(200, {"unpinned": unpinned, "sessions": POOL.list_sessions()})
            return
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n).decode("utf-8"))

        is_stream = ":streamGenerateContent" in parsed.path
        sys_text, sys_volatile = split_sys_volatile(build_sysprompt(req))
        schemas = build_tool_schemas(req)
        turns = [format_content_turn(c) for c in (req.get("contents") or [])]
        if not turns:
            self._send_json(400, {"error": {"code": 400, "message": "empty contents"}})
            return
        if sys_volatile:
            turns[0] = (turns[0][0], f"<session_context>\n{sys_volatile}\n</session_context>\n\n{turns[0][1]}")

        gen_cfg = req.get("generationConfig") or {}
        think_cfg = gen_cfg.get("thinkingConfig") or {}
        think_budget = think_cfg.get("thinkingBudget", 1024)
        think_level = str(think_cfg.get("thinkingLevel", "")).lower()
        include_thoughts = think_cfg.get("includeThoughts", True)
        is_flash_lite = "flash-lite" in parsed.path.lower()
        is_ephemeral = "flash" in parsed.path.lower()
        think_on = (
            (not is_flash_lite)
            and (think_budget != 0)
            and (think_level not in ("none", "off", "minimal"))
        )
        if DEBUG_LOG:
            last_u = turns[-1][1]
            if len(last_u) > 400:
                last_u = last_u[:400] + "...(truncated)"
            sys.stderr.write(
                f"[{logts()}] [bridge-debug] path={parsed.path} think={think_on} genCfg={json.dumps(gen_cfg)} "
                f"sys_len={len(sys_text)} turns={len(turns)} last_user={last_u!r}\n"
            )
            sys.stderr.flush()

        if is_ephemeral and not is_flash_lite:
            self._send_json(
                200,
                {
                    "candidates": [{"finishReason": "STOP", "index": 0}],
                    "usageMetadata": {"promptTokenCount": 0, "candidatesTokenCount": 0, "totalTokenCount": 0},
                },
            )
            return

        try:
            p9, sid = POOL.acquire_and_send(sys_text, think_on, turns, ephemeral=is_ephemeral)
        except Exception as e:
            self._send_json(500, {"error": {"code": 500, "message": str(e)}})
            return

        if is_stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

        parser = QwenStreamParser(start_in_think=think_on, tool_names=schemas.keys())
        dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        full_model_text = []
        full_thought_text = []
        collected_parts = []

        client_gone = False

        def emit_items(items):
            nonlocal client_gone
            if client_gone:
                return
            parts = []
            for kind, val in items:
                if kind == "thought":
                    if val:
                        full_thought_text.append(val)
                    if include_thoughts and val:
                        parts.append({"thought": True, "text": val})
                elif kind == "text":
                    if val:
                        full_model_text.append(val)
                        parts.append({"text": val})
                elif kind == "tool_call":
                    full_model_text.append(val)
                    fcs = parse_tool_calls(val, schemas)
                    if not fcs:
                        parts.append({"text": "[Blocked unparseable tool call]"})
                    else:
                        for fc in fcs:
                            if is_tool_allowed(fc["name"]):
                                parts.append({"functionCall": fc})
                            else:
                                parts.append({"text": f"[Blocked disallowed tool call: {fc['name']}]"})
            if not parts:
                return
            if is_stream:
                evt = {"candidates": [{"content": {"role": "model", "parts": parts}, "index": 0}]}
                line = f"data: {json.dumps(evt)}\n\n".encode("utf-8")
                try:
                    self.wfile.write(line)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    client_gone = True
                    try:
                        p9.write_all(f"{sid}/ctl", b"stop")
                    except Exception:
                        pass
            else:
                collected_parts.extend(parts)

        try:
            fid = p9.walk(f"{sid}/response")
            p9.open(fid, P9_OREAD)
            off = 0
            chunk_sz = max(1024, p9.msize - 24)
            try:
                while True:
                    b = p9.read(fid, off, chunk_sz)
                    if not b:
                        break
                    off += len(b)
                    s = dec.decode(b, final=False)
                    if s:
                        emit_items(parser.feed(s))
                tail = dec.decode(b"", final=True)
                if tail:
                    emit_items(parser.feed(tail))
                emit_items(parser.finish())
            finally:
                p9.clunk(fid)
        except Exception:
            POOL.release_on_error(sid)
            raise
        finally:
            p9.close()

        out_full = "".join(full_model_text)
        POOL.record_model_turn(sid, out_full)
        dump_path = ""
        if DUMP_DIR:
            try:
                dump_path = dump_exchange(
                    parsed.path, sid, sys_text, gen_cfg, turns, "".join(full_thought_text), out_full
                )
            except Exception:
                pass
        if DEBUG_LOG:
            out_txt = out_full
            if len(out_txt) > 400:
                out_txt = out_txt[:400] + "...(truncated)"
            dump_tag = f" dump={dump_path}" if dump_path else ""
            sys.stderr.write(
                f"[{logts()}] [bridge-debug] sid={sid} dt={time.monotonic() - t0:.2f}s "
                f"path={parsed.path}{dump_tag} out={out_txt!r}\n"
            )
            sys.stderr.flush()

        if is_stream:
            if not client_gone:
                end_evt = {
                    "candidates": [{"content": {"role": "model", "parts": []}, "finishReason": "STOP", "index": 0}],
                    "usageMetadata": {"promptTokenCount": 0, "candidatesTokenCount": 0, "totalTokenCount": 0},
                }
                try:
                    self.wfile.write(f"data: {json.dumps(end_evt)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
        else:
            self._send_json(
                200,
                {
                    "candidates": [{"content": {"role": "model", "parts": collected_parts}, "finishReason": "STOP", "index": 0}],
                    "usageMetadata": {"promptTokenCount": 0, "candidatesTokenCount": 0, "totalTokenCount": 0},
                },
            )


def main():
    global POOL, MODEL_NAME, ALLOWED_TOOLS, DEBUG_LOG, DUMP_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--listen", default="127.0.0.1:8080")
    ap.add_argument("--aifs", default="127.0.0.1:9999")
    ap.add_argument("--model", default="qwen3.5-35b-a3b")
    ap.add_argument(
        "--allow-tools",
        default=None,
        help="Comma-separated tool allowlist (default: read_file,ask_question,search_web; empty string disables all tools)",
    )
    ap.add_argument(
        "--allow-all-tools",
        action="store_true",
        help="Disable tool filtering and expose all declared tools",
    )
    ap.add_argument(
        "--debug",
        action="store_true",
        help="Log request generationConfig, prompt summary, and model output to stderr",
    )
    ap.add_argument(
        "--dump-dir",
        default=None,
        help="Write full prompts, thoughts, and outputs (last 64 requests) to this directory",
    )
    args = ap.parse_args()
    DEBUG_LOG = args.debug
    DUMP_DIR = args.dump_dir

    if args.allow_all_tools:
        ALLOWED_TOOLS = None
    elif args.allow_tools is not None:
        ALLOWED_TOOLS = frozenset(t.strip() for t in args.allow_tools.split(",") if t.strip())
    else:
        ALLOWED_TOOLS = DEFAULT_ALLOWED_TOOLS

    ahost, aport = args.aifs.rsplit(":", 1)
    lhost, lport = args.listen.rsplit(":", 1)
    MODEL_NAME = args.model
    POOL = AifsSessionPool(ahost, int(aport))

    srv = ThreadingHTTPServer((lhost, int(lport)), GeminiHandler)
    tools_desc = "ALL" if ALLOWED_TOOLS is None else sorted(ALLOWED_TOOLS)
    print(
        f"gemini_bridge listening on http://{lhost}:{lport} -> aifs {ahost}:{aport} (allowed tools: {tools_desc})",
        file=sys.stderr,
        flush=True,
    )
    srv.serve_forever()


if __name__ == "__main__":
    main()
