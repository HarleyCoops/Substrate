"""Offline PrimeIntellect-ai/renderers token-ID bridge and live token-by-token socket streamer.

Enables offline tokenizer loading (HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1), keeps all text
templating and tokenization outside the freestanding ARM64 assembly binary, preserves exact KV
prefix continuity via STATS pos=<cur_pos> + full_ids[cur_pos:], and streams token-by-token over
Unix domain socket or pipe using GEN 1 <delta_csv> followed by GEN 1 <last_sampled_id>.
"""

from __future__ import annotations

from copy import deepcopy
import json
import os
import socket
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

# Disable online Hugging Face loading before importing renderers.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

INTELLECT4_DEFAULT_STOP_IDS: tuple[int, ...] = (1, 128016)
MAX_PAIRS_PER_STEER_CMD = 256


class PrefixDivergenceError(RuntimeError):
    """Raised when rendered conversation prefix diverges from tokens already committed to KV."""


@dataclass
class ToolCallSpec:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ParsedAssistantTurn:
    content: str
    reasoning_content: str
    tool_calls: list[ToolCallSpec] = field(default_factory=list)
    completion_ids: list[int] = field(default_factory=list)
    stop_reason: str = "max_tokens"

    def as_message(self) -> dict[str, Any]:
        msg = {
            "role": "assistant", "content": self.content, "reasoning_content": self.reasoning_content,
            "completion_ids": list(self.completion_ids),
        }
        if self.tool_calls:
            msg["tool_calls"] = [
                {"id": tc.id, "name": tc.name, "arguments": tc.arguments} for tc in self.tool_calls
            ]
        return msg


@dataclass
class StreamStepMetrics:
    prefill_tokens: int
    generated_tokens: int
    prefill_seconds: float
    decode_seconds: float
    stats_before: dict[str, int]
    stats_after: dict[str, int]
    cur_pos_after: int


class EngineSessionClient:
    """Line-oriented client for build/intellect4-pi5 over AF_UNIX (--socket) or stdio (--pipe)."""

    def __init__(
        self,
        sock_path: Path | None = None,
        proc: subprocess.Popen[str] | None = None,
    ) -> None:
        if (sock_path is None) == (proc is None):
            raise ValueError("Provide exactly one of sock_path or proc")
        self._sock: socket.socket | None = None
        self._proc = proc
        if sock_path is not None:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.connect(str(sock_path))
            self._sock = s
            self._reader = s.makefile("r", encoding="utf-8", newline="\n")
            self._writer = s.makefile("w", encoding="utf-8", newline="\n")
        else:
            assert proc is not None and proc.stdin is not None and proc.stdout is not None
            self._reader = proc.stdout
            self._writer = proc.stdin

    @classmethod
    def connect_unix(cls, sock_path: Path, timeout_s: float = 15.0) -> "EngineSessionClient":
        deadline = time.monotonic() + timeout_s
        while not sock_path.exists():
            if time.monotonic() > deadline:
                raise TimeoutError(f"Timed out waiting for engine socket: {sock_path}")
            time.sleep(0.02)
        return cls(sock_path=sock_path)

    def send_raw(self, cmd_line: str) -> str:
        clean = cmd_line.strip()
        if "\n" in clean or "\r" in clean:
            raise ValueError(f"Wire command must be single-line: {cmd_line!r}")
        self._writer.write(clean + "\n")
        self._writer.flush()
        reply = self._reader.readline()
        if not reply:
            raise EOFError(f"Engine closed connection while awaiting reply to {clean!r}")
        reply_s = reply.strip()
        if reply_s.startswith("ERR"):
            raise RuntimeError(f"Engine error for {clean!r}: {reply_s}")
        if not reply_s.startswith("OK"):
            raise RuntimeError(f"Unexpected engine response for {clean!r}: {reply_s!r}")
        return reply_s

    def stats(self) -> dict[str, int]:
        reply = self.send_raw("STATS")
        out: dict[str, int] = {}
        body = reply[3:].strip() if len(reply) > 3 else ""
        for item in body.split():
            k, v = item.split("=", 1)
            out[k] = int(v)
        return out

    def reset(self) -> None:
        self.send_raw("RESET")

    def gen_step(self, input_ids: Sequence[int], max_new: int = 1) -> list[int]:
        if not input_ids:
            raise ValueError("gen_step requires at least 1 input token ID")
        if not 0 <= max_new <= 8192:
            raise ValueError("Requested output exceeds the engine token buffer")
        # The server has a 32 KiB line buffer and space for 8192 IDs.
        # Only the final chunk may sample. Earlier chunks fill KV with GEN 0.
        parts = []
        size = 0
        for tid in input_ids:
            part = str(int(tid))
            if len(parts) == 8192 or size + len(part) + 1 > 32768 - 16:
                self.send_raw("GEN 0 " + ",".join(parts))
                size = 0
                parts.clear()
            parts.append(part)
            size += len(part) + 1
        reply = self.send_raw(f"GEN {int(max_new)} " + ",".join(parts))
        if reply == "OK":
            return []
        payload = reply[3:].strip()
        return [int(x) for x in payload.split(",")] if payload else []

    def warm(self, bricks: Sequence[tuple[int, int]]) -> int:
        if not bricks:
            return 0
        loaded_total = 0
        for start in range(0, len(bricks), MAX_PAIRS_PER_STEER_CMD):
            chunk = bricks[start : start + MAX_PAIRS_PER_STEER_CMD]
            spec = ",".join(f"{int(l)}:{int(e)}" for l, e in chunk)
            reply = self.send_raw(f"WARM {spec}")
            loaded_total += int(reply.split()[1])
        return loaded_total

    def pin(self, bricks: Sequence[tuple[int, int]]) -> int:
        if not bricks:
            return self.stats().get("pinned", 0)
        pinned_now = 0
        for start in range(0, len(bricks), MAX_PAIRS_PER_STEER_CMD):
            chunk = bricks[start : start + MAX_PAIRS_PER_STEER_CMD]
            spec = ",".join(f"{int(l)}:{int(e)}" for l, e in chunk)
            reply = self.send_raw(f"PIN {spec}")
            pinned_now = int(reply.split()[1])
        return pinned_now

    def unpin_all(self) -> int:
        reply = self.send_raw("UNPIN_ALL")
        parts = reply.split()
        return int(parts[1]) if len(parts) > 1 else 0

    def save_kv(self, path: Path) -> None:
        self.send_raw(f"SAVE_KV {path}")

    def load_kv(self, path: Path) -> int:
        reply = self.send_raw(f"LOAD_KV {path}")
        return int(reply.split()[1])

    def dump_logits(self, path: Path) -> None:
        self.send_raw(f"DUMP_LOGITS {path}")

    def quit(self) -> None:
        try:
            self.send_raw("QUIT")
        finally:
            self.close()

    def close(self) -> None:
        if self._sock is not None:
            for handle in (self._reader, self._writer, self._sock):
                try:
                    handle.close()
                except OSError:
                    pass
            self._sock = None


class BaseTokenRenderer:
    """Common token-boundary interface shared by PrimeIntellect renderers and offline CI fallbacks."""

    stop_token_ids: tuple[int, ...]
    thought_open_id: int | None
    thought_close_id: int | None
    tool_open_id: int | None
    tool_close_id: int | None

    def render_ids(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
        add_generation_prompt: bool = True,
    ) -> list[int]:
        raise NotImplementedError

    def decode_token(self, token_id: int) -> str:
        raise NotImplementedError

    def decode_ids(self, token_ids: Sequence[int]) -> str:
        raise NotImplementedError

    def parse_response(
        self,
        completion_ids: Sequence[int],
        prompt_ids: Sequence[int] | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> ParsedAssistantTurn:
        raise NotImplementedError


def _parse_json_tool_payload(raw_text: str, call_idx: int) -> ToolCallSpec | None:
    txt = raw_text.strip()
    if not txt:
        return None
    try:
        obj = json.loads(txt)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or "name" not in obj:
        return None
    args = obj.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {"raw": args}
    if not isinstance(args, dict):
        args = {"value": args}
    return ToolCallSpec(
        id=str(obj.get("id", f"call_{call_idx}")),
        name=str(obj["name"]),
        arguments=args,
    )


class PrimeRenderersAdapter(BaseTokenRenderer):
    """INTELLECT-4 uses untagged reasoning, user/content fields and a turn-level return."""

    def __init__(self, renderer_obj: Any, tokenizer_obj: Any) -> None:
        self._rdr = renderer_obj
        self._tok = tokenizer_obj
        self.stop_token_ids = tuple(renderer_obj.get_stop_token_ids())
        if set(self.stop_token_ids) != set(INTELLECT4_DEFAULT_STOP_IDS):
            raise ValueError(f"Unexpected INTELLECT-4 stop tokens: {self.stop_token_ids}")
        self.return_id = tokenizer_obj.convert_tokens_to_ids("<｜return｜>")

    def render_ids(self, messages, tools=None, add_generation_prompt=True) -> list[int]:
        return self._rdr.render_ids(list(messages), tools=tools, add_generation_prompt=add_generation_prompt)

    def extend(self, prompt, completion, new_messages, tools, call_ids) -> list[int]:
        rendered = self._rdr.bridge_to_next_turn(
            prompt, completion, list(new_messages), tools=tools, previous_tool_call_ids=call_ids
        )
        if rendered is None:
            raise PrefixDivergenceError("Cannot extend this INTELLECT-4 turn safely. Reset the session.")
        return rendered.token_ids

    def decode_token(self, token_id: int) -> str:
        return self.decode_ids([token_id])

    def decode_ids(self, token_ids: Sequence[int]) -> str:
        return self._tok.decode(list(token_ids), skip_special_tokens=False)

    def live_decoder(self, on_thought, on_content):
        from renderers.intellect4 import TAGS
        from tokenizers.decoders import DecodeStream

        tags = {self._tok.convert_tokens_to_ids(tag): tag for tag in TAGS}
        decoder = DecodeStream(skip_special_tokens=False)
        mode = "reasoning"

        def emit(tid: int) -> None:
            nonlocal mode, decoder
            if tid in tags:
                tag = tags[tid]
                if mode == "reasoning" and tag == "<｜user｜>":
                    mode = "user"
                elif mode == "user" and tag == "<｜content｜>":
                    mode = "content"
                else:
                    # Tool arguments also contain content fields. Never display those.
                    mode = "hidden"
                decoder = DecodeStream(skip_special_tokens=False)
                return
            callback = on_thought if mode == "reasoning" else on_content if mode == "content" else None
            if callback:
                piece = decoder.step(self._tok.backend_tokenizer, tid)
                if piece:
                    callback(piece, tid)

        return emit

    def parse_response(self, completion_ids, prompt_ids=None, tools=None) -> ParsedAssistantTurn:
        ids = list(completion_ids)
        parsed = self._rdr.parse_response(ids, tools=tools, prompt_ids=prompt_ids)
        turn = ParsedAssistantTurn(parsed.content or "", parsed.reasoning_content or "", completion_ids=ids)
        if not ids or ids[-1] not in self.stop_token_ids:
            return turn  # Never dispatch a partial turn, even after one closed call.
        turn.stop_reason = "stop"
        if ids[-1] != self.return_id or not parsed.tool_calls:
            return turn
        if self._rdr.format_violation(ids):
            raise ValueError("Malformed INTELLECT-4 tool turn")
        schemas = {s["name"]: s["parameters"] for s in tools or []}
        for idx, call in enumerate(parsed.tool_calls):
            if call.status != "ok" or call.name not in schemas or not isinstance(call.arguments, dict):
                raise ValueError(f"Invalid or unavailable tool call: {call.name!r}")
            schema = schemas[call.name]
            args = call.arguments
            props = schema["properties"]
            if not set(schema.get("required", ())) <= args.keys() <= props.keys():
                raise ValueError(f"Invalid arguments for {call.name}")
            for key, value in args.items():
                kind = props[key]["type"]
                allowed = {"string": (str,), "integer": (int,), "number": (int, float)}
                if type(value) not in allowed[kind]:
                    raise ValueError(f"Expected {kind} for {call.name}.{key}")
            turn.tool_calls.append(ToolCallSpec(f"call_{idx}", call.name, args))
        turn.stop_reason = "tool_call"
        return turn


class RawTokenizerHarmonyRenderer(BaseTokenRenderer):
    """Tiny CI fixture renderer backed by tokenizers.Tokenizer."""

    def __init__(
        self,
        tokenizer_json_path: Path,
        stop_ids: Sequence[int] = INTELLECT4_DEFAULT_STOP_IDS,
    ) -> None:
        from tokenizers import Tokenizer  # type: ignore[import-not-found]

        self._tok = Tokenizer.from_file(str(tokenizer_json_path))
        self._vocab: dict[str, int] = self._tok.get_vocab()
        self.bos_id = self._vocab.get("<\uff5cbegin\u2581of\u2581sentence\uff5c>", 0)
        self.start_id = self._vocab.get("<|start|>")
        self.msg_id = self._vocab.get("<|message|>")
        self.end_id = self._vocab.get("<|end|>", 128016)
        self.call_id = self._vocab.get("<|call|>")
        self.thought_open_id = self._vocab.get("<|thought|>") or self._vocab.get("<think>")
        self.thought_close_id = self._vocab.get("<|/thought|>") or self._vocab.get("</think>")
        self.tool_open_id = self._vocab.get("<tool_call>") or self._vocab.get("<|tool_call|>")
        self.tool_close_id = self._vocab.get("</tool_call>") or self._vocab.get("<|/tool_call|>") or self.call_id

        stops = list(dict.fromkeys([*stop_ids, *( [self.end_id] if self.end_id is not None else [] )]))
        self.stop_token_ids = tuple(int(x) for x in stops)

    def _enc(self, text: str) -> list[int]:
        return [int(x) for x in self._tok.encode(text, add_special_tokens=False).ids]

    def _wrap_role(self, role_header: str, body_ids: Sequence[int], end_tok: int | None = None) -> list[int]:
        term = self.end_id if end_tok is None else end_tok
        if self.start_id is not None and self.msg_id is not None and term is not None:
            return [self.start_id, *self._enc(role_header), self.msg_id, *body_ids, term]
        return [*self._enc(f"<|{role_header}|>\n"), *body_ids, *( [term] if term is not None else [] )]

    def render_ids(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
        add_generation_prompt: bool = True,
    ) -> list[int]:
        ids: list[int] = [int(self.bos_id)]
        if tools:
            tools_blob = json.dumps(list(tools), separators=(",", ":"), sort_keys=True)
            ids.extend(self._wrap_role("system", self._enc(f"Tools: {tools_blob}")))

        for msg in messages:
            role = str(msg.get("role", "user"))
            if "completion_ids" in msg and role == "assistant":
                # Exact token-level preservation of prior assistant turn!
                ids.extend(int(x) for x in msg["completion_ids"])
                if self.end_id is not None and (not ids or ids[-1] != self.end_id):
                    if self.call_id is None or ids[-1] != self.call_id:
                        ids.append(int(self.end_id))
                continue

            content = str(msg.get("content", "") or "")
            reasoning = str(msg.get("reasoning_content", "") or "")
            tcalls = msg.get("tool_calls") or []
            body: list[int] = []
            if reasoning and self.thought_open_id is not None and self.thought_close_id is not None:
                body.extend([self.thought_open_id, *self._enc(reasoning), self.thought_close_id])
            if content:
                body.extend(self._enc(content))
            for tc in tcalls:
                payload = json.dumps(
                    {"name": tc["name"], "arguments": tc.get("arguments", {})},
                    separators=(",", ":"),
                    sort_keys=True,
                )
                if self.tool_open_id is not None and self.tool_close_id is not None:
                    body.extend([self.tool_open_id, *self._enc(payload), self.tool_close_id])
                else:
                    body.extend(self._enc(f"<tool_call>{payload}</tool_call>"))
            end_tok = self.call_id if (tcalls and self.call_id is not None) else self.end_id
            ids.extend(self._wrap_role(role, body, end_tok=end_tok))

        if add_generation_prompt:
            if self.start_id is not None and self.msg_id is not None:
                ids.extend([self.start_id, *self._enc("assistant"), self.msg_id])
            else:
                ids.extend(self._enc("<|assistant|>\n"))
        return ids

    def decode_token(self, token_id: int) -> str:
        return str(self._tok.decode([int(token_id)], skip_special_tokens=False))

    def decode_ids(self, token_ids: Sequence[int]) -> str:
        return str(self._tok.decode([int(x) for x in token_ids], skip_special_tokens=False))

    def parse_response(
        self,
        completion_ids: Sequence[int],
        prompt_ids: Sequence[int] | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> ParsedAssistantTurn:
        del prompt_ids
        return _parse_token_level_completion(self, [int(x) for x in completion_ids])


class SyntheticByteTokenRenderer(BaseTokenRenderer):
    """Zero-dependency deterministic byte-level + special-token renderer for 512-vocab tiny CI models.

    Maps:
      0      : BOS
      1      : EOS_0
      2..257 : Raw UTF-8 bytes 0x00..0xFF (byte + 2)
      500    : <|start|>
      501    : <|message|>
      502    : <|thought|>
      503    : <|/thought|>
      504    : <|tool_call|>
      505    : <|/tool_call|>
      506    : <|system|>
      507    : <|user|>
      508    : <|assistant|>
      509    : <|tool|>
      511    : <|end|> (EOS_1)
    """

    BOS_ID = 0
    EOS_0 = 1
    BYTE_OFFSET = 2
    START_ID = 500
    MSG_ID = 501
    THOUGHT_OPEN = 502
    THOUGHT_CLOSE = 503
    TOOL_OPEN = 504
    TOOL_CLOSE = 505
    ROLE_IDS = {
        "system": 506,
        "user": 507,
        "assistant": 508,
        "tool": 509,
    }
    END_ID = 511

    SPECIAL_STRINGS = {
        0: "<|bos|>",
        1: "<|eos|>",
        500: "<|start|>",
        501: "<|message|>",
        502: "<|thought|>",
        503: "<|/thought|>",
        504: "<|tool_call|>",
        505: "<|/tool_call|>",
        506: "system",
        507: "user",
        508: "assistant",
        509: "tool",
        511: "<|end|>",
    }

    def __init__(self, vocab_size: int = 512, stop_ids: Sequence[int] = (1, 511)) -> None:
        if vocab_size < 512:
            raise ValueError(f"SyntheticByteTokenRenderer requires vocab_size >= 512, got {vocab_size}")
        self.vocab_size = vocab_size
        self.stop_token_ids = tuple(int(x) for x in stop_ids)
        self.thought_open_id = self.THOUGHT_OPEN
        self.thought_close_id = self.THOUGHT_CLOSE
        self.tool_open_id = self.TOOL_OPEN
        self.tool_close_id = self.TOOL_CLOSE

    def encode_text(self, text: str) -> list[int]:
        return [b + self.BYTE_OFFSET for b in text.encode("utf-8")]

    def render_ids(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
        add_generation_prompt: bool = True,
    ) -> list[int]:
        ids: list[int] = [self.BOS_ID]
        if tools:
            spec = json.dumps([t.get("name", "") for t in tools], separators=(",", ":"))
            ids.extend([self.START_ID, self.ROLE_IDS["system"], self.MSG_ID, *self.encode_text(spec), self.END_ID])

        for msg in messages:
            role = str(msg.get("role", "user"))
            role_tok = self.ROLE_IDS.get(role, self.ROLE_IDS["user"])
            if role == "assistant" and "completion_ids" in msg:
                comp = [int(x) for x in msg["completion_ids"]]
                ids.extend([self.START_ID, role_tok, self.MSG_ID, *comp])
                if not comp or comp[-1] not in self.stop_token_ids:
                    ids.append(self.END_ID)
                continue

            body: list[int] = []
            reasoning = str(msg.get("reasoning_content", "") or "")
            content = str(msg.get("content", "") or "")
            tcalls = msg.get("tool_calls") or []
            if reasoning:
                body.extend([self.THOUGHT_OPEN, *self.encode_text(reasoning), self.THOUGHT_CLOSE])
            if content:
                body.extend(self.encode_text(content))
            for tc in tcalls:
                payload = json.dumps(
                    {"name": tc["name"], "arguments": tc.get("arguments", {})},
                    separators=(",", ":"),
                    sort_keys=True,
                )
                body.extend([self.TOOL_OPEN, *self.encode_text(payload), self.TOOL_CLOSE])
            ids.extend([self.START_ID, role_tok, self.MSG_ID, *body, self.END_ID])

        if add_generation_prompt:
            ids.extend([self.START_ID, self.ROLE_IDS["assistant"], self.MSG_ID])
        return ids

    def decode_token(self, token_id: int) -> str:
        tid = int(token_id)
        if tid in self.SPECIAL_STRINGS:
            return self.SPECIAL_STRINGS[tid]
        if self.BYTE_OFFSET <= tid < self.BYTE_OFFSET + 256:
            return bytes([tid - self.BYTE_OFFSET]).decode("utf-8", errors="replace")
        return f"<|tok_{tid}|>"

    def decode_ids(self, token_ids: Sequence[int]) -> str:
        out_parts: list[str] = []
        byte_buf = bytearray()
        for raw in token_ids:
            tid = int(raw)
            if self.BYTE_OFFSET <= tid < self.BYTE_OFFSET + 256:
                byte_buf.append(tid - self.BYTE_OFFSET)
            else:
                if byte_buf:
                    out_parts.append(byte_buf.decode("utf-8", errors="replace"))
                    byte_buf.clear()
                out_parts.append(self.decode_token(tid))
        if byte_buf:
            out_parts.append(byte_buf.decode("utf-8", errors="replace"))
        return "".join(out_parts)

    def parse_response(
        self,
        completion_ids: Sequence[int],
        prompt_ids: Sequence[int] | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> ParsedAssistantTurn:
        del prompt_ids
        return _parse_token_level_completion(self, [int(x) for x in completion_ids])


def _parse_token_level_completion(
    renderer: BaseTokenRenderer,
    comp_ids: list[int],
) -> ParsedAssistantTurn:
    """Scan token IDs strictly at special-token boundaries to extract thought spans and tool calls."""
    thought_chunks: list[list[int]] = []
    content_chunks: list[list[int]] = []
    tool_chunks: list[list[int]] = []

    mode = "content"
    cur_buf: list[int] = []

    def flush_cur() -> None:
        nonlocal cur_buf
        if not cur_buf:
            return
        if mode == "thought":
            thought_chunks.append(cur_buf)
        elif mode == "tool":
            tool_chunks.append(cur_buf)
        else:
            content_chunks.append(cur_buf)
        cur_buf = []

    stop_set = set(renderer.stop_token_ids)
    stop_reason = "max_tokens"

    for tid in comp_ids:
        if tid in stop_set:
            stop_reason = "stop"
            break
        if renderer.thought_open_id is not None and tid == renderer.thought_open_id and mode == "content":
            flush_cur()
            mode = "thought"
            continue
        if renderer.thought_close_id is not None and tid == renderer.thought_close_id and mode == "thought":
            flush_cur()
            mode = "content"
            continue
        if renderer.tool_open_id is not None and tid == renderer.tool_open_id and mode != "tool":
            flush_cur()
            mode = "tool"
            continue
        if renderer.tool_close_id is not None and tid == renderer.tool_close_id and mode == "tool":
            flush_cur()
            mode = "content"
            stop_reason = "tool_call"
            continue
        cur_buf.append(tid)

    flush_cur()

    reasoning_text = "".join(renderer.decode_ids(c) for c in thought_chunks)
    content_text = "".join(renderer.decode_ids(c) for c in content_chunks)
    calls: list[ToolCallSpec] = []
    for idx, chunk in enumerate(tool_chunks):
        spec = _parse_json_tool_payload(renderer.decode_ids(chunk), idx)
        if spec is not None:
            calls.append(spec)
    if calls:
        stop_reason = "tool_call"

    return ParsedAssistantTurn(
        content=content_text,
        reasoning_content=reasoning_text,
        tool_calls=calls,
        completion_ids=comp_ids,
        stop_reason=stop_reason,
    )


def load_offline_renderer(
    tokenizer_dir: Path | str | None,
    vocab_size: int | None = None,
) -> BaseTokenRenderer:
    """Use Prime's native format for production. Only tiny stores may use CI renderers."""
    if tokenizer_dir is None or str(tokenizer_dir) == "synthetic":
        if vocab_size not in (None, 512):
            raise ValueError("Synthetic renderer requires the tiny store")
        return SyntheticByteTokenRenderer()

    path = Path(tokenizer_dir).resolve(strict=True)
    if vocab_size == 512:
        meta = path / "synthetic_renderer.json"
        if meta.is_file():
            cfg = json.loads(meta.read_text(encoding="utf-8"))
            return SyntheticByteTokenRenderer(stop_ids=tuple(cfg.get("stop_token_ids", [1, 511])))
        return RawTokenizerHarmonyRenderer(path / "tokenizer.json" if path.is_dir() else path)

    if not (path / "tokenizer.json").is_file():
        raise FileNotFoundError(f"Missing offline tokenizer.json in {path}")
    from renderers import Intellect4RendererConfig, create_renderer
    from renderers.base import load_tokenizer

    tok = load_tokenizer(str(path))
    if vocab_size is not None and len(tok) != vocab_size:
        raise ValueError(f"Tokenizer has {len(tok)} tokens but store expects {vocab_size}")
    return PrimeRenderersAdapter(create_renderer(tok, Intellect4RendererConfig()), tok)


@dataclass
class _PreviousTurn:
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    prompt: list[int]
    completion: list[int]
    call_ids: list[str]


class PrefixContinuousStreamer:
    """Maintains strict KV prefix continuity and streams tokens live via GEN 1 per step."""

    def __init__(
        self,
        client: EngineSessionClient,
        renderer: BaseTokenRenderer,
    ) -> None:
        self.client = client
        self.renderer = renderer
        # Exact sequence of token IDs already forwarded into the engine KV cache (len == engine pos).
        self.forwarded_ids: list[int] = []
        self._previous: _PreviousTurn | None = None

    def sync_reset(self) -> None:
        self.client.reset()
        self.forwarded_ids.clear()
        self._previous = None

    def attach_loaded_kv_prefix(self, prefix_ids: Sequence[int]) -> None:
        st = self.client.stats()
        cur_pos = st.get("pos", 0)
        if cur_pos != len(prefix_ids):
            raise PrefixDivergenceError(
                f"Loaded KV pos={cur_pos} does not match recorded prefix length {len(prefix_ids)}"
            )
        self.forwarded_ids = [int(x) for x in prefix_ids]
        self._previous = None

    def compute_unforwarded_suffix(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> tuple[list[int], int, list[int]]:
        """Query STATS pos=<cur_pos>, render full_ids, verify prefix invariance, and return delta suffix."""
        st = self.client.stats()
        cur_pos = int(st.get("pos", 0))
        previous = self._previous
        if previous is not None and isinstance(self.renderer, PrimeRenderersAdapter):
            n = len(previous.messages)
            if list(messages[:n]) != previous.messages or list(tools or []) != previous.tools:
                raise PrefixDivergenceError("Conversation history or tool schemas changed after sampling")
            full_ids = self.renderer.extend(
                previous.prompt, previous.completion, messages[n:], tools, previous.call_ids
            )
        else:
            full_ids = self.renderer.render_ids(messages, tools=tools, add_generation_prompt=True)

        if cur_pos > len(full_ids):
            raise PrefixDivergenceError(
                f"Engine KV pos ({cur_pos}) exceeds rendered prompt length ({len(full_ids)})"
            )
        if self.forwarded_ids or cur_pos:
            if len(self.forwarded_ids) != cur_pos:
                raise PrefixDivergenceError(
                    f"Tracked prefix length ({len(self.forwarded_ids)}) != engine STATS pos ({cur_pos})"
                )
            if full_ids[:cur_pos] != self.forwarded_ids:
                raise PrefixDivergenceError(
                    "Rendered conversation prefix diverged from KV-committed token IDs; refusing re-tokenization drift"
                )

        delta_ids = full_ids[cur_pos:]
        if not delta_ids:
            raise ValueError("No new unforwarded tokens to evaluate in turn")
        return full_ids, cur_pos, delta_ids

    def stream_turn(
        self,
        messages: Sequence[dict[str, Any]],
        max_new_tokens: int = 128,
        tools: Sequence[dict[str, Any]] | None = None,
        on_prefill_ids: Callable[[list[int]], None] | None = None,
        on_thought_delta: Callable[[str, int], None] | None = None,
        on_content_delta: Callable[[str, int], None] | None = None,
        stop_on_tool_call: bool = True,
    ) -> tuple[ParsedAssistantTurn, StreamStepMetrics]:
        """Execute one assistant turn with strict prefix delta and live GEN 1 token-by-token streaming."""
        full_ids, cur_pos, delta_ids = self.compute_unforwarded_suffix(messages, tools=tools)

        stats_before = self.client.stats()
        # Let residency harness pre-warm exact Layer 0..n_hash_layers-1 tid2eid bricks before GEN begins.
        if on_prefill_ids is not None:
            on_prefill_ids(delta_ids)

        stop_set = set(self.renderer.stop_token_ids)
        completion_ids: list[int] = []
        in_thought = False
        in_tool = False
        native_emit = None
        if isinstance(self.renderer, PrimeRenderersAdapter):
            native_emit = self.renderer.live_decoder(on_thought_delta, on_content_delta)

        # Step 1: Prefill unforwarded delta_ids and sample first token (GEN 1 <delta_ids_csv>)
        t_p0 = time.monotonic()
        first_out = self.client.gen_step(delta_ids, max_new=1)
        prefill_s = time.monotonic() - t_p0
        # All delta_ids are now committed in the engine KV cache!
        self.forwarded_ids = list(full_ids)

        if not first_out or max_new_tokens <= 0:
            stats_after = self.client.stats()
            parsed = self.renderer.parse_response([], prompt_ids=full_ids)
            return parsed, StreamStepMetrics(
                prefill_tokens=len(delta_ids),
                generated_tokens=0,
                prefill_seconds=prefill_s,
                decode_seconds=0.0,
                stats_before=stats_before,
                stats_after=stats_after,
                cur_pos_after=int(stats_after.get("pos", len(self.forwarded_ids))),
            )

        last_tok = int(first_out[0])
        completion_ids.append(last_tok)

        def emit_live_token(tid: int) -> bool:
            """Stream token delta to thought or content callback; return True if generation must halt."""
            nonlocal in_thought, in_tool
            if tid in stop_set:
                return True
            if native_emit is not None:
                native_emit(tid)
                return False
            if self.renderer.thought_open_id is not None and tid == self.renderer.thought_open_id and not in_tool:
                in_thought = True
                return False
            if self.renderer.thought_close_id is not None and tid == self.renderer.thought_close_id and in_thought:
                in_thought = False
                return False
            if self.renderer.tool_open_id is not None and tid == self.renderer.tool_open_id:
                in_tool = True
                return False
            if self.renderer.tool_close_id is not None and tid == self.renderer.tool_close_id and in_tool:
                in_tool = False
                if stop_on_tool_call:
                    return True
                return False

            piece = self.renderer.decode_token(tid)
            if in_thought:
                if on_thought_delta is not None:
                    on_thought_delta(piece, tid)
            elif not in_tool:
                if on_content_delta is not None:
                    on_content_delta(piece, tid)
            return False

        should_stop = emit_live_token(last_tok)

        # Step 2..N: Feed last_sampled_id one step at a time (GEN 1 <last_tok>)
        t_d0 = time.monotonic()
        while not should_stop and len(completion_ids) < max_new_tokens:
            nxt = self.client.gen_step([last_tok], max_new=1)
            # last_tok was just forwarded into the engine KV cache!
            self.forwarded_ids.append(last_tok)
            if not nxt:
                break
            last_tok = int(nxt[0])
            completion_ids.append(last_tok)
            should_stop = emit_live_token(last_tok)
        decode_s = time.monotonic() - t_d0

        stats_after = self.client.stats()
        parsed_final = self.renderer.parse_response(completion_ids, prompt_ids=full_ids, tools=tools)
        if isinstance(self.renderer, PrimeRenderersAdapter):
            self._previous = _PreviousTurn(
                deepcopy([*messages, parsed_final.as_message()]), deepcopy(list(tools or [])),
                full_ids, list(completion_ids), [call.id for call in parsed_final.tool_calls],
            )
        return parsed_final, StreamStepMetrics(
            prefill_tokens=len(delta_ids),
            generated_tokens=len(completion_ids),
            prefill_seconds=prefill_s,
            decode_seconds=decode_s,
            stats_before=stats_before,
            stats_after=stats_after,
            cur_pos_after=int(stats_after.get("pos", len(self.forwarded_ids))),
        )
