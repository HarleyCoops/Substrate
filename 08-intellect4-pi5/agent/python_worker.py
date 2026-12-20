"""Persistent Python tool worker. Run only as a child of the local agent.

Linux seccomp blocks new sockets, io_uring and process creation in this worker.
This is not a filesystem sandbox. Run as a dedicated unprivileged user.
"""
import ast
import contextlib
import ctypes
import errno
import io
import json
import math
import os
from pathlib import Path
import resource
import sys


def restrict_worker() -> None:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 512 << 20))
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    lib.seccomp_release.restype = None
    ctx = lib.seccomp_init(0x7FFF0000)  # SCMP_ACT_ALLOW
    if not ctx:
        raise RuntimeError("Cannot create seccomp context")
    try:
        denied = 0x00050000 | errno.EPERM  # SCMP_ACT_ERRNO
        for name in (b"socket", b"socketpair", b"io_uring_setup", b"ptrace", b"process_vm_writev",
                     b"clone", b"clone3", b"execve", b"execveat"):
            nr = lib.seccomp_syscall_resolve_name(name)
            if nr < 0 or lib.seccomp_rule_add(ctx, denied, nr, 0) != 0:
                raise RuntimeError(f"Could not restrict {name!r}")
        # AArch64 has no separate fork or vfork syscalls.
        for name in (b"fork", b"vfork"):
            nr = lib.seccomp_syscall_resolve_name(name)
            if nr >= 0 and lib.seccomp_rule_add(ctx, denied, nr, 0) != 0:
                raise RuntimeError(f"Could not restrict {name!r}")
        if lib.seccomp_load(ctx) != 0:
            raise RuntimeError("Could not install seccomp filter")
    finally:
        lib.seccomp_release(ctx)


def evaluate(code, namespace):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        tree = ast.parse(code, mode="exec")
        last = tree.body.pop().value if tree.body and isinstance(tree.body[-1], ast.Expr) else None
        exec(compile(tree, "<rlm>", "exec"), namespace)
        value = eval(compile(ast.Expression(last), "<rlm>", "eval"), namespace) if last else None
        result = repr(value) if value is not None else ""
    return dict(ok=True, stdout=out.getvalue()[:8192], stderr=err.getvalue()[:8192], result=result[:8192])


def main():
    restrict_worker()
    namespace = {"ROOT": Path.cwd(), "Path": Path, "json": json, "math": math, "__name__": "__main__"}
    # Keep ordinary input(), print() and writes to fd 1 off the control pipes.
    requests = os.fdopen(os.dup(0), encoding="utf-8")
    responses = os.fdopen(os.dup(1), "w", encoding="utf-8")
    with open(os.devnull, "r+") as null:
        os.dup2(null.fileno(), 0)
        os.dup2(null.fileno(), 1)
    for line in requests:
        try:
            payload = evaluate(json.loads(line), namespace)
        except Exception as exc:
            payload = dict(ok=False, error=f"{type(exc).__name__}: {exc}"[:8192])
        print(json.dumps(payload), file=responses, flush=True)


if __name__ == "__main__":
    main()
