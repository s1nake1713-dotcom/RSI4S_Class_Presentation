"""Run model-written numerical functions only in a fresh Linux bubblewrap sandbox.

Requires x86-64 glibc, bubblewrap, user namespaces, libseccomp and the course
Python environment. No host execution fallback. Treat all returned data,
including diagnostics and analysis text, as untrusted model output.
"""

import ctypes
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import sysconfig

import numpy as np


class SandboxError(RuntimeError):
    """Short diagnostic suitable for a model's next revision."""


_MAX_OUTPUT = 256 * 1024
_MAX_INPUT = 64 * 1024 * 1024

# This constant is the only Python program in the argument vector. Model source
# and float64 matrices enter via stdin. Install the filter before reading them.
_GUEST = r"""
import ctypes as c, errno, json, os, resource as r, sys

for limit, n in [(r.RLIMIT_AS, 2 << 30), (r.RLIMIT_CPU, int(sys.argv[1])),
                 (r.RLIMIT_FSIZE, int(sys.argv[2])), (r.RLIMIT_NOFILE, 64),
                 (r.RLIMIT_NPROC, 0), (r.RLIMIT_CORE, 0)]:
    r.setrlimit(limit, (n, n))

lib = c.CDLL("libseccomp.so.2")
lib.seccomp_init.restype = c.c_void_p
ctx = c.c_void_p(lib.seccomp_init(0x00050000 | errno.EPERM))
if not ctx:
    sys.exit(70)
# No clone, exec, signals to other processes, sockets or namespace changes.
for name in (b"read write readv writev pread64 close lseek fstat stat lstat newfstatat statx "
             b"openat getdents64 readlink readlinkat access faccessat getcwd fcntl "
             b"mmap munmap mprotect mremap madvise brk futex sched_yield "
             b"clock_gettime clock_nanosleep nanosleep gettimeofday getrandom "
             b"getuid geteuid getgid getegid getpid gettid getppid sched_getaffinity "
             b"rt_sigaction rt_sigprocmask rt_sigreturn sigaltstack uname "
             b"getrusage times sysinfo exit exit_group").split():
    nr = lib.seccomp_syscall_resolve_name(name)
    if nr < 0 or lib.seccomp_rule_add(ctx, 0x7fff0000, nr, 0):
        sys.exit(70)
if lib.seccomp_load(ctx):
    sys.exit(70)
lib.seccomp_release(ctx)

sys.stdout = sys.stderr
sys.path.append("/packages")
import numpy as np

def convert(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    raise TypeError("return a JSON value")

try:
    op, code, shapes = json.loads(sys.stdin.buffer.readline())
    args = [np.frombuffer(sys.stdin.buffer.read(8 * int(np.prod(s))), dtype=np.float64)
            .reshape(s) for s in shapes]
    scope = {"np": np, "__name__": "model"}
    exec(compile(code, "<model>", "exec"), scope)
    if not callable(scope.get(op)):
        raise ValueError("define " + op)
    value = scope[op](*args)
    if op == "predict":
        value = np.asarray(value)
        if value.shape != (len(args[-1]),) or value.dtype.kind not in "iuf":
            raise ValueError("predict must return one number per row, shape (%d,)" % len(args[-1]))
        value = value.astype(float).tolist()
    raw = json.dumps({"value": value}, default=convert, allow_nan=False,
                     ensure_ascii=False, separators=(",", ":")).encode()
    if len(raw) > int(sys.argv[2]):
        raise ValueError("result too large")
except BaseException as e:
    tb, line = e.__traceback__, getattr(e, "lineno", None)
    while tb:
        if tb.tb_frame.f_code.co_filename == "<model>":
            line = tb.tb_lineno
        tb = tb.tb_next
    msg = ("line %s: " % line if line else "") + type(e).__name__ + ": " + str(e)[:320]
    raw = json.dumps({"error": msg}).encode()
os.write(1, raw)
os._exit(0)
"""


def _command(seconds, cap):
    if sys.platform != "linux" or os.uname().machine != "x86_64":
        raise SandboxError("requires Linux x86-64 with bubblewrap and libseccomp")

    cmd = ["/usr/bin/bwrap", "--unshare-user", "--unshare-net", "--unshare-pid",
           "--unshare-ipc", "--unshare-uts", "--hostname", "sandbox", "--new-session",
           "--die-with-parent", "--as-pid-1", "--cap-drop", "ALL", "--chdir", "/"]

    def bind(src, dst):
        cmd.extend(("--ro-bind", str(src), dst))

    std = Path(sysconfig.get_path("stdlib"))
    packages = Path(sysconfig.get_path("purelib"))
    bind(Path(sys.executable).resolve(), "/runtime/bin/python")
    # Never mount a whole host Python prefix or its unrelated site-packages.
    for src in std.iterdir():
        if src.stem in sys.stdlib_module_names or src.name in ("lib-dynload", "_sysconfigdata__linux_x86_64-linux-gnu.py"):
            bind(src, f"/runtime/lib/{std.name}/{src.name}")
    for name in ("numpy", "scipy", "sklearn", "joblib", "threadpoolctl.py",
                 "numpy.libs", "scipy.libs", "scikit_learn.libs"):
        if (packages / name).exists():
            bind(packages / name, "/packages/" + name)

    system = Path("/lib/x86_64-linux-gnu")
    bind(system / "ld-linux-x86-64.so.2", "/lib64/ld-linux-x86-64.so.2")
    for name in ("libc.so.6 libpthread.so.0 libdl.so.2 libutil.so.1 libm.so.6 librt.so.1 "
                 "libseccomp.so.2 libffi.so.8 libz.so.1 libbz2.so.1.0 liblzma.so.5 "
                 "libssl.so.3 libcrypto.so.3 libuuid.so.1 libgcc_s.so.1 libstdc++.so.6 "
                 f"lib{std.name}.so.1.0").split():
        src = std.parent / name
        if not src.is_file():
            src = system / name
        if src.is_file():
            bind(src, "/runtime/lib/" + name)

    cmd.extend(("--remount-ro", "/", "--", "/runtime/bin/python", "-I", "-S", "-B",
                "-c", _GUEST, str(math.ceil(seconds)), str(cap)))
    return cmd


def _invoke(data, seconds, cap):
    cmd = _command(seconds, cap)
    env = dict(LD_LIBRARY_PATH="/runtime/lib", LANG="C.UTF-8", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", OMP_THREAD_LIMIT="1",
               JOBLIB_MULTIPROCESSING="0")
    # A capped anonymous file avoids buffering unbounded output or writing to disk.
    create = getattr(ctypes.CDLL(None), "memfd_create", None)
    if create is None or (fd := create(b"response", 1)) < 0:
        raise SandboxError("anonymous output file unavailable")
    with os.fdopen(fd, "w+b") as out:
        proc = subprocess.run(cmd, input=data, stdout=out, stderr=subprocess.DEVNULL,
                              env=env, timeout=seconds, close_fds=True)
        raw = os.pread(out.fileno(), cap + 1, 0)
    if proc.returncode or not raw or len(raw) > cap:
        raise SandboxError("sandbox unavailable or worker stopped by resource limit")
    return raw


def _run(op, code, arrays, timeout):
    try:
        if not isinstance(code, str) or len(code) > 65536 or not 0 < timeout <= 300:
            raise SandboxError("invalid source or timeout")
        matrices = [np.asarray(a, dtype=np.float64) for a in arrays]
        X, y = matrices[:2]
        if X.ndim != 2 or y.shape != (len(X),):
            raise SandboxError("expected X[n,d], y[n]")
        if op == "predict":
            Q = matrices[2]
            if Q.ndim != 2 or Q.shape[1] != X.shape[1]:
                raise SandboxError("expected Q[m,d]")
        if sum(a.nbytes for a in matrices) > _MAX_INPUT:
            raise SandboxError("input too large")
        header = json.dumps([op, code, [a.shape for a in matrices]]).encode() + b"\n"
        data = header + b"".join(a.tobytes() for a in matrices)
        raw = _invoke(data, timeout, _MAX_OUTPUT if op == "predict" else 8192)
        result = json.loads(raw.decode("utf-8"))
        if type(result) is not dict:
            raise ValueError
        if isinstance(result.get("error"), str):
            msg = " ".join(result["error"].split())
            msg = re.sub(r"(?:[A-Za-z]:)?[/\\][^\s'\"<>]+", "<path>", msg)
            raise SandboxError(msg[:320])
        value = result["value"]
        # Validate even if the guest bypassed its own serializer.
        json.dumps(value, allow_nan=False, ensure_ascii=False).encode("utf-8")
        if op == "analyze":
            return value
        if (type(value) is not list or len(value) != len(Q)
                or any(type(v) not in (int, float) for v in value)):
            raise SandboxError("expected one number per query row")
        values = np.asarray(value, dtype=np.float64)
        if not np.isfinite(values).all():
            raise SandboxError("predictions must be finite")
        return values
    except subprocess.TimeoutExpired:
        raise SandboxError("sandbox timeout") from None
    except OSError:
        raise SandboxError("sandbox unavailable") from None
    except (TypeError, ValueError, OverflowError, KeyError, RecursionError):
        raise SandboxError("invalid input or non-finite/malformed JSON response") from None


def predict(code: str, X: np.ndarray, y: np.ndarray, Q: np.ndarray, timeout=25) -> np.ndarray:
    return _run("predict", code, (X, y, Q), timeout)


def analyze(code: str, X: np.ndarray, y: np.ndarray, timeout=15):
    return _run("analyze", code, (X, y), timeout)
