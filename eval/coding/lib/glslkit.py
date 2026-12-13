"""Test helper for GLSL tasks: compiles a fragment shader (glslangValidator when on PATH, then the GL driver) and
renders it offscreen at 64 x 64 with Mesa llvmpipe over EGL surfaceless. test(name)(fn) queues a test, run() runs
them. CE_TESTS_ONLY / CE_TEST_REPORT as in the other helpers."""
import ctypes as C
import os
import shutil
import subprocess
import sys
import traceback

os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", "/usr/share/glvnd/egl_vendor.d/50_mesa.json")
os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
SIZE = 64
VERTEX = """#version 330 core
void main() {
    vec2 p = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
    gl_Position = vec4(p, 0.0, 1.0);
}
"""
_tests = []


def test(name):
    def add(fn):
        _tests.append((name, fn))
        return fn
    return add


class GL:
    def __init__(self):
        egl = C.CDLL("libEGL.so.1")
        egl.eglGetProcAddress.restype = C.c_void_p
        egl.eglGetProcAddress.argtypes = [C.c_char_p]
        self.egl = egl
        get_display = self.fn("eglGetPlatformDisplayEXT", C.c_void_p, C.c_uint, C.c_void_p, C.c_void_p)
        dpy = get_display(0x31DD, None, None)  # EGL_PLATFORM_SURFACELESS_MESA
        egl.eglInitialize.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p]
        if not dpy or not egl.eglInitialize(dpy, None, None):
            raise RuntimeError("EGL surfaceless display not available")
        egl.eglBindAPI(0x30A2)  # EGL_OPENGL_API
        egl.eglCreateContext.restype = C.c_void_p
        egl.eglCreateContext.argtypes = [C.c_void_p] * 4
        attrs = (C.c_int * 7)(0x3098, 4, 0x30FB, 5, 0x30FD, 1, 0x3038)  # 4.5 core
        ctx = egl.eglCreateContext(dpy, None, None, attrs)
        egl.eglMakeCurrent.argtypes = [C.c_void_p] * 4
        if not ctx or not egl.eglMakeCurrent(dpy, None, None, ctx):
            raise RuntimeError("cannot make an OpenGL 4.5 core context current")
        u, i, p = C.c_uint, C.c_int, C.c_void_p
        for name, res, *args in [
            ("glGetString", C.c_char_p, u), ("glCreateShader", u, u), ("glShaderSource", None, u, i, p, p),
            ("glCompileShader", None, u), ("glGetShaderiv", None, u, u, p), ("glGetShaderInfoLog", None, u, i, p, p),
            ("glCreateProgram", u), ("glAttachShader", None, u, u), ("glLinkProgram", None, u),
            ("glGetProgramiv", None, u, u, p), ("glGetProgramInfoLog", None, u, i, p, p), ("glUseProgram", None, u),
            ("glGetUniformLocation", i, u, C.c_char_p), ("glUniform1i", None, i, i),
            ("glUniform1f", None, i, C.c_float), ("glUniform2f", None, i, C.c_float, C.c_float),
            ("glUniform3f", None, i, C.c_float, C.c_float, C.c_float),
            ("glUniform4f", None, i, C.c_float, C.c_float, C.c_float, C.c_float),
            ("glGenFramebuffers", None, i, p), ("glBindFramebuffer", None, u, u), ("glGenRenderbuffers", None, i, p),
            ("glBindRenderbuffer", None, u, u), ("glRenderbufferStorage", None, u, u, i, i),
            ("glFramebufferRenderbuffer", None, u, u, u, u), ("glCheckFramebufferStatus", u, u),
            ("glGenVertexArrays", None, i, p), ("glBindVertexArray", None, u), ("glViewport", None, i, i, i, i),
            ("glDrawArrays", None, u, i, i), ("glReadPixels", None, i, i, i, i, u, u, p), ("glFinish", None),
            ("glClearColor", None, C.c_float, C.c_float, C.c_float, C.c_float), ("glClear", None, u),
            ("glPixelStorei", None, u, i)]:
            setattr(self, name, self.fn(name, res, *args))
        ids = (C.c_uint * 1)()
        self.glGenFramebuffers(1, ids)
        self.glBindFramebuffer(0x8D40, ids[0])
        rb = (C.c_uint * 1)()
        self.glGenRenderbuffers(1, rb)
        self.glBindRenderbuffer(0x8D41, rb[0])
        self.glRenderbufferStorage(0x8D41, 0x8058, SIZE, SIZE)  # RGBA8
        self.glFramebufferRenderbuffer(0x8D40, 0x8CE0, 0x8D41, rb[0])
        if self.glCheckFramebufferStatus(0x8D40) != 0x8CD5:
            raise RuntimeError("framebuffer incomplete")
        vao = (C.c_uint * 1)()
        self.glGenVertexArrays(1, vao)
        self.glBindVertexArray(vao[0])
        self.glViewport(0, 0, SIZE, SIZE)
        self.glPixelStorei(0x0D05, 1)  # GL_PACK_ALIGNMENT

    def fn(self, name, res, *args):
        addr = self.egl.eglGetProcAddress(name.encode())
        if not addr:
            raise RuntimeError(f"no {name}")
        return C.CFUNCTYPE(res, *args)(addr)

    def compile(self, kind, src):
        sh = self.glCreateShader(kind)
        buf = C.c_char_p(src.encode())
        self.glShaderSource(sh, 1, C.byref(buf), None)
        self.glCompileShader(sh)
        ok = C.c_int()
        self.glGetShaderiv(sh, 0x8B81, C.byref(ok))
        if not ok.value:
            log = C.create_string_buffer(8192)
            self.glGetShaderInfoLog(sh, 8192, None, log)
            raise CompileError(log.value.decode(errors="replace").strip())
        return sh

    def program(self, frag_src):
        prog = self.glCreateProgram()
        self.glAttachShader(prog, self.compile(0x8B31, VERTEX))
        self.glAttachShader(prog, self.compile(0x8B30, frag_src))
        self.glLinkProgram(prog)
        ok = C.c_int()
        self.glGetProgramiv(prog, 0x8B82, C.byref(ok))
        if not ok.value:
            log = C.create_string_buffer(8192)
            self.glGetProgramInfoLog(prog, 8192, None, log)
            raise CompileError("link: " + log.value.decode(errors="replace").strip())
        return prog


class CompileError(Exception):
    pass


class Shader:
    """The task's fragment shader. render(**uniforms) returns a 64 x 64 image; img[x, y] is the (r, g, b, a) byte
    tuple of the pixel whose gl_FragCoord.xy is (x + 0.5, y + 0.5)."""

    def __init__(self, path):
        self.path = path
        self.error = None
        src = open(path).read()
        if shutil.which("glslangValidator"):
            proc = subprocess.run(["glslangValidator", path], capture_output=True, text=True)
            if proc.returncode != 0:
                self.error = "glslangValidator:\n" + (proc.stdout + proc.stderr).strip()
                return
        self.gl = GL()
        try:
            self.prog = self.gl.program(src)
        except CompileError as e:
            self.error = f"GL compile ({self.gl.glGetString(0x1F01).decode()}):\n{e}"

    def render(self, **uniforms):
        if self.error:
            raise AssertionError("shader does not compile")
        gl = self.gl
        gl.glUseProgram(self.prog)
        gl.glClearColor(0, 0, 0, 0)
        gl.glClear(0x4000)
        for name, value in {"uResolution": (float(SIZE), float(SIZE)), **uniforms}.items():
            loc = gl.glGetUniformLocation(self.prog, name.encode())
            if loc < 0:
                continue  # optimised out or not declared: the shader does not read it
            if isinstance(value, bool) or isinstance(value, int):
                gl.glUniform1i(loc, int(value))
            elif isinstance(value, float):
                gl.glUniform1f(loc, value)
            else:
                getattr(gl, f"glUniform{len(value)}f")(loc, *map(float, value))
        gl.glDrawArrays(0x0004, 0, 3)
        gl.glFinish()
        buf = (C.c_ubyte * (SIZE * SIZE * 4))()
        gl.glReadPixels(0, 0, SIZE, SIZE, 0x1908, 0x1401, buf)
        data = bytes(buf)
        return {(x, y): tuple(data[(y * SIZE + x) * 4:(y * SIZE + x) * 4 + 4]) for y in range(SIZE) for x in range(SIZE)}


def near(got, want, tol=2, what=""):
    """got, want: byte tuples (want may hold None for channels not checked)."""
    bad = [i for i, w in enumerate(want) if w is not None and abs(got[i] - w) > tol]
    if bad:
        raise AssertionError(f"{what}expected {tuple(want)} (+-{tol}), got {got}")


def run(shader=None):
    only = None
    if os.environ.get("CE_TESTS_ONLY"):
        with open(os.environ["CE_TESTS_ONLY"]) as f:
            only = set(f.read().splitlines())
    tests = [(n, fn) for n, fn in _tests if only is None or n in only]
    if shader is not None and shader.error:
        print(shader.error[-2000:])
    failed = 0
    report = open(os.environ["CE_TEST_REPORT"], "a") if os.environ.get("CE_TEST_REPORT") else None
    for name, fn in tests:
        try:
            fn()
            ok = True
        except Exception as e:
            ok = False
            failed += 1
            msg = str(e) if isinstance(e, AssertionError) else "\n  ".join(traceback.format_exc().strip().splitlines()[-3:])
            print(f"FAIL {name}: {msg}")
        if report:
            report.write(f"{'PASS' if ok else 'FAIL'}\t{name}\t0\n")
            report.flush()
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
