"""Build lie-learn 0.0.2 with CPython 3.12 x64 on Windows from data/build.

git clone https://github.com/AMLab-Amsterdam/lie_learn.git lie_learn
git -C lie_learn checkout edf012f5f60af320175d2e6269db78b984b5bfc3
python -m pip download --no-deps -d build-tools Cython==3.0.12 ziglang==0.13.0 wheel==0.45.1
python -m pip download --no-deps -d wheels numpy==2.2.6 scipy==1.15.3
python -B ../../scripts/build_lie_windows.py
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tomllib
from zipfile import ZipFile

root = Path.cwd()
source = root / "lie_learn"
target = root / "wheels"
scratch = root / "lie-build"
lib = scratch / "lib"
stage = scratch / "stage"
dist = "lie_learn-0.0.2.dist-info"
tag = "cp312-cp312-win_amd64"
assert sysconfig.get_platform() == "win-amd64" and sys.version_info[:2] == (3, 12)
assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip() == (
    "edf012f5f60af320175d2e6269db78b984b5bfc3")
scratch.mkdir(exist_ok=True)
for directory, name in [(root / "build-tools", "Cython-3.0.12"), (root / "build-tools", "wheel-0.45.1"),
                        (root / "build-tools", "ziglang-0.13.0"), (target, "numpy-2.2.6"), (target, "scipy-1.15.3")]:
    if not (lib / (name + ".dist-info") / "METADATA").exists():
        archive, = directory.glob(name + "-*.whl")
        with ZipFile(archive) as wheel:
            wheel.extractall(lib)
sys.path.insert(0, str(lib))
os.environ.update(PYTHONPATH=str(lib), PYTHONDONTWRITEBYTECODE="1", TMP=str(scratch), TEMP=str(scratch),
                  ZIG_GLOBAL_CACHE_DIR=str(scratch / "global"), ZIG_LOCAL_CACHE_DIR=str(scratch / "local"))
from wheel.wheelfile import WheelFile
import numpy as np

def compile_module(pyx):
    relative = pyx.relative_to(source)
    dest = stage / relative.with_suffix(sysconfig.get_config_var("EXT_SUFFIX"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    staged = scratch / "src" / relative
    staged.parent.mkdir(parents=True, exist_ok=True)
    text = pyx.read_text(encoding="utf-8")
    # Compatibility fixes for NumPy 2 and Python 3.12 on the staged copy only.
    text = text.replace("INT_TYPE = np.int\n", "INT_TYPE = np.int64\n")
    text = text.replace("import collections\n", "import collections.abc\n")
    text = text.replace("collections.Iterable", "collections.abc.Iterable")
    staged.write_text(text, encoding="utf-8")
    c = staged.with_suffix(".c")
    print("Compiling", relative, flush=True)
    subprocess.run([sys.executable, "-B", "-m", "cython", "-2", "-o", c, staged], check=True, cwd=scratch)
    binary = scratch / (pyx.stem + ".pyd")
    subprocess.run([lib / "ziglang" / "zig.exe", "cc", "-target", "x86_64-windows-gnu", "-shared", "-O1", "-g0",
                    "-DNDEBUG", "-I", sysconfig.get_path("include"), "-I", np.get_include(),
                    c, Path(sys.base_prefix) / "libs" / "python312.lib", "-o", binary], check=True, cwd=scratch)
    shutil.copyfile(binary, dest)

project = tomllib.loads((source / "pyproject.toml").read_text(encoding="utf-8"))["project"]
package = source / "lie_learn"
for pyx in sorted(package.rglob("*.pyx")):
    compile_module(pyx)
for f in package.rglob("*"):
    if f.suffix in {".py", ".npy"} and not f.name.startswith("test_"):
        dest = stage / f.relative_to(source)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if f.name == "broadcasting.py":
            code = f.read_text(encoding="utf-8").replace("numpy.lib.index_tricks", "numpy.lib.stride_tricks")
            dest.write_text(code, encoding="utf-8")
        elif f.name == "SO3FFT_Naive.py":
            code = f.read_text(encoding="utf-8").replace("dtype=np.int)", "dtype=np.int64)")
            dest.write_text(code, encoding="utf-8")
        else:
            shutil.copyfile(f, dest)
metadata = ["Metadata-Version: 2.1", "Name: lie-learn", "Version: 0.0.2", "Summary: " + project["description"],
            "License: MIT", "Requires-Python: " + project["requires-python"]]
metadata += ["Requires-Dist: " + dep for dep in project["dependencies"]]
filename = "lie_learn-0.0.2-" + tag + ".whl"
with WheelFile(scratch / filename, "w") as wheel:
    for f in sorted(stage.rglob("*")):
        if f.suffix in {".py", ".pyd", ".npy"}:
            wheel.write(f, f.relative_to(stage).as_posix())
    wheel.write(source / "LICENSE", dist + "/LICENSE")
    wheel.writestr(dist + "/METADATA", "\n".join(metadata) + "\n\n")
    wheel.writestr(dist + "/WHEEL", f"Wheel-Version: 1.0\nGenerator: Cython-Zig\nRoot-Is-Purelib: false\nTag: {tag}\n")
sys.path.insert(0, str(stage))
from lie_learn.groups import SO3
from lie_learn.spaces import spherical_quadrature
from lie_learn.representations.SO3.pinchon_hoggan import pinchon_hoggan
from lie_learn.representations.SO3.irrep_bases import change_of_basis_matrix
np.testing.assert_allclose(SO3.compose(np.eye(3), np.eye(3)), np.eye(3))
assert change_of_basis_matrix(1).shape == (3, 3)
shutil.copyfile(scratch / filename, target / filename)
print("Verified", target / filename)
