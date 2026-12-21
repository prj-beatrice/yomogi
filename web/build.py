"""Build the browser demo using model metadata and licenses from yomogi-models."""

import json
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

root = Path(__file__).resolve().parents[1]
if len(sys.argv) != 2:
    sys.exit("Usage: python web/build.py /path/to/yomogi-models")
compiler = shutil.which("em++")
if not compiler:
    sys.exit("em++ not found. Activate the Emscripten SDK first.")
sdk = Path(compiler).resolve().parent

models = Path(sys.argv[1]).resolve()
spec = runpy.run_path(str(root / "src/yomogi/_models.py"))


def build(site: Path) -> None:
    site.mkdir()
    manifest = {}
    licenses = {
        "Yomogi": root / "LICENSE",
        "CTRE": root / "third_party/licenses/ctre.txt",
        "Emscripten": sdk / "LICENSE",
        "musl": sdk / "system/lib/libc/musl/COPYRIGHT",
        "libc++": sdk / "system/lib/libcxx/LICENSE.TXT",
        "libc++abi": sdk / "system/lib/libcxxabi/LICENSE.TXT",
        "compiler-rt": sdk / "system/lib/compiler-rt/LICENSE.TXT",
    }
    for version, (size, digest) in spec["_MODELS"].items():
        source = models / version
        model_path = f"{version}/model.yomogi.gz"
        # The Git blob is the LFS pointer, even if the model is checked out.
        pointer = subprocess.check_output(
            ["git", "show", f"HEAD:{model_path}"], cwd=models, text=True
        )
        metadata = dict(line.split(" ", 1) for line in pointer.splitlines())
        manifest[version] = {
            "url": f"{spec['_BASE_URL']}/{model_path}",
            "size": size,
            "hash": digest,
            "mb": round(int(metadata["size"]) / 1_000_000),
        }
        target = site / version
        target.mkdir()
        for name in ("LICENSE", "README.md"):
            shutil.copyfile(source / name, target / name)
        shutil.copytree(source / "licenses", target / "licenses")

        licenses[f"Yomogi {version}"] = source / "LICENSE"
        for path in sorted((source / "licenses").glob("*.txt")):
            licenses[f"Yomogi {version} / {path.name}"] = path

    (site / "models.js").write_text(
        f"export const defaultVersion = {json.dumps(spec['DEFAULT'])};\n"
        f"export default {json.dumps(manifest)};\n",
        encoding="utf-8",
    )
    for name in ("index.html", "app.js", "style.css", "worker.js"):
        shutil.copyfile(root / "web" / name, site / name)

    with (site / "licenses.txt").open("w", encoding="utf-8") as out:
        for label, path in licenses.items():
            print(
                f"--- {label} ---",
                path.read_text(encoding="utf-8"),
                sep="\n\n",
                file=out,
            )

    build_wasm(site / "yomogi.mjs", "-mrelaxed-simd")
    build_wasm(site / "yomogi-simd.mjs")


def build_wasm(target: Path, *flags: str) -> None:
    subprocess.run(
        [
            compiler,
            "-std=c++20",
            "-O3",
            "-msimd128",
            *flags,
            "-mavx2",
            "-DYOMOGI_BACKEND=avx2",
            "-DYOMOGI_AVX2",
            "-include",
            "web/simd.h",
            "-Ithird_party",
            "-fbracket-depth=1024",
            "-fwasm-exceptions",
            "-lembind",
            "-sMODULARIZE",
            "-sALLOW_MEMORY_GROWTH",
            "-sSTACK_SIZE=1048576",
            "-sFILESYSTEM=0",
            "-sENVIRONMENT=worker",
            "web/bindings.cpp",
            "cpp/engine.cpp",
            "cpp/numeric/patterns.cpp",
            "-o",
            str(target),
        ],
        cwd=root,
        check=True,
    )


# Do not mix old and new assets if the build fails.
output = root / "build/site"
output.parent.mkdir(exist_ok=True)
with TemporaryDirectory(dir=output.parent) as tmp:
    staged = Path(tmp) / "site"
    previous = Path(tmp) / "previous"
    build(staged)
    if output.exists():
        output.rename(previous)
    try:
        staged.rename(output)
    except OSError:
        if previous.exists():
            previous.rename(output)
        raise
