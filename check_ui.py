"""Optional offline check using an already installed Babel CLI and Node."""
from pathlib import Path
import subprocess
import tempfile

with tempfile.TemporaryDirectory(dir=".") as folder:
    for name in ("motion", "sanitize", "check"):
        result = subprocess.run(
            ["babeljs", f"ui/{name}.ts", "--no-babelrc", "--presets", "@babel/preset-typescript"],
            check=True, text=True, capture_output=True,
        )
        code = result.stdout.replace(".ts'", ".mjs'").replace('.ts"', '.mjs"')
        (Path(folder) / (name + ".mjs")).write_text(code)
    subprocess.run(["node", str(Path(folder) / "check.mjs")], check=True)
