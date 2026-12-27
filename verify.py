"""Verify the pinned file set and count provenance records."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
manifest = root / "RELEASE-MANIFEST.json"
info = json.loads(manifest.read_text())
files = [p for p in root.rglob("*") if p.relative_to(root).parts[0] != ".git"]
if any(p.is_symlink() for p in files):
    raise SystemExit("Unexpected symbolic link")
actual = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
          for p in files if p.is_file() and p != manifest}
if actual != info["sha256"]:
    raise SystemExit("Payload changed since review")
origins = json.loads((root / "PROVENANCE.json").read_text())
for source in origins:
    value = actual[source["destination"]]
    if source["change"] == "unchanged" and value != source["original_sha256"]:
        raise SystemExit("Unrecorded source change")
recovery = json.loads((root / "RECOVERY.json").read_text())
for row in recovery:
    if row["destination"] not in actual or len(bytes.fromhex(row["original_sha256"])) != 32:
        raise SystemExit("Invalid recovery reference")
print(f"Checked {len(recovery)} recovery references")
print(f"Verified {len(actual)} payloads and {len(origins)} historical paths")
