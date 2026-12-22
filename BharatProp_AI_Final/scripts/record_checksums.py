import hashlib
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def compute_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def main():
    targets = ["models", "data", "results"]
    checksums = {}
    
    for t in targets:
        dir_path = PROJECT_ROOT / t
        if not dir_path.exists():
            continue
        for p in dir_path.rglob("*"):
            if p.is_file():
                rel_path = str(p.relative_to(PROJECT_ROOT)).replace("\\", "/")
                csum = compute_sha256(p)
                checksums[rel_path] = {
                    "size_bytes": p.stat().st_size,
                    "sha256": csum
                }
                
    out_file = PROJECT_ROOT / "phase0_checksums.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(checksums, f, indent=2)
        
    print(f"Recorded checksums for {len(checksums)} files -> {out_file}")

if __name__ == "__main__":
    main()
