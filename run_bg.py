import subprocess, sys
out = sys.argv[1]
with open(out, "w", encoding="utf-8") as fh:
    p = subprocess.run(sys.argv[2:], stdout=fh, stderr=subprocess.STDOUT)
    fh.write(f"\nEXIT_CODE={p.returncode}\n")
