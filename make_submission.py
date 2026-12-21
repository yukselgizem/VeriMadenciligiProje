"""Teslim ZIP'ini oluşturur: dist/VeriMadenciligi_Proje.zip (+ SHA-256 listesi).

Dahil: kaynak kod, testler, demo.py + demo_data, results (önceden hesaplanmış sonuçlar),
report (LaTeX + şekiller + varsa PDF), presentation, README, requirements.
Hariç: .git, .cache*, __pycache__, results_smoke, demo_out, dist, IEEEtran şablon dosyaları.
Yüklemeden sonra ZIP'in değiştirilmemiş kopyasını saklayın; demo bu ZIP'ten çıkarılmalıdır.
"""
import hashlib
import os
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "dist", "VeriMadenciligi_Proje.zip")
INCLUDE = ["src", "tests", "demo_data", "results", "report", "presentation",
           "demo_out_finetune"]  # önceden koşulmuş tam demo (ince ayar dahil, CPU'da ~44 dk)
FILES = ["demo.py", "make_submission.py", "README.md", "DETAYLI_REHBER.md", "requirements.txt",
         "CLAUDE.md", ".gitignore"]
SKIP_DIRS = {"__pycache__", ".pytest_cache", ".cache", ".cache_smoke", "results_smoke",
             "demo_out", "dist", ".git"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect():
    paths = [f for f in FILES if os.path.exists(os.path.join(ROOT, f))]
    for d in INCLUDE:
        for dp, dn, fn in os.walk(os.path.join(ROOT, d)):
            dn[:] = [x for x in dn if x not in SKIP_DIRS]
            for f in fn:
                if f.endswith((".pyc", ".aux", ".log", ".out")):
                    continue
                paths.append(os.path.relpath(os.path.join(dp, f), ROOT))
    return sorted(set(paths))


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    paths = collect()
    manifest = "\n".join(f"{sha256(os.path.join(ROOT, p))}  {p.replace(os.sep, '/')}"
                         for p in paths) + "\n"
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            z.write(os.path.join(ROOT, p), p.replace(os.sep, "/"))
        z.writestr("MANIFEST.sha256", manifest)
    size = os.path.getsize(OUT) / 1e6
    print(f"{len(paths)} dosya, {size:.1f} MB -> {OUT}")
    print(f"ZIP SHA-256: {sha256(OUT)}")


if __name__ == "__main__":
    main()
