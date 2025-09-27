# tools/make_ndsm_stats.py
import os, glob, torch
import numpy as np
import rasterio as rio

def main(data_dir):
    ndsm_dir = os.path.join(data_dir, "ndsm")
    paths = glob.glob(os.path.join(ndsm_dir, "*_AGL.tif"))
    if not paths:
        raise FileNotFoundError(f"Keine Dateien wie *_AGL.tif in {ndsm_dir} gefunden.")

    vals = []
    for p in paths:
        with rio.open(p) as src:
            a = src.read(1).astype(np.float32)
        a = a[np.isfinite(a)]
        if a.size:
            vals.append(a.max())

    h_max = float(np.max(vals)) if vals else 309.0
    payload = (0.0, 0.0, 0.0, h_max, 0.0)  # Index 3 = h_max wird vom Modell gelesen
    out_path = os.path.join(data_dir, "ndsm_stats.pickle")
    torch.save(payload, out_path)
    print("h_max =", h_max, "->", out_path)

if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("Usage: python tools/make_ndsm_stats.py <data_dir>")
        raise SystemExit(1)
    main(sys.argv[1])
