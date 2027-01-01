#!/usr/bin/env python3
"""Segunda extracción de Cachitos 2026: un fotograma por segundo.

Lee las franjas de ~/proyecto_cachitos/video/2026_1fps_jpg (1400x170 píxeles,
el número del fichero es el segundo del programa) y escribe un csv con un
rótulo por fila. Uso: rotulos_1fps.py SALIDA.csv [primer_segundo ultimo_segundo]
"""
import csv, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image

DIR = Path.home() / "proyecto_cachitos/video/2026_1fps_jpg"
TEXTO = slice(30, 156)          # filas donde va el texto
BLANCO = 190                    # las letras son casi blancas


def lee(f):
    im = np.asarray(Image.open(f).convert("RGB")).astype(np.int16)
    # línea rosa: rojo y azul muy por encima del verde, de lado a lado
    banda = im[8:24, 40:1360]
    rosa = np.minimum(banda[..., 0], banda[..., 2]) - banda[..., 1]
    brillo = np.maximum(banda[..., 0], banda[..., 2])
    linea = ((rosa > 40) & (brillo > 150)).any(axis=0).mean()
    gris = im[TEXTO].min(axis=2).astype(np.uint8)   # blanco = los tres canales altos
    return linea, gris


def ocr(args):
    img, ruta = args
    Image.fromarray(img).save(ruta)
    r = subprocess.run(["tesseract", ruta, "-", "-l", "spa", "--psm", "6"],
                       capture_output=True, text=True, env={**os.environ, "OMP_THREAD_LIMIT": "1"})
    return " / ".join(l.strip() for l in r.stdout.splitlines() if l.strip())


def main():
    salida = Path(sys.argv[1])
    a, b = (int(x) for x in sys.argv[2:4]) if len(sys.argv) > 3 else (0, 10**9)
    fich = [f for f in sorted(DIR.glob("*.jpg")) if a <= int(f.stem) <= b]
    grupos, lineas = [], []
    with ThreadPoolExecutor(3) as ex:
        for f, (linea, gris) in zip(fich, ex.map(lee, fich)):
            lineas.append(linea)
            masc = gris > BLANCO
            if linea < 0.8 or masc.sum() < 800:
                continue
            s = int(f.stem)
            g = grupos[-1] if grupos else None
            if g and s - g["fin"] <= 2:
                comun = (g["masc"] & masc).sum() / min(g["masc"].sum(), masc.sum())
                total = (g["masc"] & masc).sum() / (g["masc"] | masc).sum()
                if comun > 0.8 and total > 0.5:
                    g["min"] = np.minimum(g["min"], gris); g["masc"] &= masc
                    g["fin"] = s; g["n"] += 1
                    continue
            grupos.append(dict(ini=s, fin=s, n=1, min=gris, masc=masc))
    l = np.array(lineas)
    print(f"franjas {len(fich)} | con línea {(l >= .8).sum()} | dudosas (0,3-0,8) {((l > .3) & (l < .8)).sum()} | grupos {len(grupos)}")
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(4) as ex:
        trabajos = []
        for i, g in enumerate(grupos):
            img = np.clip((g["min"].astype(float) - 110) / 110, 0, 1)
            img = np.pad((255 * (1 - img)).astype(np.uint8), 20, constant_values=255)
            trabajos.append((img, f"{tmp}/{i}.png"))
        textos = list(ex.map(ocr, trabajos))
    with open(salida, "x", newline="") as fh:
        w = csv.writer(fh); w.writerow(["segundo_inicio", "segundo_fin", "n_fotogramas", "texto"])
        w.writerows([g["ini"], g["fin"], g["n"], t] for g, t in zip(grupos, textos))


main()
