#!/usr/bin/env python3
"""Compara la extracción de siempre (1 de cada 200 fotogramas) con la de 1 por segundo.
Uso: comparar_extracciones.py ROTULOS_1FPS.csv SALIDA.csv"""
import csv, re, sys, unicodedata
from difflib import SequenceMatcher
from pathlib import Path

VIEJA = Path.home() / "proyecto_cachitos/2026_txt"


def limpia(t):
    t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def parecido(a, b):
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


# Tres rótulos salen en espejo, a propósito. Leídos dando la vuelta a la imagen.
ESPEJO = [(7371, 7383, "Antes era portada de “Men's Health”, / pero ahora está para la de “Saber Vivir”."),
          (7384, 7392, "Como su beatbox, es todo de boquilla."),
          (7393, 7400, "Somos los guionistas del programa. No nos hemos currado 300 / rótulos para que te duermas ahora. ¡DespiertaaaAAAA...!")]

filas = list(csv.DictReader(open(sys.argv[1])))
filas = [f for f in filas if int(f["n_fotogramas"]) >= 3 and not 7368 <= int(f["segundo_inicio"]) <= 7402]
filas += [dict(segundo_inicio=a, segundo_fin=b, n_fotogramas=b - a + 1, texto=t) for a, b, t in ESPEJO]
filas.sort(key=lambda f: int(f["segundo_inicio"]))
nuevos = []
for f in filas:
    t = limpia(f["texto"])
    palabras = [p for p in t.split() if len(p) >= 3]
    if len(t) < 12 or len(palabras) < 2:          # restos de fundidos
        continue
    f = dict(ini=int(f["segundo_inicio"]), fin=int(f["segundo_fin"]), n=int(f["n_fotogramas"]), texto=f["texto"], t=t)
    # mismo rótulo partido en dos grupos: se queda el más largo en el tiempo
    if nuevos and f["ini"] - nuevos[-1]["fin"] <= 3 and parecido(nuevos[-1]["t"], t) > 0.75:
        if f["n"] > nuevos[-1]["n"]:
            nuevos[-1].update(texto=f["texto"], t=t, n=f["n"])
        nuevos[-1]["fin"] = f["fin"]
        continue
    nuevos.append(f)

# la imagen k de la extracción vieja es el segundo 8*(k-1)
viejos = [(8 * (int(p.name[:8]) - 1), limpia(p.read_text()), p.name[:8]) for p in sorted(VIEJA.glob("*.txt"))]
viejos = [v for v in viejos if len(v[1]) >= 12]
cubiertos = set()
for f in nuevos:
    cerca = [v for v in viejos if f["ini"] - 4 <= v[0] <= f["fin"] + 4]
    mejor = max(((parecido(f["t"], v[1]), v) for v in cerca), default=(0, None))
    f["parecido"] = mejor[0]
    f["en_vieja"] = mejor[0] >= 0.6
    f["fotograma_visto"] = any(f["ini"] <= v <= f["fin"] for v in range(f["ini"] - f["ini"] % 8, f["fin"] + 8, 8))
    for v in cerca:
        if parecido(f["t"], v[1]) >= 0.6:
            cubiertos.add(v[2])
    f["titulo"] = bool(re.search(r"\(.*(19|20)\d\d\)?\s*$", f["texto"]))

com = [f for f in nuevos if not f["titulo"]]
print(f"rótulos 1 fps: {len(nuevos)} | títulos de canción: {len(nuevos) - len(com)} | comentarios: {len(com)}")
print(f"comentarios que no estaban: {sum(not f['en_vieja'] for f in com)} | títulos que no estaban: {sum(f['titulo'] and not f['en_vieja'] for f in nuevos)}")
print("duración de los comentarios (fotogramas):", sorted({f['n'] for f in com}))
perd = [v for v in viejos if v[2] not in cubiertos]
print(f"textos de la extracción vieja sin pareja: {len(perd)} de {len(viejos)}")
for v in perd: print("  sin pareja", v[2], v[0], v[1][:110])
with open(sys.argv[2], "x", newline="") as fh:
    w = csv.writer(fh); w.writerow(["segundo_inicio", "segundo_fin", "tipo", "en_extraccion_1", "texto"])
    w.writerows([f["ini"], f["fin"], "título" if f["titulo"] else "comentario", "sí" if f["en_vieja"] else "no", f["texto"].replace(" / ", " ")] for f in nuevos)
for f in com:
    if not f["en_vieja"]: print(f"NUEVO {f['ini']}-{f['fin']} visto={f['fotograma_visto']} {f['parecido']:.2f} {f['texto']}")
