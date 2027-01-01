#!/bin/bash
# Uso: ./extract_subtitles.sh 2026
# Necesita el vídeo en ~/proyecto_cachitos/video/2026_cachitos.mkv
set -euo pipefail

ANNO=$1
root_directory=/home/jose/proyecto_cachitos
video_file=$root_directory/video/${ANNO}_cachitos.mkv
jpg_dir=$root_directory/video/${ANNO}_jpg
txt_dir=$root_directory/${ANNO}_txt

# No pisar una extracción anterior
if [ -e "$jpg_dir" ] || [ -e "$txt_dir" ]; then
  echo "Ya existe $jpg_dir o $txt_dir" >&2
  exit 1
fi

# Cada tesseract con un hilo, que ya los lanza parallel de 8 en 8
export OMP_THREAD_LIMIT=1

# Pasar a jpg uno de cada 200 fotogramas
cd $root_directory/video
mplayer -vf framestep=200 -framedrop -nosound -lavdopts threads=8 $video_file -speed 100 -vo jpeg:outdir=${ANNO}_jpg < /dev/null > ${ANNO}_mplayer.log 2>&1
cd $jpg_dir
echo "$(date +%T) fotogramas: $(find . -name '*.jpg' | wc -l)"

# Convertir a formato más pequeño
find . -name '*.jpg' | parallel -j 8 mogrify -resize 642x480 {}

# Seleccionar el cacho donde están los subtítulos
find . -name '*.jpg' | parallel -j 8 convert {} -crop 460x50+90+285 +repage -compress none -depth 8 {}.subtitulo.tif

# Poner en negativo para que el ocr funcione mejor
find . -name '*.tif' | parallel -j 8 convert {} -negate -fx "'.8*r+.8*g+0*b'" -compress none -depth 8 {}
echo "$(date +%T) recortes: $(find . -name '*.tif' | wc -l)"

# Pasar el ocr con idioma en español
find . -name '*.tif' | parallel -j 8 tesseract -l spa {} {} 2> ../${ANNO}_tesseract.log
echo "$(date +%T) textos: $(find . -name '*.txt' | wc -l)"

# Mover a directorio de texto y borrar los ficheros de menos de 10 bytes
mkdir -p $txt_dir
mv *.txt $txt_dir
find $txt_dir -name '*.txt' -size -10c -delete
echo "$(date +%T) textos con rótulo: $(ls $txt_dir | wc -l)"
