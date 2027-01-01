#!/bin/bash
# Un fotograma por segundo, solo la franja del rótulo, descomprimiendo en las dos gráficas.
# Uso: ./extraer_1fps.sh   (necesita ~/proyecto_cachitos/video/2026_cachitos.mkv)
set -euo pipefail
cd ~/proyecto_cachitos/video
mkdir 2026_1fps_jpg      # falla si ya existe, para no pisar nada
F="fps=1:start_time=0:round=up,hwdownload,format=nv12,crop=1400:170:256:826"
ffmpeg -v error -hwaccel cuda -hwaccel_output_format cuda -t 5900 \
  -i 2026_cachitos.mkv -an -vf "$F" -q:v 2 -start_number 0 2026_1fps_jpg/%05d.jpg &
ffmpeg -v error -hwaccel vaapi -hwaccel_device /dev/dri/renderD128 -hwaccel_output_format vaapi -ss 5900 \
  -i 2026_cachitos.mkv -an -vf "$F" -q:v 2 -start_number 5900 2026_1fps_jpg/%05d.jpg &
wait
