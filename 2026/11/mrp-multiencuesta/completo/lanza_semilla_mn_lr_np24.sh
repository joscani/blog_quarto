#!/bin/zsh
# VARIANTE=semilla_mn_lr_np24 (17 nov 2026): como semilla_mn_lr (recuerdo latente de los
# 18-20) con el predictor de grupo de los jóvenes para 18-24 y lengua cooficial x 18-24
# (completo/stan/mrp_voto_seg_lr24.stan). La participación es la de semilla_mn_lr (no cambia).
# Todo escribe con sufijo _semilla_mn_lr_np24; no toca lo publicado ni semilla_mn_lr.
#
# Tiempo: voto ~5 h, el resto ~15 min. Desde la raíz del blog:
#   nohup zsh 2026/11/mrp-multiencuesta/completo/lanza_semilla_mn_lr_np24.sh > \
#     2026/11/mrp-multiencuesta/completo/datos/log_semilla_mn_lr_np24.txt 2>&1 &

set -e
M=2026/11/mrp-multiencuesta
C=$M/completo
L=$C/datos
export VARIANTE=semilla_mn_lr_np24
test -f $M/datos/fit_separado_nuts_part_semilla_mn_lr.rds || { echo "falta la participación de semilla_mn_lr"; exit 1; }
echo "== 11 ajuste del voto $(date +%H:%M)"
Rscript $C/11_ajusta_voto_seg.R > $L/log_semilla_mn_lr_np24_11.txt 2>&1
echo "== 12 escenarios $(date +%H:%M)"
Rscript $C/12_escenarios_voto_seg.R > $L/log_semilla_mn_lr_np24_12.txt 2>&1
echo "== 21 posterior por celda, 70,4 % $(date +%H:%M)"
PART=0.704 Rscript $C/21_posterior_celdas.R > $L/log_semilla_mn_lr_np24_21_70.txt 2>&1
echo "== FIN $(date +%H:%M)"
