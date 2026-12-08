#!/bin/zsh
# Versión cara de los 18-20 (VARIANTE=semilla_mn_lr, 17 nov 2026): recuerdo latente
# de los 18-20 en el voto (stan/mrp_voto_seg_lr.stan) y en la participación
# (stan/mrp_part_lr.stan), con el reparto de los de 21-24 de su provincia y sexo
# (imputa_rec_18_20.R). Conserva el efecto de edad y el predictor de grupo de los 18-20.
# Todo escribe con sufijo _semilla_mn_lr; no toca lo publicado (_semilla_mn_gp).
#
# Tiempo: participación ~? (si ya está ajustada y no cambió, se carga), voto ~4,5 h,
# el resto ~20 min. Desde la raíz del blog:
#   nohup zsh 2026/11/mrp-multiencuesta/completo/lanza_semilla_mn_lr.sh > \
#     2026/11/mrp-multiencuesta/completo/datos/log_semilla_mn_lr.txt 2>&1 &

set -e
M=2026/11/mrp-multiencuesta
C=$M/completo
L=$C/datos
export VARIANTE=semilla_mn_lr
echo "== participación $(date +%H:%M)"
SOLO_PART=1 Rscript $M/stan/ajusta.R > $L/log_semilla_mn_lr_part.txt 2>&1
echo "== 11 ajuste del voto $(date +%H:%M)"
Rscript $C/11_ajusta_voto_seg.R > $L/log_semilla_mn_lr_11.txt 2>&1
echo "== 12 escenarios $(date +%H:%M)"
Rscript $C/12_escenarios_voto_seg.R > $L/log_semilla_mn_lr_12.txt 2>&1
echo "== 21 posterior por celda, 70,4 % y 80 % $(date +%H:%M)"
PART=0.704 Rscript $C/21_posterior_celdas.R > $L/log_semilla_mn_lr_21_70.txt 2>&1
PART=0.80 Rscript $C/21_posterior_celdas.R > $L/log_semilla_mn_lr_21_80.txt 2>&1
echo "== 52 comparación con lo publicado y la versión barata $(date +%H:%M)"
unset VARIANTE
Rscript $C/52_compara_r21.R > $L/log_semilla_mn_lr_52.txt 2>&1
echo "== FIN $(date +%H:%M)"
