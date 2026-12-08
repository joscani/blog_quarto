#!/bin/zsh
# Fase 2 con predictor de grupo completo (18-20 común; 21+ por partido) (VARIANTE=semilla_mn_gp, 16 nov 2026).
# Ajuste de Stan (~4 h) y, si termina bien, escenarios, posterior por celda,
# mapas y comparación con lo publicado. Todo escribe con sufijo _semilla_mn_gp.
#
# Desde la raíz del blog:
#   nohup zsh 2026/11/mrp-multiencuesta/completo/lanza_semilla_mn_gp.sh > \
#     2026/11/mrp-multiencuesta/completo/datos/log_semilla_mn_gp.txt 2>&1 &

set -e
C=2026/11/mrp-multiencuesta/completo
L=$C/datos
export VARIANTE=semilla_mn_gp
echo "== 11 ajuste $(date +%H:%M)"
Rscript $C/11_ajusta_voto_seg.R > $L/log_semilla_mn_gp_11.txt 2>&1
echo "== 12 escenarios $(date +%H:%M)"
Rscript $C/12_escenarios_voto_seg.R > $L/log_semilla_mn_gp_12.txt 2>&1
echo "== 21 posterior por celda $(date +%H:%M)"
Rscript $C/21_posterior_celdas.R > $L/log_semilla_mn_gp_21.txt 2>&1
echo "== 41 mapas $(date +%H:%M)"
Rscript $C/41_mapa_primero_segundo.R > $L/log_semilla_mn_gp_41.txt 2>&1
echo "== 42 comparación $(date +%H:%M)"
Rscript $C/42_compara_semilla_mn.R > $L/log_semilla_mn_gp_42.txt 2>&1
echo "== FIN $(date +%H:%M)"
