# Exporta los datos del modelo de voto a .npz para completo/numpyro/mrp_voto_seg_np.py.
# Índices 1-based; se pasan a 0-based en Python.
#
# Sin VARIANTE o con con_nov: completo/datos/datos_voto_seg[_variante].rds (10_datos_voto_seg.R).
# Con VARIANTE=semilla_mn_* (17 nov 2026): la lista exacta que recibe Stan, guardada por
#   VARIANTE=... SOLO_DATOS=1 Rscript completo/11_ajusta_voto_seg.R
# (completo/datos/standata_voto_seg_<variante>.rds), con el predictor de grupo (ctx, ctx21),
# el recuerdo latente de los 18-20 (es18, pi_rec) y lengua x 18-24 (lpj, idx_lp) si los lleva.
#
#   VARIANTE=semilla_mn_lr Rscript 2026/11/mrp-multiencuesta/completo/numpyro/exporta_voto_seg_npz.R
#
# Salida: completo/datos/voto_seg_numpyro[_variante].npz

suppressMessages(library(reticulate))
use_virtualenv("~/.virtualenvs/r-mrp-numpyro", required = TRUE)

dir_completo <- here::here("2026/11/mrp-multiencuesta/completo/datos")
variante <- Sys.getenv("VARIANTE", "") # con_nov: prueba con el 40dB de noviembre
suf <- if (variante == "") "" else paste0("_", variante)
if (startsWith(variante, "semilla_mn")) {
  f_sd <- file.path(dir_completo, paste0("standata_voto_seg", suf, ".rds"))
  if (!file.exists(f_sd)) stop("falta ", f_sd, ": VARIANTE=", variante, " SOLO_DATOS=1 Rscript completo/11_ajusta_voto_seg.R")
  x <- readRDS(f_sd)
} else {
  x <- readRDS(file.path(dir_completo, paste0("datos_voto_seg", suf, ".rds")))
}
d <- x$datos

np <- import("numpy")
f_npz <- file.path(dir_completo, paste0("voto_seg_numpyro", suf, ".npz"))
escalares <- c(
  "s_alpha", "s_b_mujer", "s_b_dud", "s_sd_rec", "s_sd_main", "s_sd_int",
  "s_sd_dud", "n_casa", "n_mes", "n_edad", "n_edu", "n_rec", "n_ccaa",
  "n_prov", "j_aa"
)
vectores <- c(
  "mujer", "casa", "mes", "edad", "edu", "rec", "ccaa", "sin_aa",
  "fila1", "prov1", "seg1", "fila2", "ini", "len", "ent_prov", "ent_seg", "ent_w"
)
# piezas de las variantes, si están
matrices_extra <- intersect(c("ctx", "ctx21", "pi_rec"), names(d))
vectores_extra <- intersect(c("es18", "lpj", "idx_lp"), names(d))
stopifnot(!("ctx21" %in% names(d)) || "ctx" %in% names(d), !("pi_rec" %in% names(d)) || "es18" %in% names(d))
args <- c(
  list(f_npz, y = d$y, off = d$off),
  lapply(d[escalares], function(v) np$array(v)),
  lapply(d[vectores], function(v) np$array(as.vector(v))),
  lapply(d[matrices_extra], function(v) np$array(unname(as.matrix(v)))),
  lapply(d[vectores_extra], function(v) np$array(as.vector(v))),
  list(voto_lv = x$lv$voto, casa_lv = x$lv$casa, edad_lv = x$lv$edad)
)
do.call(np$savez_compressed, args)
cat("Escrito", f_npz, "  extra:", c(matrices_extra, vectores_extra), "\n")
