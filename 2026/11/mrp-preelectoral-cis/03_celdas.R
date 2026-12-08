# Celdas del modelo de voto: provincia x sexo x edad x estudios x recuerdo x
# seguro/dudoso, con el recuento de voto + simpatía por candidatura del 29-N
# (partidos_29n, BLANCO aparte). Recuentos sin ponderar, como en mrp-multiencuesta.
#
# Fuera de quienes dan candidatura (no sabe, nulo, no votaría) no entran en el
# modelo de voto. Se descartan también las entrevistas sin estudios, recuerdo
# o seguro/dudoso (se informa de cuántas).
#
# Offset -20 donde la candidatura no se presenta en la provincia (mascara_29n).
#
# Entrada según FUENTE:
#   3584   -> datos/micro_3584.rds (lee_3584 sobre los microdatos; fase 1)
#   3582   -> lee_3584("descargas/MD3582/3582.sav"): prueba del pipeline
#   falsos -> datos/falsos_3584.rds (04_datos_falsos.R)
# Salidas: datos/celdas_<FUENTE>[_ideol].rds y .npz
#
#   FUENTE=3582 Rscript 2026/11/mrp-preelectoral-cis/03_celdas.R

library(dplyr)
library(tidyr)

dir_datos <- "2026/11/mrp-preelectoral-cis/datos"
source("2026/11/mrp-preelectoral-cis/02_lee_3584.R") # lee_3584, partidos_29n, mascara_29n, rec_lv

fuente <- Sys.getenv("FUENTE", "3582")
stopifnot(fuente %in% c("3584", "3582", "falsos", "rlfalsos"))
# IDEOL=1: las celdas se agrupan también por ideología en 3 tramos (fase 2).
# Hasta tener el modelo de ideología, el NS/NC (2,8 % en el avance) se descarta;
# después se mezclará con P(ideología | celda). Salida con sufijo _ideol.
con_ideol <- Sys.getenv("IDEOL", "0") == "1"
suf <- paste0(fuente, if (con_ideol) "_ideol" else "")
micro <- switch(fuente,
  `3584` = readRDS(file.path(dir_datos, "micro_3584.rds")),
  `3582` = lee_3584("descargas/MD3582/3582.sav"),
  falsos = readRDS(file.path(dir_datos, "falsos_3584.rds")),
  rlfalsos = readRDS(file.path(dir_datos, "falsos_rl.rds")) # 14_falsos_rl.R
)
cat("fuente:", fuente, "  entrevistas:", nrow(micro), "\n")

con_partido <- micro |> filter(!is.na(voto_sim))
cat("dan candidatura (voto + simpatía):", nrow(con_partido),
    sprintf("(%.1f%%)\n", 100 * nrow(con_partido) / nrow(micro)))
descartes <- con_partido |>
  summarise(sin_edu = sum(is.na(edu)), sin_rec = sum(is.na(rec)), sin_seg = sum(is.na(seg)), sin_sexo = sum(is.na(sexo)))
print(descartes)
dat <- con_partido |> filter(!is.na(edu), !is.na(rec), !is.na(seg), !is.na(sexo), !is.na(edad))
if (con_ideol) {
  cat("sin ideología (NS/NC), descartados en la variante con ideología:", sum(is.na(dat$ideol3)), "\n")
  dat <- dat |> filter(!is.na(ideol3))
}
cat("entran en el modelo:", nrow(dat), "\n")

vars_celda <- c("prov", "ccaa", "sexo", "edad", "edu", "rec", "seg", if (con_ideol) "ideol3")
celdas <- dat |>
  count(across(all_of(vars_celda)), voto_sim) |>
  pivot_wider(names_from = voto_sim, values_from = n, values_fill = 0)
for (p in setdiff(partidos_29n, names(celdas))) celdas[[p]] <- 0L
y <- as.matrix(celdas[, partidos_29n])
cat("celdas:", nrow(celdas), "  entrevistas por celda: media", round(mean(rowSums(y)), 2),
    " máx", max(rowSums(y)), "\n")

m <- mascara_29n()
off <- ifelse(m[celdas$prov, , drop = FALSE] == 1, 0, -20)
stopifnot(all(y[off < 0] == 0))

lv <- list(
  voto = partidos_29n,
  edad = levels(micro$edad),
  edu = levels(micro$edu),
  rec = rec_lv,
  ccaa = sort(unique(prov_tab$ccaa)),
  prov = sort(prov_tab$prov)
)
ccaa_de_prov <- prov_tab$ccaa[match(lv$prov, prov_tab$prov)]
# Predictor de grupo (contexto_3584.R, 23 nov 2026): ctx en las filas de 18-20, ctx21 en las de 21+
source("2026/11/mrp-preelectoral-cis/contexto_3584.R")
joven <- as.integer(celdas$edad == "18-20")
datos <- list(
  y = y,
  off = unname(off),
  ctx = unname(ctx_3584(celdas$prov, joven, partidos_29n)),
  ctx21 = unname(ctx_3584(celdas$prov, 1L - joven, partidos_29n)),
  mujer = as.integer(celdas$sexo == "M"),
  edad = as.integer(factor(celdas$edad, levels = lv$edad)),
  edu = as.integer(factor(celdas$edu, levels = lv$edu)),
  rec = as.integer(factor(celdas$rec, levels = lv$rec)),
  ccaa = as.integer(factor(as.character(celdas$ccaa), levels = lv$ccaa)),
  prov = match(celdas$prov, lv$prov),
  dud = as.integer(celdas$seg == "dudoso"),
  # ideología: 1 izq, 2 centro, 3 der; 0 en las celdas sin ideología (versión sin IDEOL)
  ideol = if (con_ideol) as.integer(celdas$ideol3) else rep(0L, nrow(celdas)),
  con_ideol = as.integer(con_ideol),
  # para la postestratificación en Python, si hace falta
  ccaa_de_prov = match(ccaa_de_prov, lv$ccaa),
  n_edad = length(lv$edad), n_edu = length(lv$edu), n_rec = length(lv$rec),
  n_ccaa = length(lv$ccaa), n_prov = length(lv$prov),
  # escalas de las priors, las mismas que completo/10_datos_voto_seg.R
  s_alpha = 1, s_b_mujer = 1, s_b_dud = 1, s_sd_rec = 2, s_sd_main = 0.5, s_sd_int = 0.25, s_sd_dud = 0.5
)
stopifnot(!anyNA(unlist(datos[c("edad", "edu", "rec", "ccaa", "prov")])))

saveRDS(list(celdas = celdas, datos = datos, lv = lv), file.path(dir_datos, paste0("celdas_", suf, ".rds")))

suppressMessages(library(reticulate))
use_virtualenv("~/.virtualenvs/r-mrp-numpyro", required = TRUE)
np <- import("numpy")
f_npz <- file.path(dir_datos, paste0("celdas_", suf, ".npz"))
escalares <- names(datos)[vapply(datos, function(v) length(v) == 1, TRUE)]
vectores <- setdiff(names(datos), c(escalares, "y", "off", "ctx", "ctx21"))
do.call(np$savez_compressed, c(
  list(f_npz, y = datos$y, off = datos$off, ctx = datos$ctx, ctx21 = datos$ctx21),
  lapply(datos[escalares], function(v) np$array(v)),
  lapply(datos[vectores], function(v) np$array(as.vector(v))),
  list(voto_lv = lv$voto)
))
cat("guardados", file.path(dir_datos, paste0("celdas_", suf, ".{rds,npz}")), "\n")
