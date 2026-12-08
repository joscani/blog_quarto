# Ideología como variable no censal: modelo P(tramo | celda) y tabla de
# postestratificación ampliada con ella.
#
# Tramos: izq (1-4), centro (5-6), der (7-10). Se ajusta con TODAS las
# entrevistas que responden la escala, den o no candidatura: la tabla cubre a
# toda la población. El NS/NC (2,8 % en el avance) se queda fuera: se supone
# que, dentro de su celda, se reparte como los demás.
#
# Modelo: el mismo de numpyro/mrp_3584_np.py con 3 categorías, sin la parte de
# dudosos (sin_dud = 1) y sin offset: provincia, sexo, edad, estudios,
# recuerdo, CCAA (sin CCAA x recuerdo desde el 12 nov 2026).
#
# Tabla ampliada: N_q,t = N_q * P(t | q), con la media posterior de P (peso
# fijo; su incertidumbre no se propaga).
#
# Variables de entorno: FUENTE (3582, falsos, 3584), MODO (prueba, nuts).
# Salidas en datos/:
#   celdas_ideologia_<FUENTE>.npz, draws_ideologia_<FUENTE>_<MODO>.npz
#   tabla_ideol_<FUENTE>.rds: prov, sexo, edad, edu, rec, ideol3, N
#
#   FUENTE=3582 MODO=prueba Rscript 2026/11/mrp-preelectoral-cis/09_ideologia.R

library(dplyr)
library(tidyr)
source("2026/11/mrp-preelectoral-cis/02_lee_3584.R")
source("2026/11/mrp-preelectoral-cis/funciones_mrp.R")
reticulate::use_virtualenv("~/.virtualenvs/r-mrp-numpyro", required = TRUE)

dir_datos <- "2026/11/mrp-preelectoral-cis/datos"
fuente <- Sys.getenv("FUENTE", "3582")
# Tabla base (23 nov 2026): con FUENTE=3584, la del 3584 (01b_tabla_3584.R);
# con falsos y 3582, la de mrp-multiencuesta. TABLA=<ruta> la cambia.
f_tabla <- Sys.getenv("TABLA", if (fuente == "3584") "2026/11/mrp-preelectoral-cis/datos/tabla_post_3584_mn_completo.rds" else "2026/11/mrp-multiencuesta/datos/tabla_post_prov.rds")
cat("tabla base:", f_tabla, "\n")
modo <- Sys.getenv("MODO", "prueba")
micro <- switch(fuente,
  `3584` = readRDS(file.path(dir_datos, "micro_3584.rds")),
  `3582` = lee_3584("descargas/MD3582/3582.sav"),
  falsos = readRDS(file.path(dir_datos, "falsos_3584.rds"))
)

# ---------------------------------------------------------------------------
# 1. Celdas
# ---------------------------------------------------------------------------
dat <- micro |> filter(!is.na(sexo), !is.na(edad), !is.na(edu), !is.na(rec))
cat("fuente:", fuente, "  entrevistas con sexo, edad, estudios y recuerdo:", nrow(dat),
    sprintf("  sin ideología (NS/NC): %d (%.1f%%)\n", sum(is.na(dat$ideol3)), 100 * mean(is.na(dat$ideol3))))
dat <- dat |> filter(!is.na(ideol3))
cat("tramos (%, sin ponderar):\n")
print(round(100 * prop.table(table(dat$ideol3)), 1))

celdas <- dat |>
  count(prov, sexo, edad, edu, rec, ideol3) |>
  pivot_wider(names_from = ideol3, values_from = n, values_fill = 0)
for (t in setdiff(ideol_lv, names(celdas))) celdas[[t]] <- 0L
y <- as.matrix(celdas[, ideol_lv])

lv <- list(
  voto = ideol_lv,
  edad = levels(micro$edad), edu = levels(micro$edu), rec = rec_lv,
  ccaa = sort(unique(prov_tab$ccaa)), prov = sort(prov_tab$prov)
)
i <- indices_celdas(celdas, lv)
np <- reticulate::import("numpy")
f_npz <- file.path(dir_datos, paste0("celdas_ideologia_", fuente, ".npz"))
np$savez_compressed(
  f_npz,
  y = y, off = matrix(0, nrow(y), 3),
  mujer = np$array(i$mujer), edad = np$array(i$edad), edu = np$array(i$edu),
  rec = np$array(i$rec), ccaa = np$array(i$ccaa), prov = np$array(i$prov),
  dud = np$array(rep(0L, nrow(y))), ideol = np$array(rep(0L, nrow(y))),
  con_ideol = np$array(0L), sin_dud = np$array(1L),
  n_edad = np$array(length(lv$edad)), n_edu = np$array(length(lv$edu)), n_rec = np$array(length(lv$rec)),
  n_ccaa = np$array(length(lv$ccaa)), n_prov = np$array(length(lv$prov)),
  s_alpha = np$array(1), s_b_mujer = np$array(1), s_b_dud = np$array(1), s_sd_rec = np$array(2),
  s_sd_main = np$array(0.5), s_sd_int = np$array(0.25), s_sd_dud = np$array(0.5),
  voto_lv = ideol_lv
)
cat("celdas:", nrow(y), "  guardado", f_npz, "\n")

# ---------------------------------------------------------------------------
# 2. Ajuste (NumPyro)
# ---------------------------------------------------------------------------
f_log <- file.path("2026/11/mrp-preelectoral-cis/logs", paste0("ideologia_", fuente, "_", modo, ".log"))
cat("ajustando; log en", f_log, "\n")
st <- system2(
  path.expand("~/.virtualenvs/r-mrp-numpyro/bin/python"),
  c("-I", "2026/11/mrp-preelectoral-cis/numpyro/mrp_3584_np.py",
    "--fuente", paste0("ideologia_", fuente), "--modo", modo),
  stdout = f_log, stderr = f_log
)
stopifnot(st == 0)
cat(grep("minutos|divergencias|pasos|Rhat", readLines(f_log), value = TRUE), sep = "\n")

# ---------------------------------------------------------------------------
# 3. Tabla ampliada
# ---------------------------------------------------------------------------
dr <- lee_draws(file.path(dir_datos, paste0("draws_ideologia_", fuente, "_", modo, ".npz")))
tabla <- readRDS(f_tabla)
pob <- as.data.frame.table(tabla, responseName = "N", stringsAsFactors = FALSE) |>
  filter(N > 1e-6) |>
  mutate(prov = as.integer(prov))
ip <- indices_celdas(pob, lv)
d_sel <- round(seq(1, dim(dr$alpha)[1], length.out = min(200, dim(dr$alpha)[1])))
p_ideol <- apply(prob_celdas_draws(dr, ip, matrix(0, nrow(pob), 3), d_sel)$seguro, 2:3, mean) # C x 3

tabla_ideol <- pob[rep(seq_len(nrow(pob)), times = 3), ] |>
  mutate(
    ideol3 = factor(rep(ideol_lv, each = nrow(pob)), levels = ideol_lv),
    N = N * as.vector(p_ideol)
  )
stopifnot(abs(sum(tabla_ideol$N) - sum(pob$N)) < 1)
cat("\nideología en la población (%):\n")
print(round(100 * tapply(tabla_ideol$N, tabla_ideol$ideol3, sum) / sum(tabla_ideol$N), 1))
cat("ideología por recuerdo (% de izq / centro / der):\n")
print(round(100 * prop.table(xtabs(N ~ rec + ideol3, tabla_ideol), 1), 1))

saveRDS(tabla_ideol, file.path(dir_datos, paste0("tabla_ideol_", fuente, ".rds")))
cat("guardado", file.path(dir_datos, paste0("tabla_ideol_", fuente, ".rds")), "\n")
