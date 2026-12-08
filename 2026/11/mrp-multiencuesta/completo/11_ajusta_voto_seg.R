# Ajuste de completo/stan/mrp_voto_seg.stan (voto + simpatía, seguro /
# dudoso) con las 4 casas. Datos de completo/10_datos_voto_seg.R.
#
# 4 cadenas en paralelo x 3 hilos (reduce_sum) = 12 núcleos.
# Salidas:
#   completo/datos/csv_voto_seg/   CSV de CmdStan (se escriben mientras ajusta)
#   completo/datos/fit_voto_seg.rds  el ajuste, con sus draws en memoria
#
#   Rscript 2026/11/mrp-multiencuesta/completo/11_ajusta_voto_seg.R > \
#     2026/11/mrp-multiencuesta/completo/datos/log_voto_seg.txt 2>&1
#   MODO=prueba Rscript ...   # 1 cadena, 100 + 100 iteraciones
#   ADAPT_DELTA=0.8 Rscript ...  # por defecto 0.95. 2026-11-03: en NumPyro, 0.8 no
#     ganó (ESS mín por minuto 13,1 frente a 12,2; 255 pasos con los dos). Con otro valor que
#     0.95, el CSV y el fit llevan el sufijo _ad<valor>

library(cmdstanr)
library(posterior)

modo <- Sys.getenv("MODO", "final")
adapt_delta <- as.numeric(Sys.getenv("ADAPT_DELTA", "0.95"))
stopifnot(adapt_delta > 0, adapt_delta < 1)
# VARIANTE=semilla_mn (15 nov 2026): datos_voto_seg_semilla_mn.rds -> fit_voto_seg_semilla_mn.rds
# VARIANTE=semilla_mn_ct (16 nov 2026): mismos datos que semilla_mn, modelo
# stan/mrp_voto_seg_ct.stan (efecto tramo x CCAA) -> fit_voto_seg_semilla_mn_ct.rds
variante <- Sys.getenv("VARIANTE", "")
# VARIANTE=semilla_mn_np (16 nov 2026): mismos datos que semilla_mn, modelo
# stan/mrp_voto_seg_np.stan (predictor de grupo de los 18-20) -> fit_voto_seg_semilla_mn_np.rds
# VARIANTE=semilla_mn_gp (16 nov 2026): predictor de grupo con un b por partido (con
# pooling) para los de 18-20 y otro para los de 21 y más -> stan/mrp_voto_seg_gp.stan, fit_voto_seg_semilla_mn_gp.rds
# VARIANTE=semilla_mn_lr (17 nov 2026): como semilla_mn_gp, con el recuerdo de los 18-20
# latente (mezcla con el reparto de los de 21-24 de su provincia y sexo) ->
# stan/mrp_voto_seg_lr.stan, fit_voto_seg_semilla_mn_lr.rds
# VARIANTE=semilla_mn_lr_np24 (17 nov 2026): como semilla_mn_lr, con el predictor de grupo
# de los jóvenes para 18-24 (no 18-20) y lengua cooficial x 18-24 ->
# stan/mrp_voto_seg_lr24.stan, fit_voto_seg_semilla_mn_lr_np24.rds
stopifnot(variante %in% c("", "semilla_mn", "semilla_mn_ct", "semilla_mn_np", "semilla_mn_gp", "semilla_mn_lr",
                          "semilla_mn_lr_np24"))
con_ct <- variante == "semilla_mn_ct"
con_np24 <- variante == "semilla_mn_lr_np24"
con_lr <- variante %in% c("semilla_mn_lr", "semilla_mn_lr_np24")
con_gp <- variante %in% c("semilla_mn_gp", "semilla_mn_lr", "semilla_mn_lr_np24")
con_np <- variante %in% c("semilla_mn_np", "semilla_mn_gp", "semilla_mn_lr", "semilla_mn_lr_np24") # todos llevan el de 18-20
suf_var <- if (variante == "") "" else paste0("_", variante)
suf <- paste0(if (modo == "prueba") "_prueba", if (adapt_delta != 0.95) paste0("_ad", adapt_delta), suf_var)
stopifnot(modo %in% c("final", "prueba"))
hilos <- as.integer(Sys.getenv("HILOS", "3")) # hilos por cadena; HILOS=2 deja 4 núcleos libres
stopifnot(hilos >= 1L)
dir_proy <- here::here("2026/11/mrp-multiencuesta")
dir_completo <- file.path(dir_proy, "completo", "datos")
dir_csv <- file.path(dir_completo, paste0("csv_voto_seg", suf))
dir.create(dir_csv, showWarnings = FALSE, recursive = TRUE)

x <- readRDS(file.path(dir_completo, paste0("datos_voto_seg", sub("_lr_np24$|_ct$|_np$|_gp$|_lr$", "", suf_var), ".rds")))
datos <- x$datos
if (con_ct) { # tramo de edad de cada fila: 18-34, 35-64, 65+
  tramo_de_edad <- c("18-20" = 1L, "21-24" = 1L, "25-34" = 1L, "35-44" = 2L, "45-54" = 2L,
                     "55-64" = 2L, "65+" = 3L)
  datos$n_tramo <- 3L
  datos$tramo <- unname(tramo_de_edad[as.character(x$lv$edad)[datos$edad]])
  stopifnot(length(datos$tramo) == datos$N, !anyNA(datos$tramo), all(1:3 %in% datos$tramo))
}
if (con_np) { # predictor de grupo de los 18-20 (completo/contexto_18_20.R)
  source(file.path(dir_proy, "completo", "contexto_18_20.R"))
  # provincia de cada fila: conocida (fila1) o la única de sus entradas de mezcla
  prov_i <- rep(NA_integer_, datos$N)
  prov_i[datos$fila1] <- datos$prov1
  ent_fila <- rep(datos$fila2, datos$len)
  una <- tapply(datos$ent_prov, ent_fila, function(v) if (length(unique(v)) == 1) v[1] else NA_integer_)
  prov_i[as.integer(names(una))] <- as.integer(una)
  np_i <- as.integer(as.character(x$lv$edad)[datos$edad] == "18-20")
  # filas con el predictor de los jóvenes: 18-20; en semilla_mn_lr_np24, 18-24
  jov_i <- if (con_np24) as.integer(as.character(x$lv$edad)[datos$edad] %in% c("18-20", "21-24")) else np_i
  datos$ctx <- contexto_18_20(as.character(x$lv$prov)[prov_i], as.character(x$lv$ccaa)[datos$ccaa],
                              jov_i, as.character(x$lv$voto), file.path(dir_proy, "datos"))
  cat("filas de 18-20:", sum(np_i), " con provincia conocida:", sum(np_i == 1 & !is.na(prov_i)), "\n")
  if (con_gp) {
    datos$ctx21 <- contexto_18_20(as.character(x$lv$prov)[prov_i], as.character(x$lv$ccaa)[datos$ccaa],
                                  1L - jov_i, as.character(x$lv$voto), file.path(dir_proy, "datos"))
    stopifnot(all(datos$ctx21[jov_i == 1, ] == 0), all(datos$ctx[jov_i == 0, ] == 0))
  }
}
if (con_lr) { # recuerdo latente de los 18-20 (completo/imputa_rec_18_20.R)
  source(file.path(dir_proy, "completo", "imputa_rec_18_20.R"))
  post_mn <- readRDS(file.path(dir_completo, "entradas_escenarios_semilla_mn.rds"))$post
  prov_lv <- as.character(x$lv$prov)
  rec_lv <- as.character(x$lv$rec)
  pi_pob <- pi_rec_21_24(post_mn, prov_lv, rec_lv) # el mismo reparto que la tabla (12 y 21)
  # Peso de cada recuerdo para un entrevistado de 18-20: el de los entrevistados de
  # 21-24 que dan partido (theta_muestra), no el de la población
  enc <- readRDS(file.path(dir_completo, "encuestas_completo.rds"))
  rec_m <- enc$rec[enc$edad == "21-24" & !is.na(enc$rec) & !is.na(enc$voto_sim)]
  theta <- theta_muestra(rec_m, post_mn, rec_lv)
  cat("theta (entrevistados de 21-24 que dan partido / población):\n"); print(round(theta, 2))
  datos$pi_rec <- pi_ajuste(pi_pob, theta)
  pi_voto <- sweep(pi_pob, 3, theta, "*")
  pi_voto <- sweep(pi_voto, 1:2, apply(pi_voto, 1:2, sum), "/")
  stopifnot(isTRUE(all.equal(datos$pi_rec[(5 - 1) * 2 + 2, ], unname(pi_voto[5, "M", ]))))
  datos$es18 <- np_i
  stopifnot(all(rec_lv[datos$rec[np_i == 1]] == "NO_PODIA"))
  cat("filas de 21 y más con NO_PODIA (siguen con su recuerdo):", sum(rec_lv[datos$rec[np_i == 0]] == "NO_PODIA"), "\n")
  cat("filas con recuerdo latente:", sum(np_i), "\n")
}
if (con_np24) { # lengua cooficial x 18-24 (completo/lengua_joven.R)
  # solo `territorio`: 00_partidos.R define también rec_lv y otros nombres que no hay que pisar
  territorio <- local({ source(file.path(dir_proy, "00_partidos.R"), local = TRUE); territorio })
  source(file.path(dir_proy, "completo", "lengua_joven.R"))
  datos$lpj <- lengua_joven(x$lv$ccaa[datos$ccaa], x$lv$edad[datos$edad])
  datos$idx_lp <- partidos_lp(as.character(x$lv$voto))
  datos$n_lp <- length(datos$idx_lp)
  cat("filas de 18-24 con ctx:", sum(jov_i), "  filas con lengua x 18-24:", sum(datos$lpj),
      "  partidos con b_lp:", as.character(x$lv$voto)[datos$idx_lp], "\n")
}
datos$grainsize <- max(1L, as.integer(ceiling(datos$N / (4 * hilos))))
# SOLO_DATOS=1 (17 nov 2026): guarda la lista que recibe Stan y termina, sin ajustar.
# La usa numpyro/exporta_voto_seg_npz.R para que NumPyro vea exactamente los mismos datos.
if (Sys.getenv("SOLO_DATOS", "0") == "1") {
  f_sd <- file.path(dir_completo, paste0("standata_voto_seg", suf_var, ".rds"))
  saveRDS(list(datos = datos, lv = x$lv), f_sd)
  cat("guardado", f_sd, "(sin ajustar)\n")
  quit(save = "no")
}
cat("modo:", modo, "  adapt_delta:", adapt_delta, "  filas:", datos$N, "  entradas de mezcla:", datos$E,
    "  grainsize:", datos$grainsize, "\n")

mod <- cmdstan_model(
  file.path(dir_proy, "completo", "stan", if (con_ct) "mrp_voto_seg_ct.stan" else if (con_np24) "mrp_voto_seg_lr24.stan" else if (con_lr) "mrp_voto_seg_lr.stan" else if (con_gp) "mrp_voto_seg_gp.stan" else if (con_np) "mrp_voto_seg_np.stan" else "mrp_voto_seg.stan"),
  include_paths = file.path(dir_proy, "stan"),
  cpp_options = list(stan_threads = TRUE)
)

t0 <- Sys.time()
cat("inicio:", format(t0), "\n")
fit <- mod$sample(
  data = datos,
  seed = 2026,
  chains = if (modo == "prueba") 1 else 4,
  parallel_chains = 4,
  threads_per_chain = hilos,
  iter_warmup = if (modo == "prueba") as.integer(Sys.getenv("ITER", "100")) else 1000,
  iter_sampling = if (modo == "prueba") as.integer(Sys.getenv("ITER", "100")) else 1000,
  init = 0,
  adapt_delta = adapt_delta,
  max_treedepth = 8, # como el (II): con 10 iba a ~25 s por iteración (2026-11-03)
  refresh = 10,
  output_dir = dir_csv
)
minutos <- as.numeric(difftime(Sys.time(), t0, units = "mins"))

fit$draws()
fit$sampler_diagnostics() # en memoria antes de guardar
f_fit <- file.path(dir_completo, paste0("fit_voto_seg", suf, ".rds"))
saveRDS(list(fit = fit, min = minutos, lv = x$lv), f_fit)
cat("guardado", f_fit, "\n")

td <- fit$sampler_diagnostics(format = "draws_df")
cat("\n== diagnóstico ==\n")
cat("minutos:", round(minutos, 1), "\n")
cat("divergencias:", sum(td$divergent__), " de", nrow(td), "\n")
cat("en max_treedepth (8):", sum(td$treedepth__ >= 8), "\n")
cat("pasos por iteración: mediana", median(td$n_leapfrog__), "\n")
s <- fit$summary(c("alpha", "b_dud", "sd_dud_edad", "sd_dud_rec", "sd_casa", "sd_rec",
                   if (con_ct) "sd_ct", if (con_np && !con_gp) "b_ctx", if (con_gp) c("b_np", "mu_np", "sd_np", "b_gp", "mu_gp", "sd_gp"), if (con_np24) c("b_lp", "sd_lp")))
cat("Rhat máx:", round(max(s$rhat, na.rm = TRUE), 3),
    "  ESS bulk mín:", round(min(s$ess_bulk, na.rm = TRUE)), "\n\n")
s$partido <- x$lv$voto[as.integer(sub(".*\\[(\\d+)\\]$", "\\1", s$variable))]
s$variable <- sub("\\[(\\d+)\\]", "", s$variable)
cat("== b_dud (dudoso frente a seguro, log-odds) y sd de sus interacciones ==\n")
print(as.data.frame(s[s$variable %in% c("b_dud", "sd_dud_edad", "sd_dud_rec"),
                      c("variable", "partido", "mean", "q5", "q95", "rhat", "ess_bulk")]),
      digits = 3, row.names = FALSE)
