# MRP solo con el tracking del Día 10 de 40dB (mrp_cis.stan, sin cambios):
# sin efecto casa ni filas mezcla, porque el tracking trae la provincia y una
# sola casa no separa su sesgo del intercepto. Es el análogo de stan/ajusta_cis.R.
#
# Los datos vienen de track10/03_datos_stan_track.R (datos/datos_track10.rds).
#
# Salidas: track10/datos/fit_stan_<modo>_track10.rds y estim_<modo>_track10.rds.
#
#   Rscript 2026/11/mrp-multiencuesta/track10/04_ajusta_track.R

library(dplyr)
library(cmdstanr)

modo <- "nuts" # prueba | nuts | prior (prior predictive check, sin verosimilitud)

dir_proy <- here::here("2026/11/mrp-multiencuesta")
dir_track <- file.path(dir_proy, "track10", "datos")
stopifnot(modo %in% c("prueba", "nuts", "prior"))

# TRACK10_VAR: "" | ponde | raking (los mismos sufijos que 02_celdas_track.R)
variante <- Sys.getenv("TRACK10_VAR", "")
stopifnot(variante %in% c("", "ponde", "raking"))
suf <- if (variante == "") "" else paste0("_", variante)

x <- readRDS(file.path(dir_track, paste0("datos_track10", suf, ".rds")))
datos <- x$datos
lv <- x$lv
voto_lv <- x$voto_lv
datos$prior_only <- as.integer(modo == "prior")
cat("modo:", modo, "  N:", datos$N, "  filas de participación:", datos$NT, "\n")

f_stan <- file.path(dir_proy, "stan", "mrp_cis.stan")
huella <- digest::digest(list(readLines(f_stan), datos, modo))
f_fit <- file.path(dir_track, paste0("fit_stan_", modo, "_track10", suf, ".rds"))

mod <- cmdstan_model(f_stan)

if (modo == "prior") {
  fit <- mod$sample(
    data = datos,
    seed = 2026,
    chains = 4,
    parallel_chains = 4,
    iter_warmup = 250,
    iter_sampling = 250,
    init = 0,
    refresh = 100
  )
  pm <- as.vector(fit$draws("p_max", format = "draws_matrix"))
  cat("\n== prior: probabilidad del partido más votado en una celda ==\n")
  print(round(quantile(pm, c(0.05, 0.25, 0.5, 0.75, 0.95)), 2))
  v <- fit$draws("v_casa", format = "draws_matrix")
  m <- v[, paste0("v_casa[1,", seq_along(voto_lv), "]"), drop = FALSE]
  cat("\n== prior: voto en España según el tracking (%) ==\n")
  print(
    data.frame(
      partido = voto_lv,
      q05 = round(apply(m, 2, quantile, 0.05), 1),
      mediana = round(apply(m, 2, median), 1),
      q95 = round(apply(m, 2, quantile, 0.95), 1)
    ),
    row.names = FALSE
  )
  quit(save = "no")
}

if (file.exists(f_fit) && identical(readRDS(f_fit)$huella, huella)) {
  cat("modelo y datos sin cambios: cargo", f_fit, "\n")
  fit <- readRDS(f_fit)$fit
} else {
  t0 <- Sys.time()
  fit <- mod$sample(
    data = datos,
    seed = 2026,
    chains = if (modo == "prueba") 1 else 4,
    parallel_chains = 4,
    iter_warmup = if (modo == "prueba") 150 else 1000,
    iter_sampling = if (modo == "prueba") 150 else 1000,
    init = 0,
    adapt_delta = 0.95,
    max_treedepth = 8,
    refresh = if (modo == "prueba") 25 else 100
  )
  cat(
    "\ntiempo de ajuste:",
    round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1),
    "min\n"
  )
  fit$save_object(file.path(dir_track, "tmp_fit.rds"))
  saveRDS(list(fit = fit, huella = huella), f_fit)
  file.remove(file.path(dir_track, "tmp_fit.rds"))
}

# ---------------------------------------------------------------------------
# Diagnóstico y resultados nacionales
# ---------------------------------------------------------------------------

cat("\n== diagnóstico del muestreador ==\n")
print(fit$diagnostic_summary())
td <- fit$sampler_diagnostics(format = "draws_df")
cat(
  "iteraciones en max_treedepth (8):",
  sum(td$treedepth__ >= 8),
  "de",
  nrow(td),
  "\n"
)

sds <- fit$summary(
  variables = c(
    "sd_mes",
    "sd_edad",
    "sd_edu",
    "sd_rec",
    "sd_ccaa",
    "sd_prov",
    "sd_ccaa_rec"
  )
)
cat(
  "\nRhat máximo de las sd:",
  round(max(sds$rhat), 3),
  "  ESS bulk mínimo:",
  round(min(sds$ess_bulk)),
  "\n"
)

v <- fit$draws("v_casa", format = "draws_matrix")
m <- v[, paste0("v_casa[1,", seq_along(voto_lv), "]"), drop = FALSE]
res <- tibble(
  casa = "tracking d10",
  partido = voto_lv,
  mrp = colMeans(m),
  q05 = apply(m, 2, quantile, 0.05),
  q95 = apply(m, 2, quantile, 0.95)
)

cat(
  "\n== MRP con el tracking, 2026-11, si votara todo el mundo (% voto válido) ==\n"
)
print(
  as.data.frame(
    res |>
      select(-q05, -q95) |>
      mutate(across(where(is.numeric), ~ round(.x, 1)))
  ),
  row.names = FALSE
)

cat("\n== participación ==\n")
print(fit$summary(variables = c("part_bruta", "delta")), width = 120)
vp <- fit$draws("v_part", format = "draws_matrix")
m <- vp[, paste0("v_part[1,", seq_along(voto_lv), "]"), drop = FALSE]
res_part <- tibble(
  casa = "tracking d10, con participación",
  partido = voto_lv,
  mrp = colMeans(m),
  q05 = apply(m, 2, quantile, 0.05),
  q95 = apply(m, 2, quantile, 0.95)
)
cat("\n== MRP con participación calibrada al 70,4 % (% voto válido) ==\n")
print(
  as.data.frame(
    res_part |>
      select(-q05, -q95) |>
      mutate(across(where(is.numeric), ~ round(.x, 1)))
  ),
  row.names = FALSE
)
res <- bind_rows(res, res_part)

saveRDS(res, file.path(dir_track, paste0("estim_", modo, "_track10", suf, ".rds")))
cat("\nguardado", paste0("estim_", modo, "_track10", suf, ".rds"), "\n")
