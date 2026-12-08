# MRP del tracking 40dB Día 10 con recuerdo LATENTE dentro de los bloques
# (track10/stan/mrp_cis_rl.stan). Idea de Kiko Llaneras (ponderar por bloques)
# escrita como modelo de medida:
#   - un votante de SUMAR del 23-J que hoy vota PSOE dice "PSOE" con
#     probabilidad m_izq; uno del PP que hoy vota VOX dice "VOX" con m_der;
#   - supuesto que identifica m: en cada celda prov x sexo x edad x edu, la
#     mezcla verdadera dentro del bloque es la de la tabla de población.
# Mismas celdas y tabla que el ajuste base (03_datos_stan_track.R, sin pesar),
# para comparar con fit_stan_nuts_track10.rds.
#
# Salidas: track10/datos/fit_stan_<modo>_track10_rl.rds,
#          track10/recuerdo_latente_track10.csv (voto y transiciones)
#
#   RL_MODO=prueba Rscript 2026/11/mrp-multiencuesta/track10/10_recuerdo_latente.R
#   RL_MODO=nuts   Rscript 2026/11/mrp-multiencuesta/track10/10_recuerdo_latente.R

library(dplyr)
library(tidyr)
library(readr)
library(cmdstanr)

modo <- Sys.getenv("RL_MODO", "prueba")
stopifnot(modo %in% c("prueba", "nuts"))
# RL_DERIVA=1: variante con selección dentro del bloque y prior de la deriva
# del CIS (stan/mrp_cis_rld.stan; datos de 11_deriva_cis.R). Sufijo _rld.
con_deriva <- Sys.getenv("RL_DERIVA", "0") == "1"
suf_rl <- if (con_deriva) "_rld" else "_rl"

dir_proy <- here::here("2026/11/mrp-multiencuesta")
dir_track <- file.path(dir_proy, "track10", "datos")

x <- readRDS(file.path(dir_track, "datos_track10.rds"))
datos <- x$datos
lv <- x$lv
voto_lv <- x$voto_lv
celdas <- readRDS(file.path(dir_track, "celdas_voto_track.rds"))
tabla <- readRDS(file.path(dir_proy, "datos", "tabla_post_prov.rds"))
stopifnot(nrow(celdas) == datos$N, all(datos$rec == match(celdas$rec, lv$rec)))

# ---------------------------------------------------------------------------
# Datos del recuerdo latente
# ---------------------------------------------------------------------------

# población de la celda de cada fila para un recuerdo dado
n_tabla <- function(r) {
  tabla[cbind(
    as.character(celdas$prov),
    as.character(celdas$sexo),
    as.character(celdas$edad),
    as.character(celdas$edu),
    r
  )]
}
N_psoe <- n_tabla("PSOE")
N_sumar <- n_tabla("SUMAR")
N_pp <- n_tabla("PP")
N_vox <- n_tabla("VOX")

en_izq <- celdas$rec %in% c("PSOE", "SUMAR")
# Santa Cruz de Tenerife: VOX no se presentó el 23-J (N_vox = 0); allí el
# bloque der queda sin latente (como el modelo base)
en_der <- celdas$rec %in% c("PP", "VOX") & N_vox > 0
cat("filas PP/VOX sin latente (VOX no se presentó):",
    sum(celdas$rec %in% c("PP", "VOX") & N_vox == 0), "\n")
# las filas de cada bloque tienen población de los dos partidos en su celda
stopifnot(
  all(N_psoe[en_izq] > 0),
  all(N_sumar[en_izq] > 0),
  all(N_pp[en_der] > 0),
  all(N_vox[en_der] > 0)
)
rho_i <- ifelse(en_izq, N_sumar / N_psoe, 1)
rho_d <- ifelse(en_der, N_pp / N_vox, 1)

# celdas g = prov x sexo x edad x edu: cuántos del bloque declaran PSOE (VOX)
celdas$fila <- seq_len(nrow(celdas))
celdas$g <- paste(celdas$prov, celdas$sexo, celdas$edad, celdas$edu)
gi <- celdas |>
  filter(en_izq) |>
  summarise(
    fila = first(fila),
    psoe = sum(n[rec == "PSOE"]),
    bloque = sum(n),
    .by = g
  )
gd <- celdas |>
  filter(en_der) |>
  summarise(
    fila = first(fila),
    vox = sum(n[rec == "VOX"]),
    bloque = sum(n),
    .by = g
  )

datos_rl <- c(
  datos,
  list(
    r_psoe = match("PSOE", lv$rec),
    r_sumar = match("SUMAR", lv$rec),
    r_pp = match("PP", lv$rec),
    r_vox = match("VOX", lv$rec),
    j_psoe = match("PSOE", voto_lv),
    j_vox = match("VOX", voto_lv),
    rho_i = rho_i,
    rho_d = rho_d,
    lat_i = as.integer(en_izq),
    lat_d = as.integer(en_der),
    G_i = nrow(gi),
    gi_fila = gi$fila,
    gi_psoe = gi$psoe,
    gi_bloque = gi$bloque,
    G_d = nrow(gd),
    gd_fila = gd$fila,
    gd_vox = gd$vox,
    gd_bloque = gd$bloque,
    a_m = 1,
    b_m = 1
  )
)
if (con_deriva) {
  der <- readRDS(file.path(dir_track, "deriva_cis.rds"))$deriva
  datos_rl$d_izq <- der$deriva[der$bloque == "izq"]
  datos_rl$sd_izq <- der$sd_prior[der$bloque == "izq"]
  datos_rl$d_der <- der$deriva[der$bloque == "der"]
  datos_rl$sd_der <- der$sd_prior[der$bloque == "der"]
  cat("prior de la deriva: izq", round(datos_rl$d_izq, 3), "sd", round(datos_rl$sd_izq, 3),
      " der", round(datos_rl$d_der, 3), "sd", round(datos_rl$sd_der, 3), "\n")
}

cat("modo:", modo, " filas:", datos$N, " celdas izq:", nrow(gi),
    " celdas der:", nrow(gd), "\n")
cat("declaran PSOE en el bloque izq:", sum(gi$psoe), "/", sum(gi$bloque),
    " población (mismas celdas, media de rho):",
    round(100 * sum(gi$bloque / (1 + rho_i[gi$fila])) / sum(gi$bloque), 1),
    "% PSOE\n")
cat("declaran VOX en el bloque der:", sum(gd$vox), "/", sum(gd$bloque),
    " población:",
    round(100 * sum(gd$bloque / (1 + rho_d[gd$fila])) / sum(gd$bloque), 1),
    "% VOX\n")

# ---------------------------------------------------------------------------
# Ajuste
# ---------------------------------------------------------------------------

f_stan <- file.path(
  dir_proy, "track10", "stan",
  if (con_deriva) "mrp_cis_rld.stan" else "mrp_cis_rl.stan"
)
f_fit <- file.path(dir_track, paste0("fit_stan_", modo, "_track10", suf_rl, ".rds"))
huella <- digest::digest(list(readLines(f_stan), datos_rl, modo))
mod <- cmdstan_model(f_stan)

if (file.exists(f_fit) && identical(readRDS(f_fit)$huella, huella)) {
  cat("modelo y datos sin cambios: cargo", f_fit, "\n")
  fit <- readRDS(f_fit)$fit
} else {
  t0 <- Sys.time()
  fit <- mod$sample(
    data = datos_rl,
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
  cat("\ntiempo de ajuste:",
      round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "min\n")
  fit$draws()
  try(fit$sampler_diagnostics(), silent = TRUE)
  saveRDS(list(fit = fit, huella = huella), f_fit)
}

# ---------------------------------------------------------------------------
# Resultados
# ---------------------------------------------------------------------------

cat("\n== diagnóstico ==\n")
print(fit$diagnostic_summary())
s <- fit$summary(variables = c("m_izq", "m_der", "sd_rec", "sd_ccaa_rec",
                                if (con_deriva) c("s_izq", "s_der")))
cat("Rhat máx:", round(max(s$rhat, na.rm = TRUE), 3),
    " ESS bulk mín:", round(min(s$ess_bulk, na.rm = TRUE)), "\n")
cat("\n== probabilidad de declarar el otro partido del bloque ==\n")
print(fit$summary(variables = c("m_izq", "m_der", if (con_deriva) c("s_izq", "s_der")),
                  "mean", ~ quantile(.x, c(0.05, 0.95))))

resumen <- function(f, var, filas = NULL) {
  dm <- f$draws(var, format = "draws_matrix")
  tibble(
    nombre = colnames(dm),
    media = colMeans(dm),
    q05 = apply(dm, 2, quantile, 0.05),
    q95 = apply(dm, 2, quantile, 0.95)
  )
}

# voto: base (recuerdo declarado = verdadero) frente a latente
fit_base <- readRDS(file.path(dir_track, "fit_stan_nuts_track10.rds"))$fit
v_rl <- resumen(fit, "v_casa") |> mutate(partido = voto_lv)
v_base <- resumen(fit_base, "v_casa") |> mutate(partido = voto_lv)
voto <- v_base |>
  select(partido, base = media) |>
  left_join(
    v_rl |> select(partido, latente = media, lat_q05 = q05, lat_q95 = q95),
    by = "partido"
  ) |>
  mutate(dif = latente - base)
stopifnot(abs(sum(voto$base) - 100) < 1e-6, abs(sum(voto$latente) - 100) < 1e-6)
cat("\n== voto válido en España, si votara todo el mundo (%) ==\n")
print(as.data.frame(voto |> mutate(across(where(is.numeric), ~ round(.x, 1)))),
      row.names = FALSE)

# transiciones del recuerdo verdadero (solo en el latente)
tr <- resumen(fit, "trans") |>
  mutate(
    r = lv$rec[as.integer(sub("trans\\[(\\d+),.*", "\\1", nombre))],
    j = voto_lv[as.integer(sub(".*,(\\d+)\\]", "\\1", nombre))]
  ) |>
  filter(r %in% c("PSOE", "SUMAR", "PP", "VOX"), j %in% c("PP", "PSOE", "VOX", "SUMAR", "PODEMOS"))
cat("\n== transiciones (latente): % del voto válido de cada recuerdo verdadero ==\n")
print(
  tr |>
    transmute(r, j, pct = sprintf("%.1f [%.1f-%.1f]", media, q05, q95)) |>
    pivot_wider(names_from = j, values_from = pct) |>
    as.data.frame(),
  row.names = FALSE
)

write_csv(
  bind_rows(
    voto |> mutate(tipo = "voto"),
    tr |> transmute(tipo = "transicion", partido = paste(r, "->", j),
                    latente = media, lat_q05 = q05, lat_q95 = q95)
  ),
  file.path(dir_proy, "track10", paste0("recuerdo_latente_track10", suf_rl, ".csv"))
)
cat("\nguardado", paste0("track10/recuerdo_latente_track10", suf_rl, ".csv"), "\n")
