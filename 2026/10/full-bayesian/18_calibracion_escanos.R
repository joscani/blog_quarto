# ============================================================================
# FULL BAYESIAN 29-N · 18: calibración por escaño (como Llaneras, El País)
#
# Con los fits del backtest de 13_backtest_conjunto.R (variante principal,
# 26J, 28A, 10N y 23J, encuestas hasta la víspera) repite el reparto
# provincial con la misma semilla y guarda los escaños de cada draw en cada
# provincia. Para cada provincia p, familia f y k = 1..diputados(p):
#   prob = P(escaños_f,p >= k)   (el partido gana su k-ésimo escaño)
#   real = escaños reales_f,p >= k
# Categorías de Llaneras: seguro > 99 %, probable 75–99 %, en juego 25–75 %.
# Añadimos improbable 1–25 % y descartado < 1 % para cerrar la cuenta.
# Por categoría: escaños, cumplidos (observado) y suma de prob (esperado).
#
# Límite: solo PP, PSOE, VOX y SUMAR. El resto de partidos entra con su voto
# real (backtest_eleccion), así que no tienen probabilidades.
#
# Salidas (en 2026/10/full-bayesian/vivo/):
#   calibracion_escanos_detalle.csv  una fila por elección x provincia x familia x k
#   calibracion_escanos.csv          resumen por categoría (total y por elección)
#
# Uso (desde la raíz): Rscript 2026/10/full-bayesian/18_calibracion_escanos.R
# ============================================================================

suppressMessages({
  library(tidyverse)
  library(posterior)
})
source(here::here("2026/10/full-bayesian/11_datos_conjunto.R"))
source(here::here("2026/10/backtest_pipeline.R"))

dir_vivo <- file.path(dir_fb, "vivo")
ids <- c("26j", "28a", "10n", "23j")
sufijo <- "_principal_26j_28a_10n_23j"
b_bt <- 2000
seed_bt <- 4177 # la misma que 13_backtest_conjunto.R

# resultados provinciales de infoelectoral: se bajan una vez y se guardan
# (infoelectoral devolvió HTTP 403 el 2026-11-12 desde la red de trabajo)
f_preps <- file.path(dir_vivo, "preps_backtest.rds")
if (file.exists(f_preps)) {
  preps <- readRDS(f_preps)
} else {
  preps <- preparar_preps()
  saveRDS(preps, f_preps)
}
tau <- extraer_tau_draws(
  readRDS(here::here("2026/10/mod_tau_shock.rds")),
  b = b_bt
)
mapa <- mapa_ccaa_congreso()

# reparto provincial de una elección con su fit guardado (mismo código que
# backtest_conjunto() de 13_backtest_conjunto.R, sin reajustar)
reparto <- function(id) {
  fit <- readRDS(file.path(dir_fb, paste0("fit_conjunto_bt_", id, sufijo, ".rds")))
  dc <- datos_conjunto(fuera = id, corte_dias = 0L)
  Kc <- dc$K[dc$C]
  v <- unclass(fit$draws(
    sprintf("v_obj[%d,%d]", seq_len(Kc), dc$T[dc$C]),
    format = "draws_matrix"
  ))[, seq_len(Kc)]
  colnames(v) <- fams_campana(id)
  e <- unclass(fit$draws("err_new", format = "draws_matrix"))[, 1:4]
  colnames(e) <- grupos_error
  gr <- intersect(grupos_error, colnames(v))

  set.seed(seed_bt)
  s <- sample(nrow(v), b_bt)
  v <- v[s, ]
  e <- e[s, ]
  g <- plogis(qlogis(v[, gr, drop = FALSE]) + e[, gr, drop = FALSE])
  tot <- rowSums(g) + v[, "RESTO"]
  tracked <- 100 * cbind(g / tot, BLOQUE = v[, "RESTO"] / tot)

  el <- elecciones[[which(map_chr(elecciones, "id") == id)]]
  set.seed(seed_bt)
  backtest_eleccion(
    el,
    preps,
    b = b_bt,
    d_ref = preps[[prev_de[[id]]]],
    modo = "shock",
    tau = tau,
    mapa = mapa,
    tracked_ext = tracked
  )
}

# P(escaños >= k) para todas las provincias, familias y k a la vez:
# comparación del array draw x prov x fam con cada k, media sobre draws
prob_escano <- function(res) {
  ep <- res$esc_prov
  kmax <- max(res$real_prov$n_diputados)
  # draw x prov x fam x k
  ge <- outer(ep, seq_len(kmax), `>=`)
  p <- apply(ge, c(2, 3, 4), mean)
  as.data.frame.table(p, responseName = "prob", stringsAsFactors = FALSE) |>
    as_tibble() |>
    set_names(c("codigo_provincia", "familia", "k", "prob")) |>
    mutate(k = as.integer(k)) |>
    inner_join(
      res$real_prov |> distinct(codigo_provincia, n_diputados),
      by = "codigo_provincia"
    ) |>
    filter(k <= n_diputados) |>
    left_join(
      res$real_prov |> select(codigo_provincia, familia, escanos),
      by = c("codigo_provincia", "familia")
    ) |>
    mutate(
      escanos = replace_na(escanos, 0),
      real = escanos >= k,
      eleccion = res$id
    )
}

detalle <- map_dfr(ids, \(id) {
  t0 <- Sys.time()
  res <- reparto(id)
  cat(sprintf(
    "%s: %.1f min\n",
    id,
    as.numeric(difftime(Sys.time(), t0, units = "mins"))
  ))
  prob_escano(res)
}) |>
  mutate(
    categoria = cut(
      prob,
      c(-Inf, 0.01, 0.25, 0.75, 0.99, Inf),
      labels = c("descartado", "improbable", "en juego", "probable", "seguro"),
      right = FALSE
    )
  )
write_csv(detalle, file.path(dir_vivo, "calibracion_escanos_detalle.csv"))

resumir <- \(d) {
  d |>
    summarise(
      escanos = n(),
      esperados = sum(prob),
      cumplidos = sum(real),
      .groups = "drop"
    ) |>
    mutate(
      prob_media = esperados / escanos,
      tasa_real = cumplidos / escanos
    )
}
resumen <- bind_rows(
  detalle |> group_by(categoria) |> resumir() |> mutate(eleccion = "todas"),
  detalle |> group_by(eleccion, categoria) |> resumir()
) |>
  relocate(eleccion)
write_csv(resumen, file.path(dir_vivo, "calibracion_escanos.csv"))
print(resumen, n = Inf)
