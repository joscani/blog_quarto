# Postmortem nacional del modelo conjunto (full bayesian / tracker) frente al
# resultado real del 29-N (elección del 29 nov 2026).
#
# Compara, para cada familia del modelo:
#   - Voto: la distribución del pronóstico (conjunto_sim.rds$shares: voto del
#     día E del modelo + error del consenso, 6.000 draws del ajuste del
#     23-nov) y el voto latente sin error (conjunto_tendencia.csv, semana 78)
#     con el resultado provisional (El País, 99,9 % escrutado, sobre válidos).
#   - Escaños: los draws de conjunto_sim.rds frente a los escaños reales
#     provisionales (eldiario.es; El País agrupa UPN-PP con el PP: 132 + 2).
# Métricas: error del pronóstico (real - mediana), dónde cae el real en la
# predictiva (P(pronóstico <= real)), cobertura del IC90 de voto y de escaños,
# y los sucesos de mayoría. Más la evolución del tracker (historico_pronostico).
#
# Límites: los reales son provisionales (el escrutinio definitivo cierra el
# 4-7 dic y los escaños de CC o la partición PP/UPN-PP pueden moverse; El País
# y eldiario.es discrepan en Podemos: 1,6 frente a 0,3; se usa El País y queda
# documentado). El grupo SUMAR del modelo equivale a los "Frentes" de El País
# (FA y coaliciones con Compromís, Ara Més y UPC). La base de los % reales es
# válidos; el modelo normaliza sobre el total de familias.
#
# Salidas: vivo/postmortem_nacional.csv, vivo/postmortem_nacional_escanos.csv,
#          vivo/postmortem_evolucion.csv
#   Rscript 2026/10/full-bayesian/21_postmortem_nacional.R

suppressMessages({
  library(dplyr)
  library(tidyr)
  library(readr)
})
dir_fb <- here::here("2026/10/full-bayesian")
vivo <- file.path(dir_fb, "vivo")

sim <- readRDS(file.path(vivo, "conjunto_sim.rds"))
stopifnot(sim$con_error, identical(nrow(sim$draws), as.integer(sim$n_draws)))
shares <- as.data.frame(sim$shares)
d <- as.data.frame(sim$draws[, -1])

# ---- resultado real (provisional) ------------------------------------------------
real_voto <- tribble(
  ~familia  , ~real , ~fuente                                              ,
  "PP"      , 33.0  , "El País 30-nov (99,9%; eldiario: 32,9)"             ,
  "PSOE"    , 28.9  , "El País 30-nov"                                     ,
  "VOX"     , 16.1  , "El País 30-nov (eldiario: 16,3)"                    ,
  "SUMAR"   ,  6.7  , "El País 30-nov (Frentes: FA+Compromís+Ara Més+UPC)" ,
  "PODEMOS" ,  1.6  , "El País 30-nov (eldiario: 0,3)"                     ,
  "SALF"    ,  0.3  , "El País 30-nov"
)
real_esc <- tribble(
  ~partido   , ~real , ~fuente                                     ,
  "PP"       ,   134 , "El País (eldiario: PP 132 + UPN-PP 2)"     ,
  "PSOE"     ,   116 , "eldiario.es"                               ,
  "VOX"      ,    52 , "eldiario.es"                               ,
  "SUMAR"    ,    13 , "eldiario.es (FA 10 + Compromís 3)"         ,
  "PODEMOS"  ,     0 , "eldiario.es"                               ,
  "SALF"     ,     0 , "eldiario.es"                               ,
  "Junts"    ,     5 , "eldiario.es"                               ,
  "ERC"      ,    11 , "eldiario.es"                               ,
  "PNV"      ,     3 , "eldiario.es"                               ,
  "EH Bildu" ,     7 , "eldiario.es"                               ,
  "BNG"      ,     3 , "eldiario.es"                               ,
  "CC"       ,     2 , "eldiario.es"                               ,
  "AA"       ,     4 , "eldiario.es"                               ,
  "UPN"      ,     0 , "la candidatura PP-UPN va con el PP"        ,
  "RESTO"    ,     0 , "residuo (sin escaños de resto por fuente)"
)

# ---- voto ------------------------------------------------------------------------
lat <- read_csv(
  file.path(vivo, "conjunto_tendencia.csv"),
  show_col_types = FALSE
) |>
  filter(semana == max(semana)) |>
  select(partido, lat_q05 = q05, lat_q50 = mediana, lat_q95 = q95)

voto <- bind_rows(lapply(names(shares), function(p) {
  s <- shares[[p]]
  r <- real_voto$real[match(p, real_voto$familia)]
  if (is.na(r)) {
    return(NULL)
  }
  tibble(
    partido = p,
    media = mean(s),
    q05 = unname(quantile(s, .05)),
    q50 = unname(median(s)),
    q95 = unname(quantile(s, .95)),
    real = r,
    fuente = real_voto$fuente[match(p, real_voto$familia)],
    error = real - q50,
    p_pred_menor_real = mean(s <= real),
    dentro90 = real >= q05 && real <= q95
  ) |>
    left_join(lat, by = c("partido" = "partido"))
}))
cat("== VOTO: pronóstico (con error) frente a real ==\n")
print(
  voto |>
    mutate(across(where(is.numeric), ~ round(.x, 2))) |>
    select(
      partido,
      latente = lat_q50,
      q05,
      q50,
      q95,
      real,
      error,
      p_pred_menor_real,
      dentro90
    ) |>
    mutate(
      across(c(latente, q05, q50, q95, real, error), ~ round(.x, 1)),
      p_pred_menor_real = round(p_pred_menor_real, 2)
    ),
  n = Inf
)
write_csv(voto, file.path(vivo, "postmortem_nacional.csv"))

cat(
  "\nError medio absoluto del pronóstico (voto, pp):",
  round(mean(abs(voto$error)), 2),
  "\n"
)
cat(
  "Error medio absoluto del voto latente (sin error):",
  round(mean(abs(voto$real - voto$lat_q50)), 2),
  "\n"
)

# bloques
derecha <- shares$PP + shares$VOX
izq_mod <- shares$PSOE + shares$SUMAR + shares$PODEMOS
cat("\n== Bloques ==\n")
cat(sprintf(
  "PP+VOX: pronóstico %.1f [%.1f-%.1f] frente a real 49,1\n",
  median(derecha),
  quantile(derecha, .05),
  quantile(derecha, .95)
))
# ventaja en votos; el real de El País (+11,2) mete a AA en la izquierda y el
# modelo la lleva en RESTO: la ventaja del modelo sale algo más alta por eso
cat(sprintf(
  "Ventaja PP+VOX sobre PSOE+SUMAR+POD (sin AA): modelo %.1f frente a real +11,2\n",
  median(derecha - izq_mod)
))

# ---- escaños ----------------------------------------------------------------------
esc <- bind_rows(lapply(names(d), function(p) {
  s <- d[[p]]
  r <- real_esc$real[match(p, real_esc$partido)]
  tibble(
    partido = p,
    q05 = unname(quantile(s, .05)),
    q50 = unname(median(s)),
    q95 = unname(quantile(s, .95)),
    real = r,
    fuente = real_esc$fuente[match(p, real_esc$partido)],
    error = real - q50,
    p_pred_menor_real = mean(s <= real),
    dentro90 = real >= q05 && real <= q95
  )
}))
cat("\n== ESCAÑOS: pronóstico frente a real (provisional) ==\n")
print(
  esc |>
    transmute(
      partido,
      x = sprintf(
        "%g [%g-%g] frente a %g%s",
        q50,
        q05,
        q95,
        real,
        ifelse(dentro90, "", " FUERA")
      )
    ) |>
    as.data.frame(),
  row.names = FALSE
)
write_csv(esc, file.path(vivo, "postmortem_nacional_escanos.csv"))
cat(
  "\nCobertura del IC90 de escaños:",
  sum(esc$dentro90),
  "de",
  nrow(esc),
  "familias\n"
)

# ---- sucesos ----------------------------------------------------------------------
may <- read_csv(
  file.path(vivo, "conjunto_mayorias.csv"),
  show_col_types = FALSE
) |>
  mutate(ocurrio = c(FALSE, TRUE, FALSE)) # PP solo no; PP+VOX sí; izquierda no
cat("\n== Sucesos ==\n")
print(
  may |> transmute(suceso = escenario, prob = round(prob, 3), ocurrio),
  n = Inf
)
cat(sprintf(
  "P(PP > PSOE en escaños): %.1f%% (ocurrió)\n",
  100 * mean(d$PP > d$PSOE)
))
cat(sprintf(
  "P(PP > PSOE en voto): %.1f%% (ocurrió: 33,0 frente a 28,9)\n",
  100 * mean(shares$PP > shares$PSOE)
))

# ---- evolución del tracker --------------------------------------------------------
hist <- read_csv(
  file.path(vivo, "historico_pronostico.csv"),
  show_col_types = FALSE
) |>
  group_by(fecha_actualizacion, encuestas_hasta) |>
  summarise(
    p_ppvox = first(p_pp_vox_176),
    p_izq = first(p_izquierda_176),
    pp = mediana[partido == "PP"],
    psoe = mediana[partido == "PSOE"],
    vox = mediana[partido == "VOX"],
    .groups = "drop"
  )
cruce <- function(x, nivel) {
  k <- which(x > nivel)[1]
  if (is.na(k)) NA else hist$fecha_actualizacion[k]
}
evo <- hist |>
  mutate(
    primera_vez_ppvox_50 = cruce(p_ppvox, 0.5),
    primera_vez_ppvox_90 = cruce(p_ppvox, 0.9),
    ultima_vez_izq_50 = max(hist$fecha_actualizacion[p_izq > 0.5])
  )
cat("\n== Evolución del tracker ==\n")
print(
  evo |> mutate(across(where(is.numeric), ~ round(.x, 0))),
  n = Inf,
  row.names = FALSE
)
write_csv(hist, file.path(vivo, "postmortem_evolucion.csv"))
cat(
  "\nguardados vivo/postmortem_nacional{,_escanos,_evolucion}.csv\n",
  sep = ""
)
