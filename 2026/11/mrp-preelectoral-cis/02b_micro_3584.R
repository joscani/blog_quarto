# Lee los microdatos del 3584, los compara con el avance y guarda datos/micro_3584.rds.
#
# Comprobación: voto + simpatía ponderado con PESO (VOTOSIMG) frente a la P5aR
# del avance (hoja Nacional y por provincia). La base de la P5aR excluye el
# voto en blanco (comprobado: n = 40.038 en el avance).
#
#   Rscript 2026/11/mrp-preelectoral-cis/02b_micro_3584.R

suppressMessages(library(dplyr))
source("2026/11/mrp-preelectoral-cis/02_lee_3584.R")

d <- lee_3584("descargas/MD3584/3584.sav")
stopifnot(nrow(d) == 45074, !anyNA(d$prov), !anyNA(d$peso))

# Etiqueta del avance -> partidos_29n (UPN-PP se compara aparte: va a PP)
a <- readRDS("2026/11/mrp-preelectoral-cis/datos/avance_3584.rds") |>
  filter(pregunta == "5aR", tipo == "marginal") |>
  mutate(partido = unname(etiquetas_3584[categoria]))

# Nacional, sin blancos ni UPN-PP (que en el microdato va dentro de PP)
mic <- d |>
  filter(!is.na(voto_sim), voto_sim != "BLANCO") |>
  count(voto_sim, wt = peso) |>
  mutate(pct_micro = 100 * n / sum(n)) |>
  select(partido = voto_sim, pct_micro) |>
  mutate(partido = as.character(partido))

av_nac <- a |>
  filter(hoja == "Nacional") |>
  mutate(partido = ifelse(is.na(partido) | categoria == "UPN-PP", ifelse(categoria == "UPN-PP", "PP", "OTROS"), partido)) |>
  count(partido, wt = pct, name = "pct_avance")

comp <- full_join(mic, av_nac, by = "partido") |>
  mutate(dif = pct_micro - pct_avance) |>
  arrange(desc(pct_avance))
print(comp, n = 30)
stopifnot(max(abs(comp$dif), na.rm = TRUE) < 0.05)
cat("OK: voto + simpatía nacional coincide con la P5aR del avance (|dif| < 0,05 puntos)\n")

# Por provincia: PSOE, PP y VOX frente a la hoja "Provincia" del avance (cruce
# P5aR x provincia). Se calcula con PESO y con PESOPROV para ver cuál usa el avance.
av_prov <- readRDS("2026/11/mrp-preelectoral-cis/datos/avance_3584.rds") |>
  filter(pregunta == "5aR", hoja == "Provincia", categoria %in% c("PSOE", "PP", "VOX")) |>
  inner_join(prov_tab |> select(prov, columna = nombre_avance), by = "columna") |>
  select(prov, partido = categoria, pct_avance = pct)
mic_prov <- d |>
  filter(!is.na(voto_sim), voto_sim != "BLANCO") |>
  mutate(partido = as.character(voto_sim)) |>
  group_by(prov) |>
  mutate(t_peso = sum(peso), t_pprov = sum(pesoprov)) |>
  group_by(prov, partido) |>
  summarise(peso = 100 * sum(peso) / first(t_peso), pesoprov = 100 * sum(pesoprov) / first(t_pprov), .groups = "drop")
# Navarra: el avance da el PP como UPN-PP; aquí UPN-PP ya está en PP
cp <- inner_join(mic_prov, av_prov, by = c("prov", "partido")) |>
  filter(!(prov == 31 & partido == "PP")) |>
  mutate(dif_peso = peso - pct_avance, dif_pesoprov = pesoprov - pct_avance)
cat("\nprovincias comparadas:", n_distinct(cp$prov), "\n")
cat("|dif| máx. con PESO:", round(max(abs(cp$dif_peso)), 3), " con PESOPROV:", round(max(abs(cp$dif_pesoprov)), 3), "\n")
# El avance provincial usa PESOPROV (comprobado en Cuenca: PP 33,39 / PSOE 35,15)
print(cp |> arrange(desc(abs(dif_pesoprov))) |> head(6))
# Tolerancia 0,5: Málaga, Girona y Tenerife difieren hasta 0,33 puntos con la
# misma base (±0,4 personas ponderadas). Deducido, sin comprobar: el avance (12 nov)
# salió de una versión anterior del fichero (microdatos del 20 nov).
stopifnot(n_distinct(cp$prov) == 52, max(abs(cp$dif_pesoprov)) < 0.5, median(abs(cp$dif_pesoprov)) < 0.05)
cat("OK: PSOE, PP y VOX por provincia coinciden con el avance (PESOPROV, sin blancos)\n\n")

saveRDS(d, "2026/11/mrp-preelectoral-cis/datos/micro_3584.rds")
cat("guardado: 2026/11/mrp-preelectoral-cis/datos/micro_3584.rds\n")
