# Votos reales del 29-N por provincia y categoría del ajuste.
#
# Fuente: votomunicipal.es/datos/ (recuento provisional del Ministerio del
# Interior al 100 %, sin CERA). Ficheros en descargas/votomunicipal_29n/:
#   congreso-202611-municipios.csv  (censo, votantes, válidos, blancos, nulos)
#   congreso-202611-votos.csv       (votos por municipio y candidatura)
# Infoelectoral da HTTP 403 desde esta red (6 dic 2026).
#
# Salidas (en datos/):
#   votos_29n_prov.rds     cod, provincia, categoria, votos (válidos = candidaturas + blanco)
#   resumen_29n_prov.rds   cod, provincia, censo, votantes, validos, participacion
#
#   Rscript 2026/12/ajuste-voto-real/01_resultados_29n.R

library(dplyr)
library(tidyr)
library(readr)

dir_post <- here::here("2026/12/ajuste-voto-real")
dir_datos <- file.path(dir_post, "datos")
dir.create(dir_datos, showWarnings = FALSE)
source(file.path(dir_post, "00_categorias.R"))

f <- function(x) here::here("descargas/votomunicipal_29n", x)
lee <- function(x) read_delim(f(x), delim = ";", locale = locale(decimal_mark = ","), show_col_types = FALSE)
mun <- lee("congreso-202611-municipios.csv")
vot <- lee("congreso-202611-votos.csv")

stopifnot(
  nrow(mun) == 8131,
  n_distinct(mun$cod_provincia) == 52,
  sum(vot$votos) == sum(mun$votos_candidaturas),
  all(mun$validos == mun$votos_candidaturas + mun$blanco)
)

resumen <- mun |>
  summarise(across(c(censo, votantes, validos, blanco), sum), .by = c(cod_provincia, provincia)) |>
  transmute(cod = as.integer(cod_provincia), provincia, censo, votantes, validos,
            participacion = votantes / censo, blanco)

votos <- vot |>
  mutate(categoria = cat_real(siglas_cabecera_nacional)) |>
  summarise(votos = sum(votos), .by = c(cod_provincia, categoria)) |>
  mutate(cod = as.integer(cod_provincia), .keep = "unused") |>
  bind_rows(resumen |> transmute(cod, categoria = "BLANCO", votos = blanco)) |>
  complete(cod, categoria = cats_ajuste, fill = list(votos = 0)) |>
  left_join(resumen |> select(cod, provincia), by = "cod") |>
  select(cod, provincia, categoria, votos) |>
  arrange(cod, match(categoria, cats_ajuste))

# ---- comprobaciones ---------------------------------------------------------------
presente <- function(cat) votos |> filter(categoria == cat, votos > 0) |> pull(provincia)
cuadra <- votos |> summarise(v = sum(votos), .by = cod) |> inner_join(resumen, by = "cod")
stopifnot(
  all(cats_ajuste %in% votos$categoria),
  !anyNA(votos),
  all(cuadra$v == cuadra$validos),                    # candidaturas + blanco = válidos
  sum(votos$votos) == sum(mun$validos),
  length(presente("PODEMOS")) == 40,                  # fuera de Cataluña, CV, Baleares, Canarias, Ceuta, Melilla
  length(presente("FRENTES")) == 49,                  # todas salvo Teruel, Ceuta y Melilla
  !any(c("Teruel", "Ceuta", "Melilla") %in% presente("FRENTES")),
  identical(sort(presente("CCA")), c("Las Palmas", "Santa Cruz de Tenerife")),
  setequal(presente("AA"), c("Almería", "Cádiz", "Córdoba", "Granada", "Huelva", "Jaén", "Málaga", "Sevilla"))
)

# Recálculo independiente desde el JSON (otra vía del mismo fichero de origen)
j <- jsonlite::fromJSON(f("congreso-202611.json"), simplifyVector = FALSE)
validos_json <- vapply(j$provincias, \(p) p$validos, numeric(1))
stopifnot(all(validos_json[sprintf("%02d", resumen$cod)] == resumen$validos))

saveRDS(votos, file.path(dir_datos, "votos_29n_prov.rds"))
saveRDS(resumen |> select(-blanco), file.path(dir_datos, "resumen_29n_prov.rds"))

nac <- votos |>
  summarise(votos = sum(votos), .by = categoria) |>
  mutate(pct = round(100 * votos / sum(votos), 2))
print(as.data.frame(nac))
cat("Participación:", round(100 * sum(resumen$votantes) / sum(resumen$censo), 2), "%\n")
