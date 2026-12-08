# Voto en bruto de los jóvenes en Cataluña, por tramo de edad.
#
# Encuesta unida (CIS, 40dB, More in Common, Ateneo del Dato; jun-oct 2026),
# voto + simpatía (voto_sim), SIN ponderar. Base: quien da partido, OTROS o
# BLANCO (fuera los NA: no sabe, no contesta, no votaría).
# Dos tablas: todas las casas y solo el CIS. Solo el CIS ofrece Aliança
# Catalana (AC): en las demás su voto cae en "otro partido".
#
#   Rscript 2026/11/mrp-multiencuesta/completo/40_bruto_jovenes_cataluna.R

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
})
options(width = 150) # que las tablas no se partan en la consola

enc <- readRDS(here::here("2026/11/mrp-multiencuesta/completo/datos/encuestas_completo.rds"))

cat_jov <- enc |>
  filter(ccaa == "Cataluña", !is.na(voto_sim), !is.na(edad)) |>
  mutate(tramo = case_when(edad %in% c("18-20", "21-24", "25-34") ~ as.character(edad),
                           .default = "35+"),
         tramo = factor(tramo, c("18-20", "21-24", "25-34", "35+")),
         partido = droplevels(voto_sim))

tabla_bruto <- function(d, pondera = FALSE) {
  if (!pondera) d$peso <- 1
  # columna 18-34: los tres tramos jóvenes juntos (las mismas entrevistas, otra vez)
  jov <- d |> filter(tramo != "35+") |> mutate(tramo = "18-34")
  d <- bind_rows(mutate(d, tramo = as.character(tramo)), jov) |>
    mutate(tramo = factor(tramo, c("18-20", "21-24", "25-34", "18-34", "35+")))
  # % (ponderado o no) y n = entrevistas sin ponderar, por celda
  pct <- d |>
    summarise(w = sum(peso), n = n(), .by = c(tramo, partido)) |>
    complete(tramo, partido, fill = list(w = 0, n = 0L)) |>
    mutate(pct = 100 * w / sum(w), .by = tramo)
  stopifnot(all(abs(summarise(pct, s = sum(pct), .by = tramo)$s - 100) < 1e-9),
            sum(pct$n) == nrow(d))
  # n = entrevistas; n_ef = tamaño efectivo de Kish, (sum w)^2 / sum w^2
  n_tramo <- d |>
    summarise(n = n(), n_ef = round(sum(peso)^2 / sum(peso^2)), .by = tramo) |>
    arrange(tramo)
  orden <- pct |>
    filter(tramo == "18-34") |>
    arrange(desc(pct)) |>
    pull(partido)
  # celda: "pct (n)"
  ancho <- pct |>
    mutate(celda = sprintf("%5.1f (%d)", pct, n)) |>
    select(partido, tramo, celda) |>
    pivot_wider(names_from = tramo, values_from = celda) |>
    arrange(match(partido, orden)) |>
    mutate(partido = as.character(partido))
  # fila final: total de entrevistas (y n efectivo si se pondera)
  total <- n_tramo |>
    mutate(celda = if (pondera) sprintf("n=%d (ef %d)", n, n_ef) else sprintf("n=%d", n)) |>
    select(tramo, celda) |>
    pivot_wider(names_from = tramo, values_from = celda) |>
    mutate(partido = "TOTAL", .before = 1)
  list(ancho = bind_rows(ancho, total), n = n_tramo)
}

muestra <- function(titulo, d, pondera = FALSE) {
  t <- tabla_bruto(d, pondera)
  cat("\n==", titulo, "==\n")
  cat("celda: % de voto + simpatía", if (pondera) "(ponderado)" else "(sin ponderar)",
      "y, entre paréntesis, entrevistas sin ponderar\n")
  print(as.data.frame(t$ancho), row.names = FALSE, right = TRUE)
}

muestra("Cataluña, todas las casas (% de voto + simpatía, sin ponderar)", cat_jov)
muestra("Cataluña, solo CIS (el único que ofrece AC)", filter(cat_jov, casa == "CIS"))
# PESO de los microdatos del CIS (01_armoniza.R, lee_cis()), media 1 en cada estudio
stopifnot(!anyNA(cat_jov$peso[cat_jov$casa == "CIS"]))
muestra("Cataluña, solo CIS, con la ponderación del CIS (PESO)",
        filter(cat_jov, casa == "CIS"), pondera = TRUE)

# por casa, solo jóvenes 18-34: cuántas entrevistas pone cada una
cat("\n== jóvenes 18-34 por casa (entrevistas con partido) ==\n")
print(cat_jov |> filter(tramo != "35+") |> count(casa, tramo) |>
        pivot_wider(names_from = tramo, values_from = n, values_fill = 0))

# ---- Cataluña frente al resto de España, todos los partidos ----------------------
# % de voto + simpatía (entrevistas entre paréntesis). Los partidos solo catalanes
# (ERC, JUNTS, AC) salen con 0 fuera; los de otras comunidades se agrupan en OTROS_REG.

compara_zonas <- function(d, pondera = FALSE) {
  d <- d |>
    filter(!is.na(voto_sim), !is.na(edad), !is.na(ccaa)) |>
    mutate(peso = if (pondera) peso else 1,
           zona = ifelse(ccaa == "Cataluña", "Cat", "Resto"),
           tramo = case_when(edad == "18-20" ~ "18-20",
                             edad %in% c("21-24", "25-34") ~ "21-34",
                             .default = "35+"),
           partido = as.character(voto_sim),
           partido = ifelse(partido %in% c("BILDU", "PNV", "BNG", "CCA", "AA", "UPN"),
                            "OTROS_REG", partido))
  d <- bind_rows(d, d |> filter(tramo != "35+") |> mutate(tramo = "18-34"))
  cols <- c("Cat 18-20", "Cat 18-34", "Cat 35+", "Resto 18-34", "Resto 35+")
  t <- d |>
    mutate(col = paste(zona, tramo)) |>
    filter(col %in% cols) |>
    summarise(w = sum(peso), n = n(), .by = c(col, partido)) |>
    complete(col, partido, fill = list(w = 0, n = 0L)) |>
    mutate(pct = 100 * w / sum(w), .by = col)
  stopifnot(all(abs(summarise(t, s = sum(pct), .by = col)$s - 100) < 1e-9))
  orden <- t |> filter(col == "Cat 18-34") |> arrange(desc(pct)) |> pull(partido)
  tot <- t |> summarise(n = sum(n), .by = col)
  t |>
    mutate(celda = sprintf("%4.1f (%d)", pct, n)) |>
    select(partido, col, celda) |>
    pivot_wider(names_from = col, values_from = celda) |>
    arrange(match(partido, orden)) |>
    select(partido, all_of(cols)) |>
    bind_rows(tot |> mutate(celda = paste0("n=", n)) |> select(col, celda) |>
                pivot_wider(names_from = col, values_from = celda) |>
                mutate(partido = "TOTAL") |> select(partido, all_of(cols)))
}

cat("\n== Cataluña vs resto, todas las casas, sin ponderar ==\n")
print(as.data.frame(compara_zonas(enc)), row.names = FALSE, right = TRUE)
cat("\n== Cataluña vs resto, solo CIS, con su PESO ==\n")
print(as.data.frame(compara_zonas(filter(enc, casa == "CIS"), pondera = TRUE)), row.names = FALSE, right = TRUE)
