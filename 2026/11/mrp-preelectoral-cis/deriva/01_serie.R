# Serie de la cuota de recuerdo del 23-J dentro de cada bloque en los estudios del CIS
# (2 dic 2026). Entrada del modelo de deriva (02_ajusta.R).
#   izq = PSOE / (PSOE + Sumar); der = VOX / (PP + VOX).
# Recuerdo: RECUERDO1 en el 3420 (postelectoral), RECUVOTOG en el resto. Peso: PESO
# (PESO_V2 en el 3528). Fecha: centro del campo (encuestas_con_partidos_regionales.csv).
# El 3584 (preelectoral) va en la serie, pero 02_ajusta.R no lo usa para ajustar:
# es la encuesta que se quiere corregir.
#
#   Rscript 2026/11/mrp-preelectoral-cis/deriva/01_serie.R
# Salida: deriva/datos/serie_bloques.rds

library(dplyr)
library(haven)

dir_d <- here::here("2026/11/mrp-preelectoral-cis/deriva/datos")
f23j <- as.Date("2023-07-23")

bar <- c(
  `3423` = "2023-10-04", `3427` = "2023-11-03", `3431` = "2023-12-04",
  `3435` = "2024-01-03", `3441` = "2024-02-03", `3450` = "2024-04-02",
  `3463` = "2024-06-03", `3474` = "2024-09-04", `3478` = "2024-10-06",
  `3489` = "2024-12-05", `3496` = "2025-02-03", `3505` = "2025-04-04",
  `3514` = "2025-06-04", `3528` = "2025-10-04", `3536` = "2025-12-03",
  `3546` = "2026-03-04", `3562` = "2026-05-11", `3567` = "2026-06-02",
  `3577` = "2026-09-02", `3582` = "2026-10-03"
)
est <- bind_rows(
  tibble(estudio = "3420", fecha = "2023-09-06", var = "RECUERDO1",
         fichero = "descargas/MD3420/3420.sav", tipo = "postelectoral"),
  tibble(estudio = names(bar), fecha = unname(bar), var = "RECUVOTOG",
         fichero = sprintf("descargas/MD%s/%s.sav", names(bar), names(bar)),
         tipo = "barometro"),
  tibble(estudio = "3571", fecha = "2026-07-03", var = "RECUVOTOG",
         fichero = "2026/10/mrp-raking/datos/MD3571/3571.sav", tipo = "barometro"),
  tibble(estudio = "3584", fecha = "2026-10-18", var = "RECUVOTOG",
         fichero = "descargas/MD3584/3584.sav", tipo = "preelectoral")
) |>
  mutate(fecha = as.Date(fecha), fichero = here::here(fichero)) |>
  arrange(fecha)
stopifnot(file.exists(est$fichero), !anyDuplicated(est$estudio))

cuotas <- function(f, v) {
  d <- read_sav(f, col_select = any_of(c(v, "PESO", "PESO_V2")))
  w <- as.numeric(if ("PESO" %in% names(d)) d$PESO else d$PESO_V2)
  r <- as.character(as_factor(d[[v]]))
  stopifnot(!anyNA(w), all(c("PSOE", "Sumar", "PP", "VOX") %in% r))
  b <- function(a, z) {
    s <- r %in% c(a, z)
    ww <- w[s]
    tibble(p = sum(ww[r[s] == a]) / sum(ww), n = sum(s), n_ef = sum(ww)^2 / sum(ww^2))
  }
  bind_rows(b("PSOE", "Sumar") |> mutate(bloque = "izq"),
            b("VOX", "PP") |> mutate(bloque = "der"))
}

serie <- est |>
  rowwise() |>
  mutate(r = list(cuotas(fichero, var))) |>
  ungroup() |>
  tidyr::unnest(r) |>
  mutate(
    meses = as.numeric(fecha - f23j) / 30.44,
    lg = qlogis(p),
    se = 1 / sqrt(n_ef * p * (1 - p)) # error del logit
  ) |>
  select(estudio, tipo, fecha, meses, bloque, p, n, n_ef, lg, se)

stopifnot(
  nrow(serie) == 2 * nrow(est),
  all(serie$n > 500), all(serie$p > 0.1 & serie$p < 0.9), !anyNA(serie)
)

print(
  serie |>
    transmute(estudio, meses = round(meses, 1), bloque, pct = round(100 * p, 1)) |>
    tidyr::pivot_wider(names_from = bloque, values_from = pct) |>
    as.data.frame(),
  row.names = FALSE
)
saveRDS(serie, file.path(dir_d, "serie_bloques.rds"))
cat("guardado deriva/datos/serie_bloques.rds\n")
