# Deriva del recuerdo de voto del 23-J en el CIS, dentro de cada bloque.
#   deriva = logit(cuota declarada en 2026) - logit(cuota declarada en sep 2023)
# cuota izq = PSOE / (PSOE + Sumar); cuota der = VOX / (PP + VOX).
# 2023: CIS 3420 (postelectoral, campo 1-12 sep 2023, RECUERDO1).
# 2026: CIS 3567, 3571, 3577, 3582 (RECUVOTOG), media de sus logits.
# Todo con el peso PESO de cada estudio.
#
# Error: binomial con n efectiva de Kish para cada estudio; en 2026 se usa el
# mayor entre el error binomial de la media y la dispersión entre estudios
# (sd / sqrt(4)). Más un error de transporte CIS -> 40dB (SD_TRANSPORTE,
# por defecto 0,10 en logit): supuesto, no estimado.
#
# Salida: track10/datos/deriva_cis.rds
#
#   Rscript 2026/11/mrp-multiencuesta/track10/11_deriva_cis.R

library(dplyr)
library(haven)

sd_transporte <- as.numeric(Sys.getenv("SD_TRANSPORTE", "0.10"))
dir_track <- here::here("2026/11/mrp-multiencuesta/track10/datos")

estudios <- tibble::tribble(
  ~estudio , ~anio , ~var        , ~fichero                                       ,
  "3420"   , 2023  , "RECUERDO1" , "descargas/MD3420/3420.sav"                    ,
  "3567"   , 2026  , "RECUVOTOG" , "descargas/MD3567/3567.sav"                    ,
  "3571"   , 2026  , "RECUVOTOG" , "2026/10/mrp-raking/datos/MD3571/3571.sav"     ,
  "3577"   , 2026  , "RECUVOTOG" , "descargas/MD3577/3577.sav"                    ,
  "3582"   , 2026  , "RECUVOTOG" , "descargas/MD3582/3582.sav"
)

cuotas <- function(f, v) {
  d <- read_sav(here::here(f), col_select = all_of(c(v, "PESO")))
  r <- as.character(as_factor(d[[v]]))
  w <- as.numeric(d$PESO)
  bloque <- function(a, b) {
    sel <- r %in% c(a, b)
    ww <- w[sel]
    tibble(
      p = sum(ww[r[sel] == a]) / sum(ww),
      n_ef = sum(ww)^2 / sum(ww^2),
      n = sum(sel)
    )
  }
  bind_rows(
    bloque("PSOE", "Sumar") |> mutate(bloque = "izq"),
    bloque("VOX", "PP") |> mutate(bloque = "der")
  )
}

c_est <- estudios |>
  rowwise() |>
  mutate(res = list(cuotas(fichero, var))) |>
  ungroup() |>
  tidyr::unnest(res) |>
  mutate(
    lg = qlogis(p),
    se = 1 / sqrt(n_ef * p * (1 - p)) # error del logit
  )
# las etiquetas casan: ningún bloque vacío
stopifnot(all(c_est$n > 500), all(c_est$p > 0 & c_est$p < 1))

cat("== cuota declarada dentro del bloque (%), por estudio ==\n")
print(
  c_est |>
    transmute(estudio, bloque, pct = round(100 * p, 1), n, n_ef = round(n_ef)) |>
    as.data.frame(),
  row.names = FALSE
)

deriva <- c_est |>
  summarise(
    lg23 = lg[anio == 2023],
    se23 = se[anio == 2023],
    lg26 = mean(lg[anio == 2026]),
    se26 = max(
      sqrt(sum(se[anio == 2026]^2)) / sum(anio == 2026),
      sd(lg[anio == 2026]) / sqrt(sum(anio == 2026))
    ),
    .by = bloque
  ) |>
  mutate(
    deriva = lg26 - lg23,
    se_datos = sqrt(se23^2 + se26^2),
    sd_prior = sqrt(se_datos^2 + sd_transporte^2)
  )
stopifnot(nrow(deriva) == 2, !anyNA(deriva))

cat("\n== deriva (logit 2026 - logit sep 2023) ==\n")
print(
  deriva |>
    transmute(
      bloque,
      pct23 = round(100 * plogis(lg23), 1),
      pct26 = round(100 * plogis(lg26), 1),
      deriva = round(deriva, 3),
      se_datos = round(se_datos, 3),
      sd_prior = round(sd_prior, 3)
    ) |>
    as.data.frame(),
  row.names = FALSE
)

saveRDS(
  list(deriva = deriva, estudios = c_est, sd_transporte = sd_transporte),
  file.path(dir_track, "deriva_cis.rds")
)
cat("\nguardado track10/datos/deriva_cis.rds\n")
