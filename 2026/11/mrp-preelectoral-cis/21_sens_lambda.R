# Sensibilidad a la ponderación parcial por recuerdo (1 dic 2026).
#
# Paso 1 (MODO_21=partic): para la tabla con LAMBDA (01b_tabla_3584.R) escribe
#   datos/participacion_3584_lamXXX.rds = participacion_3584.rds con la N de la
#   tabla nueva (pi no depende de la tabla: el modelo de 10_participacion.R se
#   ajusta solo con las entrevistas).
# Paso 2 (MODO_21=compara): compara el voto nacional del escenario base (70,4 %)
#   con cada LAMBDA y con el provisional del 29-N.
#
# Cadena completa: 2026/11/mrp-preelectoral-cis/logs/sens_lambda.sh
# Salidas: datos/participacion_3584_lamXXX.rds, datos/escanos_3584_nuts_lamXXX.csv
#   (de 08_postestrat.R) y datos/sens_lambda_3584.csv.

suppressMessages({ library(dplyr); library(readr); library(tidyr) })
dir_datos <- "2026/11/mrp-preelectoral-cis/datos"
modo21 <- Sys.getenv("MODO_21", "compara")
lambdas <- c(0, 0.4, 0.5, 0.6, 0.75)
suf_l <- function(l) sprintf("_lam%03d", round(100 * l))

if (modo21 == "partic") {
  base <- readRDS(file.path(dir_datos, "participacion_3584.rds"))
  for (l in lambdas) {
    tab <- readRDS(file.path(dir_datos, paste0("tabla_post_3584_mn_completo", suf_l(l), ".rds")))
    nueva <- as.data.frame.table(tab, responseName = "N", stringsAsFactors = FALSE) |>
      filter(N > 1e-6) |> mutate(prov = as.integer(prov))
    out <- base |> select(-N) |>
      left_join(nueva, by = c("prov", "sexo", "edad", "edu", "rec"), relationship = "one-to-one")
    # mismas celdas positivas y misma población total
    stopifnot(nrow(nueva) == nrow(base), !anyNA(out$N), abs(sum(out$N) - sum(base$N)) < 1)
    saveRDS(out, file.path(dir_datos, paste0("participacion_3584", suf_l(l), ".rds")))
    cat(sprintf("LAMBDA %.2f: %d celdas, N = %.0f\n", l, nrow(out), sum(out$N)))
  }
}

if (modo21 == "compara") {
  real <- tibble(partido = c("PP", "PSOE", "VOX", "FA", "SALF"), real = c(33.0, 28.9, 16.1, 6.7, 0.3))
  lee <- function(f, l) read_csv(f, show_col_types = FALSE) |> filter(participacion == 0.704) |>
    mutate(lambda = l)
  res <- bind_rows(lee(file.path(dir_datos, "escanos_3584_nuts.csv"), 1),
                   lapply(lambdas, \(l) lee(file.path(dir_datos, paste0("escanos_3584_nuts", suf_l(l), ".csv")), l)))
  stopifnot(all(abs(tapply(res$voto_media, res$lambda, sum) - 100) < 0.01),
            all(tapply(res$esc_mediana, res$lambda, sum) >= 340))
  # El real de FA son los "Frentes" de El País: FA + Compromís + Ara Més + UPC
  frentes <- c("FA", "COMPROMIS", "ARA_MES", "UPC")
  stopifnot(all(frentes %in% res$partido))
  tab <- res |> mutate(partido = ifelse(partido %in% frentes, "FA", partido)) |>
    filter(partido %in% c("PP", "PSOE", "VOX", "FA")) |>
    summarise(voto_media = sum(voto_media), esc_mediana = sum(esc_mediana), .by = c(lambda, partido)) |>
    left_join(real, by = "partido")
  stopifnot(nrow(tab) == 4 * length(unique(res$lambda)))
  err <- tab |> summarise(err_medio = mean(abs(voto_media - real)), .by = lambda)
  ppvox <- res |> filter(partido %in% c("PP", "VOX")) |> summarise(pp_vox = sum(esc_mediana), .by = lambda)
  ancho <- tab |> select(lambda, partido, voto_media) |> pivot_wider(names_from = partido, values_from = voto_media) |>
    left_join(err, by = "lambda") |> left_join(ppvox, by = "lambda") |> arrange(lambda)
  write_csv(ancho, file.path(dir_datos, "sens_lambda_3584.csv"))
  options(width = 140)
  print(ancho |> mutate(across(-c(lambda, pp_vox), \(x) round(x, 1))))
  print(tab |> select(lambda, partido, esc_mediana) |> pivot_wider(names_from = partido, values_from = esc_mediana) |> arrange(lambda))
}
