# Une y limpia los rótulos de un año, con el mismo método que en 2025.
# Uso, desde la raíz del repo:
#   Rscript 2027/01/nochevieja-cachitos-2026/limpiar_rotulos.R 2026
library(tidyverse)

root_directory <- "~/proyecto_cachitos/"

string_mini_clean <- function(string) {
  string <- gsub("?\n|\n", " ", string)
  string <- gsub("\r|?\f|=", " ", string)
  string <- gsub('“|”|—|>', " ", string)
  string <- gsub("[[:punct:][:blank:]]+", " ", string)
  string <- tolower(string)
  gsub("  ", " ", string)
}

# Distancia "lcs" de cada texto con el anterior, la misma que da stringdist.
# adist() compara todos con todos, por eso va pareja a pareja con mapply().
distancia_lcs <- function(a, b) {
  costes <- list(insertions = 1, deletions = 1, substitutions = 2)
  d <- mapply(\(x, y) adist(x, y, costs = costes), a, b, USE.NAMES = FALSE)
  ifelse(is.na(b), NA, d)
}

lee_rotulos <- function(anno) {
  ficheros <- list.files(str_glue("{root_directory}{anno}_txt/"), pattern = "\\.txt$", full.names = TRUE)
  tibble(name = seq_along(ficheros),
         n_fichero = basename(ficheros),
         value = map_chr(ficheros, read_file)) |>
    mutate(n_caracteres = nchar(value))
}

limpia_rotulos <- function(subtitulos) {
  subtitulos |>
    # fuera los títulos de canciones y los restos del OCR
    filter(n_caracteres > 30) |>
    mutate(texto = string_mini_clean(value)) |>
    select(-value) |>
    # fuera el mismo rótulo en fotogramas seguidos
    mutate(distancia = distancia_lcs(texto, lag(texto))) |>
    filter(distancia >= 30)
}

# Comprobación: con 2025 tiene que salir el fichero que ya usamos el año pasado
nuevo_2025 <- limpia_rotulos(lee_rotulos(2025))
viejo_2025 <- read_csv(str_glue("{root_directory}2025_txt_unido.csv"), show_col_types = FALSE)
stopifnot(identical(nuevo_2025$n_fichero, viejo_2025$n_fichero),
          identical(str_squish(nuevo_2025$texto), str_squish(viejo_2025$texto)),
          all(nuevo_2025$distancia == viejo_2025$distancia))
cat("2025 reproducido:", nrow(nuevo_2025), "rótulos\n")

anno <- commandArgs(trailingOnly = TRUE)[1]
salida <- path.expand(str_glue("{root_directory}{anno}_txt_unido.csv"))
stopifnot(!is.na(anno), !file.exists(salida))

leidos <- lee_rotulos(anno)
limpios <- limpia_rotulos(leidos)
stopifnot(nrow(limpios) > 0, !anyNA(limpios), !anyDuplicated(limpios$n_fichero))
cat(anno, "- leídos:", nrow(leidos),
    "| más de 30 caracteres:", sum(leidos$n_caracteres > 30),
    "| tras quitar repetidos:", nrow(limpios), "\n")
write_csv(limpios, salida)
cat("Guardado en", salida, "\n")
