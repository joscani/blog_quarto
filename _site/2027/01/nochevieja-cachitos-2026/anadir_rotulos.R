# Añade al csv de siempre los rótulos que solo salen con un fotograma por segundo.
# Uso, desde la raíz del repo: Rscript 2027/01/nochevieja-cachitos-2026/anadir_rotulos.R
library(tidyverse)

raiz <- "~/proyecto_cachitos/"
salida <- "2027/01/nochevieja-cachitos-2026/2026_txt_unido.csv"

# La misma limpieza de texto que en limpiar_rotulos.R
lineas <- read_lines("2027/01/nochevieja-cachitos-2026/limpiar_rotulos.R")
ini <- str_which(lineas, "^string_mini_clean <- ")
eval(parse(text = lineas[ini:(ini + str_which(lineas[ini:length(lineas)], "^\\}")[1] - 1)]))

# 1. Los de siempre: la imagen k es el segundo 8 * (k - 1)
siempre <- read_csv(str_glue("{raiz}2026_txt_unido.csv"), show_col_types = FALSE) |>
  mutate(segundo = 8 * (as.integer(str_sub(n_fichero, 1, 8)) - 1),
         extraccion = "1 de cada 200")

# 2. Los que se escapaban: comentarios que no estaban en la primera extracción
nuevos <- read_csv(str_glue("{raiz}2026_1fps_limpio.csv"), show_col_types = FALSE) |>
  filter(tipo == "comentario", en_extraccion_1 == "no") |>
  # es el título de una canción con el año incompleto: "(Música Sí, 200?)"
  filter(!str_detect(texto, "NAÍM THOMAS")) |>
  # errata del OCR, corregida mirando la imagen
  mutate(texto = str_replace(texto, "fardona", "faraona")) |>
  transmute(n_fichero = sprintf("%05d.jpg", segundo_inicio),
            n_caracteres = nchar(texto),
            texto = string_mini_clean(texto),
            segundo = segundo_inicio,
            extraccion = "1 por segundo") |>
  # "Hola, Irene Montero" sale tres veces y la primera ya estaba
  filter(!str_squish(texto) %in% str_squish(siempre$texto))

# Entre 2:02:51 y 2:03:20 hay tres rótulos en espejo. La primera extracción los leyó
# como letras sin sentido; se quitan porque los nuevos ya los traen bien.
espejo <- filter(siempre, between(segundo, 7371, 7400))
cat("Quitados por estar en espejo:\n"); print(espejo$texto)
siempre <- anti_join(siempre, espejo, by = "n_fichero")

unido <- bind_rows(siempre, nuevos) |>
  arrange(segundo) |>
  select(segundo, extraccion, n_fichero, n_caracteres, texto)

stopifnot(nrow(siempre) + nrow(espejo) == 675, nrow(nuevos) == 19,
          nrow(unido) == 694 - nrow(espejo),
          !anyNA(unido), !anyDuplicated(unido$n_fichero), !anyDuplicated(str_squish(unido$texto)),
          between(max(unido$segundo), 11000, 11771))
write_csv(unido, salida)
print(count(unido, extraccion))
print(filter(unido, extraccion == "1 por segundo") |> pull(texto))
