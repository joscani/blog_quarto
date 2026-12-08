# Estimación publicada por el CIS para el estudio 3584 (PDF de estimación).
#
#   - nacional: voto directo (% sobre censo), estimación (% sobre voto válido)
#     y horquilla de escaños, por candidatura (página 2);
#   - provincias: horquilla P5-P95 de escaños por provincia y candidatura
#     (páginas 3 y 4). Según la nota del CIS, la horquilla nacional es el
#     P5-P95 de la suma por simulación, no la suma de las provinciales.
#
# Texto extraído con `pdftotext -layout` (poppler). Tres nombres de provincia
# salen partidos en dos líneas; se casan por clave con datos/provincias.csv.
#
# Salidas: datos/cis_publicado_nacional.csv y datos/cis_publicado_provincias.csv
#
#   Rscript 2026/11/mrp-preelectoral-cis/00_cis_publicado.R

library(dplyr)
library(tidyr)
library(readr)
library(stringr)

dir_datos <- "2026/11/mrp-preelectoral-cis/datos"
f_pdf <- "descargas/preelectoral_cis/3584_Estimacion.pdf"
provincias <- read_csv(file.path(dir_datos, "provincias.csv"), show_col_types = FALSE)

texto <- function(pag_ini, pag_fin) {
  system2("pdftotext", c("-layout", "-f", pag_ini, "-l", pag_fin, shQuote(f_pdf), "-"), stdout = TRUE)
}
num_es <- function(x) as.numeric(sub(",", ".", x))

# ---------------------------------------------------------------------------
# 1. Nacional (página 2)
# ---------------------------------------------------------------------------
# Filas con nombre y cifras en la misma línea, o nombre partido en dos líneas
# alrededor de la de cifras (Compromís, CC, Abstención). Se toma la línea de
# cifras y el nombre se escribe a mano en el mismo orden que el PDF.
l2 <- texto(2, 2)
cifras <- str_match(
  l2,
  "^\\s*(.*?)\\s{2,}(\\d+,\\d)\\s+±(\\d+,\\d+)(?:\\s+(\\d+,\\d))?(?:\\s+(\\d+)\\s*[–-]\\s*(\\d+)|\\s+-)?\\s*$"
)
cifras <- cifras[!is.na(cifras[, 1]), , drop = FALSE]

candidatura <- c(
  "PSOE", "PP", "VOX", "FA", "ERC-PODEMOS", "BILDU", "COMPROMIS", "AA", "JUNTS",
  "PODEMOS", "BNG", "PNV", "UPC", "ARA_MES", "SALF", "CCA", "BLANCO", "OTROS",
  "NULO", "ABSTENCION", "NS", "NC"
)
stopifnot(nrow(cifras) == length(candidatura))
nacional <- tibble(
  candidatura = candidatura,
  etiqueta_pdf = str_trim(cifras[, 2]),
  voto_directo = num_es(cifras[, 3]),
  margen = num_es(cifras[, 4]),
  estimacion = num_es(cifras[, 5]),
  escanos_min = as.integer(cifras[, 6]),
  escanos_max = as.integer(cifras[, 7])
)
print(nacional, n = 30)

# Comprobaciones: el voto directo suma ~100 y la estimación también
cat("\nsuma voto directo:", sum(nacional$voto_directo), "  suma estimación:", sum(nacional$estimacion, na.rm = TRUE), "\n")
stopifnot(abs(sum(nacional$voto_directo) - 100) < 1, abs(sum(nacional$estimacion, na.rm = TRUE) - 100) < 1)

# ---------------------------------------------------------------------------
# 2. Provincias (páginas 3 y 4)
# ---------------------------------------------------------------------------
cols_prov <- c(
  "PSOE", "PP", "VOX", "PODEMOS", "FA", "AA", "ARA_MES", "UPC", "ERC-PODEMOS",
  "JUNTS", "COMPROMIS", "BNG", "PNV", "BILDU"
)
l34 <- texto(3, 4)
patron <- "\\[(\\d+)-(\\d+)\\]"
filas <- which(str_count(l34, patron) == 14)

# Nombre: texto antes del primer corchete. Si el nombre está partido, la línea
# de cifras queda en medio sin nombre: la primera mitad está en la línea
# anterior ("Castellón/Caste") y la segunda en la siguiente ("lló").
nombre_fila <- function(i) {
  nom <- str_trim(sub("\\[.*$", "", l34[i]))
  if (nzchar(nom)) {
    return(nom)
  }
  solo_texto <- function(x) str_trim(x[!grepl("\\[", x) & nzchar(str_trim(x))])
  ant <- tail(solo_texto(l34[max(1, i - 3):(i - 1)]), 1)
  sig <- head(solo_texto(l34[(i + 1):min(i + 3, length(l34))]), 1)
  # palabra cortada (sigue en minúscula) o salto entre palabras
  if (grepl("^[a-zà-ú]", sig)) paste0(ant, sig) else paste(ant, sig)
}
nombres <- vapply(filas, nombre_fila, "")
es_total <- grepl("^PERCEN|^TOTAL", nombres)
stopifnot(sum(!es_total) == 52)

horq <- lapply(filas[!es_total], function(i) {
  m <- str_match_all(l34[i], patron)[[1]]
  tibble(candidatura = cols_prov, escanos_min = as.integer(m[, 2]), escanos_max = as.integer(m[, 3]))
})

clave_prov <- function(x) {
  x <- tolower(iconv(x, from = "UTF-8", to = "ASCII//TRANSLIT"))
  x <- gsub("[^a-z]+", " ", x)
  vapply(strsplit(trimws(x), " +"), function(w) paste(sort(w), collapse = " "), "")
}
prov_pdf <- tibble(nombre_pdf = nombres[!es_total], horq = horq) |>
  mutate(clave = clave_prov(nombre_pdf)) |>
  left_join(provincias |> select(prov, clave, nombre), by = "clave")
cat("\nprovincias del PDF sin casar:\n")
print(prov_pdf |> filter(is.na(prov)) |> select(nombre_pdf))
stopifnot(!anyNA(prov_pdf$prov), n_distinct(prov_pdf$prov) == 52)

provincias_pub <- prov_pdf |>
  select(prov, nombre, horq) |>
  unnest(horq) |>
  arrange(prov, match(candidatura, cols_prov))

# Comprobaciones: la fila TOTAL del PDF coincide con la horquilla nacional
total <- str_match_all(l34[filas[es_total]], patron)[[1]]
tot <- tibble(candidatura = cols_prov, min_tot = as.integer(total[, 2]), max_tot = as.integer(total[, 3])) |>
  left_join(nacional |> select(candidatura, escanos_min, escanos_max), by = "candidatura")
print(tot)
stopifnot(with(tot, all(min_tot == escanos_min & max_tot == escanos_max)))

# Suma de mínimos y máximos provinciales (no es la horquilla nacional; solo
# para ver que el reparto no da más de 350 escaños en mínimos)
cat("\nsuma de mínimos provinciales:", sum(provincias_pub$escanos_min), "  de máximos:", sum(provincias_pub$escanos_max), "\n")

write_csv(nacional, file.path(dir_datos, "cis_publicado_nacional.csv"))
write_csv(provincias_pub, file.path(dir_datos, "cis_publicado_provincias.csv"))
cat("guardados cis_publicado_nacional.csv y cis_publicado_provincias.csv en", dir_datos, "\n")
