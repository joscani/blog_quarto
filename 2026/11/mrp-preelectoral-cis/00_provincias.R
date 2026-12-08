# Tabla de provincias: código INE y nombre en cada fuente del 3584.
#
# Cada fuente escribe los nombres a su manera ("Balears, Illes" en la ficha,
# "Balears (Illes)" en el avance, "Illes Balears" en el PDF). Se casan con una
# clave: minúsculas, sin tildes ni signos, palabras ordenadas.
# Código INE: columna "Código" de la hoja "Tabla ponderaciones" del Excel.
#
# Salida: datos/provincias.csv (prov, nombre, nombre_avance, ccaa).
# La usan 00_cis_publicado.R y los scripts que cruzan con el avance.
#
#   Rscript 2026/11/mrp-preelectoral-cis/00_provincias.R

library(readxl)
library(dplyr)
library(readr)

dir_datos <- "2026/11/mrp-preelectoral-cis/datos"
f_xlsx <- "descargas/preelectoral_cis/3584-multi_A.xlsx"

clave_prov <- function(x) {
  x <- sub(" \\(Ciudad autónoma de\\)", "", x)
  x <- tolower(iconv(x, from = "UTF-8", to = "ASCII//TRANSLIT"))
  x <- gsub("[^a-z]+", " ", x)
  vapply(strsplit(trimws(x), " +"), function(w) paste(sort(w), collapse = " "), "")
}

pond <- read_excel(f_xlsx, sheet = "Tabla ponderaciones", col_names = FALSE, col_types = "text", .name_repair = "minimal")
pond <- as.data.frame(pond)[, 1:2]
names(pond) <- c("codigo", "nombre")
# La hoja tiene dos cuadros con códigos de dos cifras: el 1 (provincias) y el
# 2 (CCAA). El cuadro 1 termina antes del título del cuadro 2.
fin_cuadro1 <- grep("^Cuadro 2", pond$nombre)[1] - 1
provincias <- pond[seq_len(fin_cuadro1), ] |>
  filter(grepl("^[0-9]{2}$", codigo)) |>
  transmute(prov = as.integer(codigo), nombre, clave = clave_prov(nombre))
cat("provincias en la ficha:", nrow(provincias), "\n")
stopifnot(nrow(provincias) == 52, setequal(provincias$prov, 1:52))

# Nombres del avance (columnas de la hoja "Provincia")
avance <- readRDS(file.path(dir_datos, "avance_3584.rds"))
nom_avance <- avance |>
  filter(hoja == "Provincia", pregunta == "A1") |>
  distinct(nombre_avance = columna) |>
  mutate(clave = clave_prov(nombre_avance))

provincias <- provincias |> left_join(nom_avance, by = "clave")
sin_casar <- provincias |> filter(is.na(nombre_avance))
cat("sin casar con el avance:", nrow(sin_casar), "\n")
print(sin_casar)
stopifnot(nrow(sin_casar) == 0)

# CCAA con la tabla del proyecto multiencuesta (prov INE -> ccaa)
prov_ccaa <- readRDS("2026/11/mrp-multiencuesta/datos/prov_ccaa.rds") |>
  mutate(prov = as.integer(as.character(prov)), ccaa = as.character(ccaa))
provincias <- provincias |> left_join(prov_ccaa, by = "prov") |> arrange(prov)
stopifnot(!anyNA(provincias$ccaa))

print(as.data.frame(select(provincias, prov, nombre, nombre_avance, ccaa)))
write_csv(provincias, file.path(dir_datos, "provincias.csv"))
cat("guardado", file.path(dir_datos, "provincias.csv"), "\n")
