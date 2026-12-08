# Avance de resultados del preelectoral del CIS (estudio 3584) a formato largo.
#
# El Excel tiene dos tipos de hoja:
#   - marginales: "Resultados total nacional" y una hoja por CCAA, una sola
#     columna de porcentajes;
#   - cruces: "Provincia", "Sexo", "Edad", ..., "RV EG23", una columna por
#     categoría de la variable de cruce.
# En las dos, cada pregunta es un bloque que empieza en una fila
# "Pregunta X" (columna 1), sigue con el enunciado, las categorías con su %
# ponderado y una fila "(N)" con el número ponderado de entrevistas.
#
# Salida: datos/avance_3584.rds con una fila por
#   hoja x pregunta x columna (ámbito o categoría del cruce) x categoría
# y las columnas pct (porcentaje ponderado) y n (N ponderado de la columna).
#
#   Rscript 2026/11/mrp-preelectoral-cis/00_avance.R

library(readxl)
library(dplyr)
library(purrr)

dir_proy <- "2026/11/mrp-preelectoral-cis"
dir_datos <- file.path(dir_proy, "datos")
dir.create(dir_datos, showWarnings = FALSE)
f_xlsx <- "descargas/preelectoral_cis/3584-multi_A.xlsx"

hojas <- excel_sheets(f_xlsx)
hojas_fuera <- c("Contenidos", "Ficha técnica", "Tabla ponderaciones", "Notas", "Estimación de Voto")
hojas_marg <- c("Resultados total nacional", hojas[6:24]) # nacional y las 19 CCAA
hojas_cruce <- setdiff(hojas, c(hojas_fuera, hojas_marg))
cat("marginales:", length(hojas_marg), "  cruces:", length(hojas_cruce), "\n")
print(hojas_cruce)

num <- function(x) suppressWarnings(as.numeric(x))

# Un bloque (filas de una pregunta) -> tabla larga
lee_bloque <- function(b, hoja, tipo) {
  pregunta <- b[[1]][1]
  enunciado <- b[[1]][2]
  vals <- as.matrix(b[, -1, drop = FALSE])
  es_dato <- !is.na(num(vals[, 1])) & !is.na(b[[1]])
  if (!any(es_dato)) {
    return(NULL)
  }
  primera <- which(es_dato)[1]
  cab <- vals[primera - 1, ]
  # Batería (P6, P10, ...): ítems en filas, categorías en columnas y "(N)"
  # como columna. Se guarda con item = fila; Media, DT y N se descartan.
  if ("(N)" %in% cab) {
    k <- which(cab == "(N)")
    datos <- b[es_dato, , drop = FALSE]
    m <- matrix(num(as.matrix(datos[, 1 + seq_len(k)])), nrow = nrow(datos))
    return(tibble(
      hoja = hoja,
      pregunta = sub("^Pregunta ", "", pregunta),
      enunciado = enunciado,
      columna = hoja,
      item = rep(datos[[1]], times = k - 1),
      categoria = rep(cab[seq_len(k - 1)], each = nrow(datos)),
      pct = as.vector(m[, seq_len(k - 1), drop = FALSE]),
      n = rep(m[, k], times = k - 1)
    ))
  }
  # Tabla normal. Puede tener varias subtablas ("Primer lugar", "Segundo
  # lugar", "TOTAL"), cada una cerrada por su fila "(N)": se parte por ellas.
  fin_sub <- which(b[[1]] == "(N)")
  ini_sub <- c(3, head(fin_sub, -1) + 1)
  map2_dfr(ini_sub, fin_sub, function(i, j) {
    s <- b[i:j, , drop = FALSE]
    vs <- vals[i:j, , drop = FALSE]
    dato <- es_dato[i:j]
    p <- which(dato)[1]
    # etiqueta de la subtabla: lo último escrito en la columna 1 antes de los datos
    previas <- s[[1]][seq_len(p - 1)]
    previas <- previas[!is.na(previas)]
    item <- if (length(previas)) tail(previas, 1) else NA_character_
    cab <- if (tipo == "marginal") hoja else vs[p - 1, ]
    nc <- sum(!is.na(cab))
    datos <- s[dato, , drop = FALSE]
    m <- matrix(num(as.matrix(datos[, 1 + seq_len(nc)])), nrow = nrow(datos))
    es_n <- datos[[1]] == "(N)"
    stopifnot(sum(es_n) == 1)
    tibble(
      hoja = hoja,
      pregunta = sub("^Pregunta ", "", pregunta),
      enunciado = enunciado,
      columna = rep(cab[seq_len(nc)], each = sum(!es_n)),
      item = item,
      categoria = rep(datos[[1]][!es_n], times = nc),
      pct = as.vector(m[!es_n, , drop = FALSE]),
      n = rep(m[es_n, ], each = sum(!es_n))
    )
  })
}

lee_hoja <- function(hoja, tipo) {
  d <- read_excel(f_xlsx, sheet = hoja, col_names = FALSE, col_types = "text", .name_repair = "minimal")
  d <- as.data.frame(d)
  ini <- grep("^Pregunta ", d[[1]])
  fin <- c(ini[-1] - 1, nrow(d))
  map2_dfr(ini, fin, function(i, j) lee_bloque(d[i:j, , drop = FALSE], hoja, tipo))
}

avance <- bind_rows(
  map_dfr(hojas_marg, lee_hoja, tipo = "marginal") |> mutate(tipo = "marginal"),
  map_dfr(hojas_cruce, lee_hoja, tipo = "cruce") |> mutate(tipo = "cruce")
) |>
  mutate(hoja = ifelse(hoja == "Resultados total nacional", "Nacional", hoja))

cat("\nfilas:", nrow(avance), "\n")
print(count(avance, tipo, hoja), n = 40)

# ---------------------------------------------------------------------------
# Comprobaciones
# ---------------------------------------------------------------------------
# 1. Los % de cada columna suman ~100 (salvo preguntas de respuesta múltiple
#    o con varios ítems, que se listan para revisarlas a mano)
sumas <- avance |>
  group_by(hoja, pregunta, columna) |>
  summarise(suma = sum(pct, na.rm = TRUE), .groups = "drop")
raras <- sumas |> filter(abs(suma - 100) > 0.5)
cat("\ncolumnas que no suman 100 (por pregunta, hojas distintas):\n")
print(raras |> count(pregunta, sort = TRUE), n = 30)

# 2. El N nacional es 45.074 y la suma de las 52 provincias coincide
n_nac <- avance |> filter(hoja == "Nacional", pregunta == "A1") |> pull(n) |> unique()
n_prov <- avance |> filter(hoja == "Provincia", pregunta == "A1") |> distinct(columna, n)
cat("\nN nacional:", n_nac, "  provincias:", nrow(n_prov), "  suma N provincias:", round(sum(n_prov$n)), "\n")
stopifnot(nrow(n_prov) == 52, abs(sum(n_prov$n) - n_nac) < 1)

# 3. Voto directo nacional igual que el PDF (PSOE 28,7, PP 17,2, VOX 15,0)
cat("\nP3R nacional (PDF: PSOE 28,7, PP 17,2, VOX 15,0):\n")
print(avance |> filter(hoja == "Nacional", pregunta == "3R") |> select(categoria, pct) |> head(5))

saveRDS(avance, file.path(dir_datos, "avance_3584.rds"))
cat("\nguardado", file.path(dir_datos, "avance_3584.rds"), "\n")
