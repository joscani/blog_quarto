# Funciones del post "Ajustar el MRP al resultado". Leen las salidas de
# 01_resultados_29n.R, 02_ajuste.R y 03_ejemplo_figuras.R (carpeta datos/).

library(dplyr)
library(tidyr)
library(gt)

dir_post <- here::here("2026/12/ajuste-voto-real")
lee <- function(x) readRDS(file.path(dir_post, "datos", x))

niveles_edad <- c("18-20", "21-24", "25-34", "35-44", "45-54", "55-64", "65+")
nombre_modelo <- c(cis = "CIS 3584", multi = "Multiencuesta")
nombre_partido <- c(PP = "PP", PSOE = "PSOE", VOX = "VOX", FRENTES = "Frentes")

# Un número con una cifra decimal y coma decimal (el mismo redondeo en texto y tablas)
f1 <- function(x) formatC(x, format = "f", digits = 1, decimal.mark = ",")
# Razones del ejemplo: dos decimales, para poder comprobar las cuentas a mano
f2 <- function(x) formatC(x, format = "f", digits = 2, decimal.mark = ",")

# ---- ejemplo de Granada --------------------------------------------------------------
ejemplo <- function() lee("ejemplo_granada.rds")

# Tabla del ejemplo: % de cada partido en cada grupo de edad, más la fila del total
tabla_ejemplo <- function(que = c("semilla", "ajustada")) {
  que <- match.arg(que)
  e <- ejemplo()
  m <- e[[paste0("pct_", que)]]
  tot <- if (que == "semilla") e$pct_total_semilla else e$pct_total_real
  as.data.frame.matrix(m) |>
    tibble::rownames_to_column("Edad") |>
    bind_rows(tibble(
      Edad = if (que == "semilla") "Total (modelo)" else "Total (real)",
      !!!as.list(tot)
    )) |>
    gt() |>
    fmt_number(-Edad, decimals = 1, dec_mark = ",", sep_mark = ".") |>
    tab_style(cell_text(weight = "bold"), cells_body(rows = 3))
}

# Votos (no %) del ejemplo: personas que votan en cada grupo y votos reales
tabla_ejemplo_votos <- function() {
  e <- ejemplo()
  tibble(Edad = names(e$filas), Votantes = e$filas) |>
    gt() |>
    fmt_number(Votantes, decimals = 0, sep_mark = ".")
}

# Celdas del ejemplo de la tabla de postestratificación: Granada, multiencuesta
ejemplo_celdas <- function() lee("ejemplo_celdas_granada.rds")

tabla_celdas_granada <- function(que = c("antes", "despues")) {
  que <- match.arg(que)
  ejemplo_celdas()$celdas |>
    filter(momento == !!que) |>
    select(-momento) |>
    pivot_wider(names_from = partido, values_from = pct) |>
    mutate(rec = if_else(rec == "NO_PODIA", "No podía", as.character(rec))) |>
    gt() |>
    cols_label(
      sexo = "Sexo",
      edad = "Edad",
      edu = "Estudios",
      rec = "Recuerdo",
      N = "Población",
      votantes = "Votantes"
    ) |>
    fmt_number(c(N, votantes), decimals = 0, sep_mark = ".", dec_mark = ",") |>
    fmt_number(
      all_of(c("PP", "PSOE", "VOX", "Resto")),
      decimals = 1,
      dec_mark = ","
    )
}

# ---- resultados del ajuste --------------------------------------------------------------
grupos <- function() lee("ajuste_grupos.rds")

# Una cifra (%) para el texto
cifra <- function(
  modelo,
  partido,
  nivel,
  momento = "despues",
  participacion = "homogenea",
  que = "media"
) {
  x <- grupos() |>
    filter(
      modelo == !!modelo,
      partido == !!partido,
      nivel == !!nivel,
      momento == !!momento,
      participacion == !!participacion
    )
  stopifnot(nrow(x) == 1)
  f1(100 * x[[que]])
}

# Una cifra (%) del voto por edad en Santa Cruz de Tenerife
cifra_tenerife <- function(modelo, partido, nivel, momento = "despues") {
  x <- lee("voto_edad_tenerife.rds") |>
    filter(
      variable == "edad",
      modelo == !!modelo,
      partido == !!partido,
      nivel == !!nivel,
      momento == !!momento
    )
  stopifnot(nrow(x) == 1)
  f1(100 * x$media)
}

# Distancia (puntos) entre los dos modelos para un nivel de una variable
dist_modelos <- function(partido, nivel, momento = "antes", variable = "edad") {
  x <- grupos() |>
    filter(
      variable == !!variable,
      partido == !!partido,
      nivel == !!nivel,
      momento == !!momento,
      participacion == "homogenea"
    )
  stopifnot(nrow(x) == 2)
  f1(100 * abs(diff(x$media)))
}

# Brecha Mujeres - Hombres (puntos) tras el ajuste
brecha_sexo <- function(modelo, partido) {
  x <- grupos() |>
    filter(
      variable == "sexo",
      partido == !!partido,
      modelo == !!modelo,
      momento == "despues",
      participacion == "homogenea"
    )
  stopifnot(nrow(x) == 2)
  f1(100 * (x$media[x$nivel == "Mujeres"] - x$media[x$nivel == "Hombres"]))
}

# Voto por edad: una columna por modelo y momento, para un partido
tabla_edad <- function(
  partidos = c("PP", "PSOE", "VOX", "FRENTES"),
  participacion = "homogenea"
) {
  grupos() |>
    filter(
      variable == "edad",
      partido %in% partidos,
      participacion == !!participacion
    ) |>
    mutate(
      partido = factor(nombre_partido[partido], nombre_partido[partidos]),
      nivel = factor(nivel, niveles_edad),
      col = paste(nombre_modelo[modelo], momento, sep = "_"),
      media = 100 * media
    ) |>
    select(partido, nivel, col, media) |>
    pivot_wider(names_from = col, values_from = media) |>
    arrange(partido, nivel) |>
    gt(groupname_col = "partido", rowname_col = "nivel") |>
    tab_spanner_delim("_") |>
    fmt_number(-c(partido, nivel), decimals = 1, dec_mark = ",") |>
    cols_label_with(fn = \(x) sub("despues", "ajustado", x))
}

# Voto por sexo o estudios después del ajuste
tabla_grupo <- function(
  variable = c("sexo", "edu"),
  partidos = c("PP", "PSOE", "VOX", "FRENTES")
) {
  variable <- match.arg(variable)
  niveles <- if (variable == "sexo") {
    c("Hombres", "Mujeres")
  } else {
    c("baja", "media", "alta")
  }
  etiquetas <- if (variable == "sexo") {
    niveles
  } else {
    c("Estudios bajos", "Estudios medios", "Estudios altos")
  }
  grupos() |>
    filter(
      variable == !!variable,
      partido %in% partidos,
      momento == "despues",
      participacion == "homogenea"
    ) |>
    mutate(
      nivel = factor(nivel, niveles, etiquetas),
      col = paste(nombre_partido[partido], nombre_modelo[modelo], sep = "_"),
      media = 100 * media
    ) |>
    select(nivel, col, media) |>
    pivot_wider(names_from = col, values_from = media) |>
    arrange(nivel) |>
    select(nivel, starts_with(paste0(nombre_partido[partidos], "_"))) |>
    gt(rowname_col = "nivel") |>
    tab_spanner_delim("_") |>
    fmt_number(-nivel, decimals = 1, dec_mark = ",")
}

# ---- participación ---------------------------------------------------------------------
tabla_participacion <- function() {
  lee("ajuste_participacion.rds") |>
    filter(participacion == "modelo") |>
    mutate(
      edad = factor(edad, niveles_edad),
      modelo = nombre_modelo[modelo],
      part = 100 * part
    ) |>
    pivot_wider(id_cols = edad, names_from = modelo, values_from = part) |>
    arrange(edad) |>
    gt(rowname_col = "edad") |>
    fmt_number(-edad, decimals = 1, dec_mark = ",")
}

# Voto ajustado por edad con las dos versiones de la participación
tabla_sens_participacion <- function(partidos = c("PP", "VOX")) {
  grupos() |>
    filter(variable == "edad", partido %in% partidos, momento == "despues") |>
    mutate(
      nivel = factor(nivel, niveles_edad),
      col = paste(
        nombre_partido[partido],
        nombre_modelo[modelo],
        if_else(participacion == "homogenea", "igual", "del modelo"),
        sep = "_"
      ),
      media = 100 * media
    ) |>
    select(nivel, col, media) |>
    pivot_wider(names_from = col, values_from = media) |>
    arrange(nivel) |>
    gt(rowname_col = "nivel") |>
    tab_spanner_delim("_") |>
    fmt_number(-nivel, decimals = 1, dec_mark = ",")
}

# Mayor cambio (puntos) entre las dos versiones de la participación, por edad
max_cambio_participacion <- function() {
  grupos() |>
    filter(variable == "edad", momento == "despues") |>
    select(modelo, nivel, partido, participacion, media) |>
    pivot_wider(
      names_from = participacion,
      values_from = media,
      names_prefix = "p_"
    ) |>
    summarise(m = max(abs(p_modelo - p_homogenea))) |>
    pull(m) *
    100
}
