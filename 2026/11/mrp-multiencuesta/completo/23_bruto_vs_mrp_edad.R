# Voto por edad en una comunidad, de la encuesta en bruto al MRP en 5 pasos
#
#   1. Bruto:              entrevistas con voto + simpatía (voto_sim), voten
#                          seguro o no, sin pesos.
#   2. Pond. sin recuerdo: raking por sexo, edad, estudios y provincia.
#   3. Pond. con recuerdo: lo mismo y además el recuerdo de voto del 23-J.
#   4. Sin multinivel:     logit multinomial con efectos fijos y las variables
#                          de la tabla de postestratificación, postestratificado
#                          (25_modelo_sin_multinivel.R). P sin M.
#   5. MRP:                media de los 1.000 draws (21_posterior_celdas.R).
# Ponderaciones en ponderaciones.R. 4 y 5 usan la misma participación por
# celda (la del MRP, escenario del 80 %) y casa media.
# Todos sobre voto válido: partidos + OTROS + BLANCO (sin abstención, nulo ni
# no sabe).
#
# Salida: completo/<comunidad>_bruto_vs_mrp.html
# Partidos: los cuatro más votados de la comunidad en el MRP.
#
#   Rscript 2026/11/mrp-multiencuesta/completo/23_bruto_vs_mrp_edad.R Andalucía
#   (sin argumento: Galicia; ~15 s; antes hay que ejecutar 25 una vez)
#
# Opciones (17 nov 2026), por defecto todo como antes:
#   PROVINCIA=Girona     solo esa provincia (el nombre de tabla_post); las ponderadas
#                        se hacen con toda la comunidad y después se filtra
#   VARIANTE=semilla_mn_gp  tabla y posterior del modelo del post IV (sin la fila
#                        "Sin multinivel", que es del modelo viejo)
#   PART=70              participación del 70,4 % (posterior_celdas_70); por defecto 80
#   PARTIDOS=VOX,ERC,PSOE,JUNTS  columnas; por defecto, las 4 primeras del MRP
#   VARIANTE=semilla_mn_gp PART=70 PROVINCIA=Girona Rscript .../23_bruto_vs_mrp_edad.R Cataluña

library(tidyverse)
library(gt)

dir_completo <- here::here("2026/11/mrp-multiencuesta/completo/datos")
source(here::here("2026/11/mrp-multiencuesta/completo/ponderaciones.R"))

args <- commandArgs(trailingOnly = TRUE)
comunidad <- if (length(args) > 0) args[[1]] else "Galicia"
# "Andalucía" -> "andalucia" (iconv en macOS deja un apóstrofo: "Andaluc'ia")
slug <- comunidad |> iconv(to = "ASCII//TRANSLIT") |> tolower() |>
  str_remove_all("[^a-z ]") |> str_replace_all(" +", "_")

provincia_sel <- Sys.getenv("PROVINCIA", "")
variante <- Sys.getenv("VARIANTE", "")
stopifnot(variante %in% c("", "semilla_mn_gp", "semilla_mn_lr"))
suf <- if (variante == "") "" else paste0("_", variante)
part_cod <- Sys.getenv("PART", "80")
stopifnot(part_cod %in% c("70", "75", "80"))
part_txt <- c("70" = "70,4 %", "75" = "75 %", "80" = "80 %")[[part_cod]]
ambito <- if (provincia_sel == "") comunidad else provincia_sel
if (provincia_sel != "") {
  slug <- provincia_sel |> iconv(to = "ASCII//TRANSLIT") |> tolower() |>
    str_remove_all("[^a-z ]") |> str_replace_all(" +", "_")
}
slug <- paste0(slug, if (variante != "") paste0("_", part_cod, suf) else "")

colores <- c(PP = "#1D84CE", PSOE = "#E30613", VOX = "#5AC035", SUMAR = "#E5007D",
             PODEMOS = "#6B2E68", ERC = "#FFB232", JUNTS = "#00C3B2", BILDU = "#00A39A",
             PNV = "#008135", BNG = "#ADCFEF", CCA = "#FFD700", AA = "#2E8B57",
             UPN = "#0A3A80", OTROS = "grey60", BLANCO = "grey90")

fuentes <- c(bruto = "Bruto", sin_rec = "Pond. sin recuerdo", con_rec = "Pond. con recuerdo",
             sin_m = "Sin multinivel", mrp = "MRP")
if (variante != "") fuentes <- fuentes[names(fuentes) != "sin_m"] # el sin multinivel es del modelo viejo

# Grupos de edad: las 7 edades, los tramos del mapa, el corte en 45 y el total.
# El tramo 65+ del mapa es la edad suelta 65+: no se repite.
agrupa <- function(d) {
  d |> mutate(
    tramo = case_when(edad %in% c("18-20", "21-24", "25-34") ~ "18-34",
                      edad == "65+" ~ "65+",
                      .default = "35-64"),
    tramo45 = if_else(edad %in% c("18-20", "21-24", "25-34", "35-44"),
                      "Menos de 45", "45 y más")
  )
}
niveles <- c("18-20", "21-24", "25-34", "35-44", "45-54", "55-64", "65+",
             "18-34", "35-64", "Menos de 45", "45 y más", "Total")

# Apila el mismo cálculo para cada forma de agrupar la edad
por_grupos <- function(f) {
  bind_rows(
    f("edad") |> mutate(grupo = as.character(edad)),
    f("tramo") |> filter(tramo != "65+") |> rename(grupo = tramo),
    f("tramo45") |> rename(grupo = tramo45),
    f(character(0)) |> mutate(grupo = "Total")
  ) |>
    select(-any_of(c("edad", "tramo", "tramo45")))
}

encuestas_ccaa <- readRDS(file.path(dir_completo, "encuestas_completo.rds")) |>
  filter(ccaa == comunidad)
celdas <- readRDS(file.path(dir_completo, paste0("tabla_post", suf, ".rds"))) |>
  filter(ccaa == comunidad) |>
  agrupa()
# PROVINCIA: las ponderadas se hacen con toda la comunidad (celdas); el bruto, los
# % ponderados y el MRP, solo con esa provincia (celdas_amb y cod_sel)
if (provincia_sel != "") {
  stopifnot(provincia_sel %in% celdas$provincia)
  cod_sel <- unique(celdas$cod[celdas$provincia == provincia_sel])
  celdas_amb <- filter(celdas, cod == cod_sel)
} else {
  cod_sel <- NULL
  celdas_amb <- celdas
}
en_ambito <- function(d) if (is.null(cod_sel)) d else filter(d, prov %in% cod_sel)

# ---- 1. Bruto ------------------------------------------------------------------

encuestas <- encuestas_ccaa |>
  filter(!is.na(voto_sim)) |>
  en_ambito() |>
  agrupa()

bruto <- por_grupos(\(por) {
  encuestas |>
    count(across(all_of(por)), partido = as.character(voto_sim)) |>
    mutate(pct = 100 * n / sum(n), .by = all_of(por)) |>
    select(-n)
})

# ---- 2 y 3. Ponderadas ---------------------------------------------------------
# Se pondera toda la muestra y el % se calcula sobre quien da partido.

ponderada_por <- function(ponderadas) {
  por_grupos(\(por) {
    ponderadas |>
      mutate(partido = as.character(voto_sim)) |>
      summarise(votos = sum(peso_rk), .by = all_of(c(por, "partido"))) |>
      mutate(pct = 100 * votos / sum(votos), .by = all_of(por)) |>
      select(-votos)
  })
}

pond_sin <- pondera_sin_rec(encuestas_ccaa, celdas) |> filter(!is.na(voto_sim)) |> en_ambito() |> agrupa()
pond_con <- pondera_con_rec(encuestas_ccaa, celdas) |> filter(!is.na(voto_sim)) |> en_ambito() |> agrupa()

sin_rec <- ponderada_por(pond_sin)
con_rec <- ponderada_por(pond_con)

# ---- 4 y 5. Modelos postestratificados -----------------------------------------
# votos = N * part * p en cada celda; sumar las celdas del grupo; % del grupo

if ("sin_m" %in% names(fuentes)) {
  pred_sin_m <- readRDS(file.path(dir_completo, "pred_sin_m.rds")) |>
    semi_join(celdas_amb, by = "celda")
  sin_m <- por_grupos(\(por) {
    pred_sin_m |>
      inner_join(select(celdas_amb, celda, N, all_of(por)), by = "celda") |>
      summarise(votos = sum(N * part * p), .by = all_of(c(por, "partido"))) |>
      mutate(pct = 100 * votos / sum(votos), .by = all_of(por)) |>
      select(-votos)
  })
} else {
  sin_m <- NULL
}

posterior <- readRDS(file.path(dir_completo, paste0("posterior_celdas_", part_cod, suf, ".rds"))) |>
  semi_join(celdas_amb, by = "celda")
partidos <- setdiff(names(posterior), c("draw", "celda", "part"))

# en cada draw, y después la media de los draws
mrp <- por_grupos(\(por) {
  posterior |>
    inner_join(select(celdas_amb, celda, N, all_of(por)), by = "celda") |>
    summarise(across(all_of(partidos), ~ sum(N * part * .x)),
              .by = all_of(c("draw", por))) |>
    pivot_longer(all_of(partidos), names_to = "partido", values_to = "votos") |>
    mutate(pct = 100 * votos / sum(votos), .by = all_of(c("draw", por))) |>
    summarise(pct = mean(pct), .by = all_of(c(por, "partido")))
})

# ---- Tabla larga -----------------------------------------------------------------

# Los cuatro partidos más votados en el MRP (total de la comunidad); en Galicia
# el BNG va primero porque es el partido de la pregunta original
cols <- mrp |>
  filter(grupo == "Total", !partido %in% c("OTROS", "BLANCO")) |>
  slice_max(pct, n = 4) |>
  pull(partido)
if ("BNG" %in% cols) cols <- c("BNG", setdiff(cols, "BNG"))
if (Sys.getenv("PARTIDOS") != "") cols <- strsplit(Sys.getenv("PARTIDOS"), ",")[[1]]
stopifnot(all(cols %in% partidos))

todas <- bind_rows(bruto = bruto, sin_rec = sin_rec, con_rec = con_rec,
                   sin_m = sin_m, mrp = mrp, .id = "fuente")

# Una fila por fuente, grupo y partido. Si un partido no tiene ninguna
# respuesta en un grupo, su % es 0, no NA.
largo <- todas |>
  select(fuente, grupo, partido, pct) |>
  complete(nesting(fuente, grupo), partido = cols, fill = list(pct = 0)) |>
  filter(partido %in% cols)

# Entrevistas que usa cada fuente en cada grupo (los modelos usan todas las de
# España: no tiene sentido una n por grupo)
n_fuente <- bind_rows(
  bruto = por_grupos(\(por) count(encuestas, across(all_of(por)))),
  sin_rec = por_grupos(\(por) count(pond_sin, across(all_of(por)))),
  con_rec = por_grupos(\(por) count(pond_con, across(all_of(por)))),
  .id = "fuente"
)

tabla <- largo |>
  pivot_wider(names_from = partido, values_from = pct) |>
  left_join(n_fuente, by = c("fuente", "grupo")) |>
  mutate(grupo = factor(grupo, niveles),
         fuente = factor(fuente, names(fuentes))) |>
  arrange(grupo, fuente) |>
  select(grupo, fuente, n, all_of(cols))

# ---- Comprobaciones --------------------------------------------------------------
# Paran el script si algo no cuadra.

# 1. En cada fuente y grupo, los % de todos los partidos suman 100
sumas <- todas |> summarise(total = sum(pct), .by = c(fuente, grupo))
stopifnot(nrow(sumas) == length(fuentes) * length(niveles),
          all(abs(sumas$total - 100) < 1e-6))

# 2. 12 grupos x 5 fuentes, sin huecos en los %
stopifnot(nrow(tabla) == length(niveles) * length(fuentes),
          !anyNA(select(tabla, all_of(cols))))

# 3. Entrevistas: el total de cada fuente es su número de filas, y las edades
#    suman el total
n_total <- function(f) tabla$n[tabla$grupo == "Total" & tabla$fuente == f]
n_edades <- function(f) sum(tabla$n[tabla$grupo %in% levels(celdas_amb$edad) & tabla$fuente == f])
stopifnot(n_total("bruto") == nrow(encuestas), n_edades("bruto") == nrow(encuestas),
          n_total("sin_rec") == nrow(pond_sin), n_edades("sin_rec") == nrow(pond_sin),
          n_total("con_rec") == nrow(pond_con), n_edades("con_rec") == nrow(pond_con))

# 4. El bruto se recalcula a mano, celda a celda, sin pasar por las funciones
a_mano <- bind_rows(
  encuestas |> mutate(grupo = as.character(edad)),
  encuestas |> filter(tramo != "65+") |> mutate(grupo = tramo),
  encuestas |> mutate(grupo = tramo45),
  encuestas |> mutate(grupo = "Total")
) |>
  cross_join(tibble(partido = cols)) |>
  summarise(pct_a_mano = 100 * mean(as.character(voto_sim) == partido), .by = c(grupo, partido))
comprueba <- largo |>
  filter(fuente == "bruto") |>
  left_join(a_mano, by = c("grupo", "partido"))
stopifnot(nrow(comprueba) == length(niveles) * length(cols),
          all(abs(comprueba$pct - comprueba$pct_a_mano) < 1e-9))

# 5. Los pesos reproducen la población: por sexo (las dos ponderadas) y por
#    recuerdo (la ponderada con recuerdo). Se pondera toda la muestra, también
#    quien no da partido.
pesos_por <- function(pond, v) pond |> summarise(w = sum(peso_rk), .by = all_of(v))
pob_por <- function(v) celdas |> summarise(N = sum(N), .by = all_of(v))
comprueba_pesos <- function(pond, v) {
  pesos_por(pond, v) |> inner_join(pob_por(v), by = v) |> with(all(abs(w - N) / N < 1e-4))
}
stopifnot(comprueba_pesos(pondera_sin_rec(encuestas_ccaa, celdas), "sexo"),
          comprueba_pesos(pondera_con_rec(encuestas_ccaa, celdas), "sexo"),
          comprueba_pesos(pondera_con_rec(encuestas_ccaa, celdas), "rec"))

cat("Comprobaciones superadas:", ambito, "\n")

# En consola
tabla |> mutate(across(all_of(cols), round)) |> print(n = Inf)

# ---- Tabla gt ------------------------------------------------------------------

# SIN_M=0: tabla sin la fila "Sin multinivel" (bruto, las dos ponderadas y MRP),
# en <slug>_bruto_pond_mrp.html
con_sin_m <- Sys.getenv("SIN_M", "1") != "0" && "sin_m" %in% names(fuentes)
tabla_gt <- tabla |>
  filter(con_sin_m | fuente != "sin_m") |>
  mutate(fuente = fuentes[as.character(fuente)],
         n = if_else(is.na(n), "—", format(n, big.mark = ".", trim = TRUE))) |>
  gt(rowname_col = "fuente", groupname_col = "grupo") |>
  fmt_number(all_of(cols), decimals = 0) |>
  cols_label(n = "Entrevistas") |>
  cols_align("right", n) |>
  # cada partido con una raya de su color bajo el nombre
  (\(g) reduce(cols, \(g, p) {
    tab_style(g, cell_borders(sides = "bottom", color = colores[[p]], weight = px(3)),
              cells_column_labels(all_of(p)))
  }, .init = g))() |>
  tab_style(cell_text(weight = "bold"),
            list(cells_body(rows = fuente == "MRP"), cells_stub(rows = fuente == "MRP"))) |>
  tab_style(cell_text(color = "grey45"),
            list(cells_body(rows = fuente != "MRP"), cells_stub(rows = fuente != "MRP"))) |>
  tab_style(list(cell_text(weight = "bold"), cell_fill("grey95")), cells_row_groups()) |>
  tab_header(title = paste0(ambito, ": voto por edad, de la encuesta en bruto al MRP"),
             subtitle = "% de voto válido (partidos, otros y blanco)") |>
  tab_source_note("Encuestas: CIS, 40dB, More in Common y Ateneo del Dato, junio a octubre de 2026. Voto + simpatía, voten seguro o no.") |>
  tab_source_note("Bruto: sin ponderar.") |>
  tab_source_note(paste0("Pond. sin recuerdo: raking a la población de 18 y más por sexo, edad, estudios y provincia",
                         if (provincia_sel != "") paste0(" (con toda ", comunidad, "; después se filtra ", provincia_sel, ")") else "",
                         ". Con recuerdo: además, el recuerdo de voto del 23-J. Quedan fuera las entrevistas a las que les falta alguna de esas variables",
                         if (provincia_sel != "") " o la provincia" else "", ".")) |>
  (\(g) if (comunidad == "Cataluña") tab_source_note(g, "Aliança Catalana va dentro de OTROS en todas las filas.") else g)() |>
  (\(g) if (con_sin_m) {
    g |>
      tab_source_note("Sin multinivel: logit multinomial con efectos fijos (sexo, edad, estudios, recuerdo, provincia y casa) ajustado con las entrevistas de toda España y postestratificado; sin partial pooling.") |>
      tab_source_note("MRP: media de 1.000 draws. Los dos modelos: octubre de 2026, casa media y la misma participación por celda (escenario del 80 %).")
  } else {
    tab_source_note(g, paste0("MRP: media de 1.000 draws. Octubre de 2026, casa media y participación del ", part_txt, ".",
                              if (variante != "") " Modelo del post IV: semilla multinivel y predictor de grupo." else ""))
  })()

tabla_gt
gtsave(tabla_gt, here::here("2026/11/mrp-multiencuesta/completo",
                            paste0(slug, if (con_sin_m) "_bruto_vs_mrp.html" else "_bruto_pond_mrp.html")))
