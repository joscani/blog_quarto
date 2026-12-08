# Un grupo pequeño, cinco maneras de estimar su voto
#
# Ejemplo para el post de la ventaja de la M: una provincia y un tramo de edad
# con muy pocas entrevistas (por defecto, Teruel 18-34: 6 entrevistas).
#
#   Bruto:              las entrevistas del grupo, sin pesos.
#   Pond. sin recuerdo: raking por sexo, edad, estudios y provincia
#                       (entrevistas de la comunidad; ponderaciones.R).
#   Pond. con recuerdo: lo mismo y además el recuerdo de voto del 23-J.
#   Sin multinivel:     logit multinomial con efectos fijos, postestratificado
#                       con la misma tabla que el MRP (25_modelo_sin_multinivel.R).
#   MRP:                media e intervalo del 90 % de los 1.000 draws.
#
# De dónde saca el MRP la información de un grupo pequeño: su predicción es
# una suma de efectos sin interacciones edad x territorio
# (stan/mrp_voto_seg.stan): edad (común a toda España), comunidad (encogida
# hacia España), provincia (encogida hacia su comunidad), sexo, estudios y
# recuerdo. La nota al pie da cuántas entrevistas informan cada efecto.
#
# Salida: completo/ejemplo_<provincia>_<tramo>.html
#
#   Rscript 2026/11/mrp-multiencuesta/completo/29_ejemplo_grupo_pequeno.R 44 18-34   (~30 s)

library(tidyverse)
library(gt)

dir_completo <- here::here("2026/11/mrp-multiencuesta/completo/datos")
source(here::here("2026/11/mrp-multiencuesta/completo/ponderaciones.R"))

args <- commandArgs(trailingOnly = TRUE)
cod_sel <- if (length(args) > 0) as.integer(args[[1]]) else 44L
tramo_sel <- if (length(args) > 1) args[[2]] else "18-34"

partidos_tabla <- c("PP", "PSOE", "VOX", "SUMAR")
colores <- c(PP = "#1D84CE", PSOE = "#E30613", VOX = "#5AC035", SUMAR = "#E5007D")

tramo_de <- function(edad) {
  case_when(edad %in% c("18-20", "21-24", "25-34") ~ "18-34",
            edad == "65+" ~ "65+",
            .default = "35-64")
}

celdas <- readRDS(file.path(dir_completo, "tabla_post.rds")) |> mutate(tramo = tramo_de(edad))
encuestas <- readRDS(file.path(dir_completo, "encuestas_completo.rds")) |> mutate(tramo = tramo_de(edad))
posterior <- readRDS(file.path(dir_completo, "posterior_celdas_80.rds"))
pred_sin_m <- readRDS(file.path(dir_completo, "pred_sin_m.rds"))
partidos <- setdiff(names(posterior), c("draw", "celda", "part"))

provincia_sel <- unique(celdas$provincia[celdas$cod == cod_sel])
ccaa_sel <- as.character(unique(celdas$ccaa[celdas$cod == cod_sel]))
stopifnot(length(provincia_sel) == 1, tramo_sel %in% celdas$tramo)

celdas_grupo <- celdas |> filter(cod == cod_sel, tramo == tramo_sel)

# ---- Bruto -------------------------------------------------------------------------

grupo <- encuestas |> filter(prov == cod_sel, tramo == tramo_sel, !is.na(voto_sim))
grupo |> count(voto_sim, sort = TRUE) # las respuestas, una a una

bruto <- grupo |>
  count(partido = as.character(voto_sim)) |>
  mutate(pct = 100 * n / sum(n)) |>
  select(partido, pct)

# ---- Ponderadas (se pondera toda la comunidad y se mira el grupo) -------------------

ponderada <- function(pondera) {
  pondera(filter(encuestas, ccaa == ccaa_sel), filter(celdas, ccaa == ccaa_sel)) |>
    filter(prov == cod_sel, tramo == tramo_sel, !is.na(voto_sim)) |>
    summarise(w = sum(peso_rk), n = n(), .by = voto_sim) |>
    transmute(partido = as.character(voto_sim), pct = 100 * w / sum(w), n = sum(n))
}
sin_rec <- ponderada(pondera_sin_rec)
con_rec <- ponderada(pondera_con_rec)

# ---- Modelos postestratificados -------------------------------------------------------

sin_m <- pred_sin_m |>
  inner_join(select(celdas_grupo, celda, N), by = "celda") |>
  summarise(votos = sum(N * part * p), .by = partido) |>
  mutate(pct = 100 * votos / sum(votos)) |>
  select(partido, pct)

# MRP de un conjunto de celdas: media e intervalo del 90 % de los draws
mrp_de <- function(celdas_sel) {
  posterior |>
    inner_join(select(celdas_sel, celda, N), by = "celda") |>
    summarise(across(all_of(partidos), ~ sum(N * part * .x)), .by = draw) |>
    pivot_longer(-draw, names_to = "partido", values_to = "votos") |>
    mutate(pct = 100 * votos / sum(votos), .by = draw) |>
    summarise(q05 = quantile(pct, 0.05), q95 = quantile(pct, 0.95), pct = mean(pct),
              .by = partido)
}
mrp <- mrp_de(celdas_grupo)

# Entrevistas que informan cada efecto del MRP (mismo filtro que
# 10_datos_voto_seg.R; la provincia puede faltar: esas entran por la comunidad)
datos_mrp <- encuestas |>
  filter(!is.na(voto_sim), !is.na(sexo), !is.na(edad), !is.na(edu), !is.na(rec), !is.na(ccaa))
n_tramo_espana <- sum(datos_mrp$tramo == tramo_sel)
n_ccaa <- sum(datos_mrp$ccaa == ccaa_sel)
n_prov <- sum(datos_mrp$prov %in% cod_sel)

# ---- Comprobaciones -----------------------------------------------------------------

suma_100 <- function(d) abs(sum(d$pct) - 100) < 1e-6
stopifnot(suma_100(bruto), suma_100(sin_rec), suma_100(con_rec), suma_100(sin_m),
          suma_100(mrp))
# el bruto, recontado a mano
stopifnot(all(abs(
  bruto$pct - 100 * sapply(bruto$partido, \(k) sum(as.character(grupo$voto_sim) == k)) / nrow(grupo)
) < 1e-9))
cat("Comprobaciones superadas\n")

# ---- Tabla ----------------------------------------------------------------------------

etiquetas <- c(
  bruto = "Encuesta en bruto",
  sin_rec = "Ponderada sin recuerdo de voto",
  con_rec = "Ponderada con recuerdo de voto",
  sin_m = "Modelo sin multinivel + postestratificación",
  mrp = "MRP (multinivel + postestratificación)"
)

tabla <- bind_rows(bruto = bruto, sin_rec = select(sin_rec, -n), con_rec = select(con_rec, -n),
                   sin_m = sin_m, mrp = select(mrp, partido, pct),
                   .id = "fuente") |>
  complete(fuente, partido = partidos_tabla, fill = list(pct = 0)) |>
  filter(partido %in% partidos_tabla) |>
  pivot_wider(names_from = partido, values_from = pct) |>
  mutate(fuente = factor(fuente, names(etiquetas))) |>
  arrange(fuente) |>
  select(fuente, all_of(partidos_tabla))

print(tabla)

# Para la tabla, los % como texto sin decimales, y una fila más debajo del MRP
# con su intervalo del 90 % (cada partido el suyo)
intervalo <- mrp |>
  filter(partido %in% partidos_tabla) |>
  mutate(txt = sprintf("%.0f–%.0f", q05, q95)) |>
  select(partido, txt) |>
  pivot_wider(names_from = partido, values_from = txt) |>
  mutate(fuente = "mrp_int")

tabla_txt <- tabla |>
  mutate(fuente = as.character(fuente),
         across(all_of(partidos_tabla), \(x) sprintf("%.0f", x)))
tabla_txt <- tabla_txt |>
  add_row(intervalo[names(tabla_txt)], .after = which(tabla_txt$fuente == "mrp"))

# comprobación: la fila del intervalo tiene el de cada partido, en su columna
stopifnot(all(unlist(tabla_txt[tabla_txt$fuente == "mrp_int", partidos_tabla]) ==
                sprintf("%.0f–%.0f", mrp$q05[match(partidos_tabla, mrp$partido)],
                        mrp$q95[match(partidos_tabla, mrp$partido)])))
print(tabla_txt)

tabla_gt <- tabla_txt |>
  mutate(etiqueta = if_else(fuente == "mrp_int", "Intervalo del 90 % del MRP",
                            etiquetas[fuente])) |>
  gt(rowname_col = "etiqueta") |>
  cols_hide(fuente) |>
  cols_align("right", all_of(partidos_tabla)) |>
  # anchos fijos: si no, las notas al pie estiran la tabla y la primera columna
  # se queda con todo el espacio sobrante
  cols_width(stub() ~ px(340), all_of(partidos_tabla) ~ px(75)) |>
  tab_options(table.width = px(340 + 75 * length(partidos_tabla))) |>
  (\(g) reduce(partidos_tabla, \(g, p) {
    tab_style(g, cell_borders(sides = "bottom", color = colores[[p]], weight = px(3)),
              cells_column_labels(all_of(p)))
  }, .init = g))() |>
  tab_style(cell_text(weight = "bold"),
            list(cells_body(rows = fuente == "mrp"), cells_stub(rows = fuente == "mrp"))) |>
  tab_style(cell_text(color = "grey45", size = "small"),
            list(cells_body(rows = fuente == "mrp_int"), cells_stub(rows = fuente == "mrp_int"))) |>
  tab_header(title = paste0(provincia_sel, ", ", tramo_sel, " años: ", nrow(grupo), " entrevistas"),
             subtitle = "% de voto válido con cinco métodos. Mismas encuestas en todos.") |>
  tab_source_note(paste0("Respuestas en bruto: ",
                         paste(sort(as.character(grupo$voto_sim)), collapse = ", "), ".")) |>
  tab_source_note("Ponderadas: raking de las entrevistas de la comunidad a la población de 18 y más por sexo, edad, estudios y provincia; con recuerdo, además el voto del 23-J.") |>
  tab_source_note("Los dos modelos usan la misma postestratificación (tabla de población por provincia, sexo, edad, estudios y recuerdo) y la misma participación por celda. La diferencia está en cómo estiman cada efecto.") |>
  tab_source_note(paste0(
    "El MRP suma efectos de edad, comunidad, provincia, sexo, estudios y recuerdo. ",
    "Para ", provincia_sel, " ", tramo_sel, ": el efecto de la edad sale de ",
    format(n_tramo_espana, big.mark = ".", decimal.mark = ","), " entrevistas de ", tramo_sel, " en toda España; el de ", ccaa_sel,
    ", de ", format(n_ccaa, big.mark = ".", decimal.mark = ","), " entrevistas, acercado a la media de España; el de ",
    provincia_sel, ", de ", n_prov, " entrevistas de todas las edades, acercado a ", ccaa_sel, ". ",
    "El modelo sin multinivel estima cada efecto solo con sus datos, sin acercarlo a nada.")) |>
  tab_source_note("Encuestas: CIS, 40dB, More in Common y Ateneo del Dato, junio a octubre de 2026. Voto + simpatía. Modelos: octubre de 2026, casa media, participación del 80 %.")

slug <- paste(provincia_sel, tramo_sel) |> iconv(to = "ASCII//TRANSLIT") |> tolower() |>
  str_remove_all("[^a-z0-9 -]") |> str_replace_all("[ -]+", "_")
gtsave(tabla_gt, here::here("2026/11/mrp-multiencuesta/completo", paste0("ejemplo_", slug, ".html")))
