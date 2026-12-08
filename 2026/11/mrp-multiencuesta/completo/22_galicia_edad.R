# Galicia: voto por edad y provincia. ¿Gana el BNG entre los menores de 45?
#
# Mismas tablas y mismo escenario que 20_preguntas.R: participación del 80 %,
# método seg, casa media, octubre de 2026.
#   celdas     tabla de postestratificación (provincia x sexo x edad x estudios x rec)
#   posterior  1.000 draws por celda: part y reparto del voto
#
# Salida: tabla gt con % de voto (media e intervalo del 90 %) y la probabilidad
# de que el BNG sea el más votado, por grupo de edad, en Galicia y en cada provincia.
#
#   Rscript 2026/11/mrp-multiencuesta/completo/22_galicia_edad.R

library(tidyverse)
library(gt)

dir_completo <- here::here("2026/11/mrp-multiencuesta/completo/datos")

celdas <- readRDS(file.path(dir_completo, "tabla_post.rds")) |>
  filter(ccaa == "Galicia") |>
  mutate(tramo45 = if_else(edad %in% c("18-20", "21-24", "25-34", "35-44"),
                           "Menos de 45", "45 y más"),
         # tramos del mapa de 20_preguntas.R
         tramo = case_when(edad %in% c("18-20", "21-24", "25-34") ~ "18-34",
                           edad == "65+" ~ "65+",
                           .default = "35-64"))
posterior <- readRDS(file.path(dir_completo, "posterior_celdas_80.rds")) |>
  semi_join(celdas, by = "celda")

partidos <- setdiff(names(posterior), c("draw", "celda", "part"))

# Votos por partido, draw y grupo (como votos_por() de 20_preguntas.R)
votos_por <- function(por) {
  posterior |>
    inner_join(select(celdas, celda, N, all_of(por)), by = "celda") |>
    summarise(across(all_of(partidos), ~ sum(N * part * .x)),
              .by = all_of(c("draw", por))) |>
    pivot_longer(all_of(partidos), names_to = "partido", values_to = "votos") |>
    mutate(pct = 100 * votos / sum(votos), .by = all_of(c("draw", por)))
}

# Galicia y cada provincia; edades sueltas, el corte en 45 y el total
# El tramo 65+ del mapa es la edad suelta 65+: no se repite
niveles_edad <- c(levels(celdas$edad), "18-34", "35-64", "Menos de 45", "45 y más", "Total")
voto <- bind_rows(
  votos_por(c("provincia", "edad")) |> mutate(edad = as.character(edad)),
  votos_por(c("provincia", "tramo")) |> rename(edad = tramo) |> filter(edad != "65+"),
  votos_por(c("provincia", "tramo45")) |> rename(edad = tramo45),
  votos_por("provincia") |> mutate(edad = "Total"),
  votos_por("edad") |> mutate(edad = as.character(edad), provincia = "Galicia"),
  votos_por("tramo") |> rename(edad = tramo) |> filter(edad != "65+") |> mutate(provincia = "Galicia"),
  votos_por("tramo45") |> rename(edad = tramo45) |> mutate(provincia = "Galicia"),
  votos_por(character(0)) |> mutate(edad = "Total", provincia = "Galicia")
) |>
  mutate(edad = factor(edad, niveles_edad),
         provincia = factor(provincia, c("Galicia", "A Coruña", "Lugo", "Ourense", "Pontevedra")))

# Contar: puesto del BNG en cada draw (1 = el más votado) y en qué % de draws
# queda primero o segundo
p_bng <- voto |>
  mutate(puesto = rank(-pct, ties.method = "min"), .by = c(draw, provincia, edad)) |>
  filter(partido == "BNG") |>
  summarise(p_1 = mean(puesto == 1), p_2 = mean(puesto == 2), .by = c(provincia, edad))

# Resumir: media e intervalo del 90 %
cols <- c("BNG", "PP", "PSOE", "VOX", "SUMAR")
tabla <- voto |>
  filter(partido %in% cols) |>
  summarise(media = mean(pct), q05 = quantile(pct, 0.05), q95 = quantile(pct, 0.95),
            .by = c(provincia, edad, partido)) |>
  mutate(txt = sprintf("%.0f <span style='color:grey;font-size:80%%'>(%.0f–%.0f)</span>",
                       media, q05, q95)) |>
  select(provincia, edad, partido, txt) |>
  pivot_wider(names_from = partido, values_from = txt) |>
  left_join(p_bng, by = c("provincia", "edad")) |>
  arrange(provincia, edad) |>
  select(provincia, edad, all_of(cols), p_1, p_2)

# En consola: solo medias
voto |>
  filter(partido %in% cols) |>
  summarise(media = round(mean(pct)), .by = c(provincia, edad, partido)) |>
  pivot_wider(names_from = partido, values_from = media) |>
  left_join(p_bng, by = c("provincia", "edad")) |>
  arrange(provincia, edad) |>
  select(provincia, edad, all_of(cols), p_1, p_2) |>
  print(n = Inf)

tabla_gt <- tabla |>
  gt(groupname_col = "provincia", rowname_col = "edad") |>
  fmt_markdown(columns = all_of(cols)) |>
  fmt_percent(c(p_1, p_2), decimals = 0) |>
  data_color(c(p_1, p_2), palette = c("white", "#ADCFEF"), domain = c(0, 1)) |>
  cols_label(p_1 = "1.º", p_2 = "2.º") |>
  tab_spanner("% de voto", all_of(cols)) |>
  tab_spanner("BNG queda", c(p_1, p_2)) |>
  tab_style(style = cell_text(weight = "bold"),
            locations = list(cells_body(rows = edad %in% c("18-34", "35-64", "Menos de 45", "45 y más", "Total")),
                             cells_stub(rows = edad %in% c("18-34", "35-64", "Menos de 45", "45 y más", "Total")),
                             cells_row_groups())) |>
  tab_header(title = "Galicia: voto por edad",
             subtitle = "% de voto. Entre paréntesis, intervalo de credibilidad del 90 %") |>
  tab_source_note(paste(
    "MRP multiencuesta, octubre de 2026, participación del 80 %.",
    "BNG queda 1.º / 2.º: % de los 1.000 draws en que el BNG es el primer / segundo partido del grupo.",
    "18-34 y 35-64 son los tramos del mapa; el tercero, 65+, es la última fila de edad.",
    "SUMAR incluye a sus socios; Podemos va aparte."))

tabla_gt
gtsave(tabla_gt, here::here("2026/11/mrp-multiencuesta/completo/galicia_edad.html"))
