# Peso de cada tramo de edad en la población de 18 y más y entre los votantes
# (escenario del 80 % de participación). Para contestar en X: "más del 50 % de
# la población votante está en 35-64".
#
# Salidas: completo/peso_tramos.html y completo/peso_tramos.png
#
#   Rscript 2026/11/mrp-multiencuesta/completo/36_peso_tramos.R   (~1 min)

pdf(NULL) # que no escriba Rplots.pdf en la raíz del repo
library(dplyr)
library(gt)

dir_completo <- here::here("2026/11/mrp-multiencuesta/completo/datos")
dir_salida <- here::here("2026/11/mrp-multiencuesta/completo")

celdas <- readRDS(file.path(dir_completo, "tabla_post.rds")) |>
  mutate(tramo = case_when(
    edad %in% c("18-20", "21-24", "25-34") ~ "18-34",
    edad == "65+" ~ "65 y más",
    .default = "35-64"
  ))

# Población: N de la tabla de postestratificación (Censo anual de Población, INE)
poblacion <- celdas |>
  summarise(N = sum(N), .by = tramo) |>
  mutate(pct_pob = 100 * N / sum(N))

# Votantes: N * participación, en cada draw; media e intervalo del 90 %
votantes <- readRDS(file.path(dir_completo, "posterior_celdas_80.rds")) |>
  select(draw, celda, part) |>
  left_join(select(celdas, celda, N, tramo), by = "celda") |>
  summarise(votantes = sum(N * part), .by = c(draw, tramo)) |>
  mutate(pct = 100 * votantes / sum(votantes), .by = draw) |>
  summarise(
    votantes = mean(votantes),
    pct_vot = mean(pct),
    q05 = quantile(pct, 0.05),
    q95 = quantile(pct, 0.95),
    .by = tramo
  )

tabla <- left_join(poblacion, votantes, by = "tramo") |>
  arrange(factor(tramo, c("18-34", "35-64", "65 y más")))
stopifnot(
  nrow(tabla) == 3,
  abs(sum(tabla$pct_pob) - 100) < 1e-9,
  abs(sum(tabla$pct_vot) - 100) < 1e-6,
  abs(sum(tabla$N) - sum(celdas$N)) < 1e-6
)
print(tabla)

tabla_gt <- tabla |>
  mutate(
    N = N / 1e6,
    votantes = votantes / 1e6,
    intervalo = sprintf("%s-%s", format(round(q05, 1), decimal.mark = ","),
                        format(round(q95, 1), decimal.mark = ","))
  ) |>
  select(tramo, N, pct_pob, votantes, pct_vot, intervalo) |>
  gt(rowname_col = "tramo") |>
  tab_header(
    title = "¿Cuánto pesa cada tramo de edad?",
    subtitle = "Población de 18 y más y votantes si votase el 80 %"
  ) |>
  tab_spanner("Población", c(N, pct_pob)) |>
  tab_spanner("Votantes (MRP)", c(votantes, pct_vot, intervalo)) |>
  cols_label(
    N = "Millones", pct_pob = "%",
    votantes = "Millones", pct_vot = "%", intervalo = "IC 90 %"
  ) |>
  fmt_number(c(N, votantes), decimals = 2, dec_mark = ",") |>
  fmt_number(c(pct_pob, pct_vot), decimals = 1, dec_mark = ",") |>
  cols_align("right", -tramo) |>
  tab_style(cell_text(weight = "bold"), cells_body(rows = tramo == "35-64")) |>
  tab_style(cell_text(weight = "bold"), cells_stub(rows = tramo == "35-64")) |>
  tab_source_note("Población: Censo anual de Población (INE). Votantes: MRP multiencuesta (CIS, 40dB, More in Common y Ateneo del Dato), octubre de 2026, participación del 80 %; media e intervalo de credibilidad del 90 % de 1.000 draws.") |>
  tab_source_note("muestrear-no-es-pecado.es")

gtsave(tabla_gt, file.path(dir_salida, "peso_tramos.html"))
cat("guardado peso_tramos.html\n")
