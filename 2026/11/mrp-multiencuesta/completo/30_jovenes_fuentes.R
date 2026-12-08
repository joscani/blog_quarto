# ¿De dónde sale el voto joven a VOX? Bruto, ponderada y MRP, toda España
#
#   Bruto:              entrevistas con voto + simpatía (voto_sim), sin pesos.
#   Pond. sin recuerdo: raking por sexo, edad, estudios y provincia.
#   Pond. con recuerdo: lo mismo y además el recuerdo de voto del 23-J.
#   MRP:                media de los 1.000 draws (participación del 80 %,
#                       casa media, octubre de 2026).
# Ponderaciones en ponderaciones.R, aplicadas a toda España. Quedan fuera las
# entrevistas sin provincia (sobre todo More in Common y Ateneo en comunidades
# de varias provincias) o sin alguna variable del raking.
# Todo sobre voto válido: partidos + OTROS + BLANCO.
#
# Salida: completo/jovenes_fuentes.html
#
#   Rscript 2026/11/mrp-multiencuesta/completo/30_jovenes_fuentes.R   (~40 s)

library(tidyverse)
library(gt)

dir_completo <- here::here("2026/11/mrp-multiencuesta/completo/datos")
source(here::here("2026/11/mrp-multiencuesta/completo/ponderaciones.R"))

partidos_tabla <- c("VOX", "PP", "PSOE")
colores <- c(VOX = "#5AC035", PP = "#1D84CE", PSOE = "#E30613")

fuentes <- c(bruto = "Encuesta en bruto",
             sin_rec = "Ponderada sin recuerdo de voto",
             con_rec = "Ponderada con recuerdo de voto",
             mrp = "MRP")

# Grupos: las tres edades jóvenes, el tramo 18-34 y todas las edades
grupos <- c("18-20", "21-24", "25-34", "18-34", "Todas las edades")
jovenes <- c("18-20", "21-24", "25-34")

# Apila el mismo cálculo para cada grupo
por_grupos <- function(f) {
  bind_rows(
    f("edad") |> mutate(grupo = as.character(edad)) |> filter(grupo %in% jovenes),
    f("joven") |> filter(joven) |> mutate(grupo = "18-34"),
    f(character(0)) |> mutate(grupo = "Todas las edades")
  ) |>
    select(-any_of(c("edad", "joven")))
}

celdas <- readRDS(file.path(dir_completo, "tabla_post.rds")) |>
  mutate(joven = edad %in% jovenes)
encuestas <- readRDS(file.path(dir_completo, "encuestas_completo.rds")) |>
  mutate(joven = edad %in% jovenes)
posterior <- readRDS(file.path(dir_completo, "posterior_celdas_80.rds"))
partidos <- setdiff(names(posterior), c("draw", "celda", "part"))

# ---- Bruto -------------------------------------------------------------------------

con_voto <- encuestas |> filter(!is.na(voto_sim))

bruto <- por_grupos(\(por) {
  con_voto |>
    count(across(all_of(por)), partido = as.character(voto_sim)) |>
    mutate(pct = 100 * n / sum(n), .by = all_of(por)) |>
    select(-n)
})

# ---- Ponderadas ------------------------------------------------------------------------
# Se pondera toda la muestra y el % se calcula sobre quien da partido.

ponderada_por <- function(ponderadas) {
  por_grupos(\(por) {
    ponderadas |>
      filter(!is.na(voto_sim)) |>
      mutate(joven = edad %in% jovenes, partido = as.character(voto_sim)) |>
      summarise(votos = sum(peso_rk), .by = all_of(c(por, "partido"))) |>
      mutate(pct = 100 * votos / sum(votos), .by = all_of(por)) |>
      select(-votos)
  })
}

pond_sin <- pondera_sin_rec(encuestas, celdas)
pond_con <- pondera_con_rec(encuestas, celdas)
sin_rec <- ponderada_por(pond_sin)
con_rec <- ponderada_por(pond_con)

# ---- MRP -------------------------------------------------------------------------------

mrp <- por_grupos(\(por) {
  posterior |>
    inner_join(select(celdas, celda, N, all_of(por)), by = "celda") |>
    summarise(across(all_of(partidos), ~ sum(N * part * .x)), .by = all_of(c("draw", por))) |>
    pivot_longer(all_of(partidos), names_to = "partido", values_to = "votos") |>
    mutate(pct = 100 * votos / sum(votos), .by = all_of(c("draw", por))) |>
    summarise(pct = mean(pct), .by = all_of(c(por, "partido")))
})

# ---- Comprobaciones ----------------------------------------------------------------------

todas <- bind_rows(bruto = bruto, sin_rec = sin_rec, con_rec = con_rec, mrp = mrp, .id = "fuente")

# 1. Cada fuente y grupo suma 100, y están los 4 x 5 repartos
sumas <- todas |> summarise(total = sum(pct), .by = c(fuente, grupo))
stopifnot(nrow(sumas) == length(fuentes) * length(grupos), all(abs(sumas$total - 100) < 1e-6))

# 2. El bruto, recontado a mano para VOX, PP y PSOE en cada grupo
a_mano <- bind_rows(
  con_voto |> filter(edad %in% jovenes) |> mutate(grupo = as.character(edad)),
  con_voto |> filter(joven) |> mutate(grupo = "18-34"),
  con_voto |> mutate(grupo = "Todas las edades")
) |>
  cross_join(tibble(partido = partidos_tabla)) |>
  summarise(pct_a_mano = 100 * mean(as.character(voto_sim) == partido), .by = c(grupo, partido))
comprueba <- bruto |> inner_join(a_mano, by = c("grupo", "partido"))
stopifnot(nrow(comprueba) == length(grupos) * length(partidos_tabla),
          all(abs(comprueba$pct - comprueba$pct_a_mano) < 1e-9))

# 3. Los pesos reproducen la población por sexo, por provincia y (con recuerdo)
#    por recuerdo
cuadra <- function(pond, v) {
  pond |> summarise(w = sum(peso_rk), .by = all_of(v)) |>
    inner_join(celdas |> mutate(prov = cod) |> summarise(N = sum(N), .by = all_of(v)), by = v) |>
    with(all(abs(w - N) / N < 1e-4))
}
stopifnot(cuadra(pond_sin, "sexo"), cuadra(pond_sin, "prov"),
          cuadra(pond_con, "sexo"), cuadra(pond_con, "prov"), cuadra(pond_con, "rec"))
cat("Comprobaciones superadas\n")

# Entrevistas de cada fuente por grupo (para las notas)
n_grupo <- function(d) {
  d <- d |> filter(!is.na(voto_sim))
  c(`18-20` = sum(d$edad == "18-20"), `21-24` = sum(d$edad == "21-24"),
    `25-34` = sum(d$edad == "25-34"), `18-34` = sum(d$joven), Todas = nrow(d))
}
n_bruto <- n_grupo(con_voto)
n_sin <- n_grupo(pond_sin |> mutate(joven = edad %in% jovenes))
n_con <- n_grupo(pond_con |> mutate(joven = edad %in% jovenes))
rbind(bruto = n_bruto, sin_rec = n_sin, con_rec = n_con)

# ---- Tabla ---------------------------------------------------------------------------------

tabla <- todas |>
  filter(partido %in% partidos_tabla) |>
  pivot_wider(names_from = partido, values_from = pct) |>
  mutate(grupo = factor(grupo, grupos), fuente = factor(fuente, names(fuentes))) |>
  arrange(grupo, fuente) |>
  select(grupo, fuente, all_of(partidos_tabla))

# En consola, por nombre de columna
tabla |> mutate(across(all_of(partidos_tabla), \(x) round(x, 1))) |> print(n = Inf)

tabla_gt <- tabla |>
  mutate(etiqueta = fuentes[as.character(fuente)],
         grupo = if_else(grupo == "Todas las edades", "Todas las edades (referencia)",
                         paste(grupo, "años"))) |>
  gt(rowname_col = "etiqueta", groupname_col = "grupo") |>
  cols_hide(fuente) |>
  fmt_number(all_of(partidos_tabla), decimals = 0) |>
  cols_align("right", all_of(partidos_tabla)) |>
  cols_width(stub() ~ px(300), all_of(partidos_tabla) ~ px(75)) |>
  tab_options(table.width = px(300 + 75 * length(partidos_tabla))) |>
  (\(g) reduce(partidos_tabla, \(g, p) {
    tab_style(g, cell_borders(sides = "bottom", color = colores[[p]], weight = px(3)),
              cells_column_labels(all_of(p)))
  }, .init = g))() |>
  tab_style(cell_text(weight = "bold"),
            list(cells_body(rows = fuente == "mrp"), cells_stub(rows = fuente == "mrp"))) |>
  tab_style(cell_text(color = "grey45"),
            list(cells_body(rows = fuente != "mrp"), cells_stub(rows = fuente != "mrp"))) |>
  tab_style(list(cell_text(weight = "bold"), cell_fill("grey95")), cells_row_groups()) |>
  tab_header(title = "Voto de los jóvenes: de la encuesta en bruto al MRP",
             subtitle = "España, % de voto válido. Mismas encuestas en las cuatro filas.") |>
  tab_source_note(paste0(
    "Entrevistas con voto + simpatía: ", format(n_bruto[["18-34"]], big.mark = ".", decimal.mark = ","),
    " de 18-34 años y ", format(n_bruto[["Todas"]], big.mark = ".", decimal.mark = ","),
    " en total (CIS, 40dB, More in Common y Ateneo del Dato, junio a octubre de 2026).")) |>
  tab_source_note(paste0(
    "Ponderadas: raking a la población de 18 y más por sexo, edad, estudios y provincia; con recuerdo, además el voto del 23-J. ",
    "Usan las entrevistas con todas esas variables: ",
    format(n_sin[["Todas"]], big.mark = ".", decimal.mark = ","), " sin recuerdo y ",
    format(n_con[["Todas"]], big.mark = ".", decimal.mark = ","), " con recuerdo.")) |>
  tab_source_note("MRP: modelo multinivel y postestratificación por provincia, sexo, edad, estudios y recuerdo. Media de 1.000 simulaciones; octubre de 2026, casa media, participación del 80 %.") |>
  tab_source_note("18-20: no votaron en 2023, así que su recuerdo es «no podía votar» y la ponderación con recuerdo no los corrige.")

gtsave(tabla_gt, here::here("2026/11/mrp-multiencuesta/completo/jovenes_fuentes.html"))
