# Partido más votado por provincia y tramo de edad en una comunidad:
# encuesta en bruto, encuesta ponderada sin recuerdo y MRP
#
# Tramos del mapa de España (20_preguntas.R, sección 3.7): 18-34, 35-64, 65+.
# Bruto:     entrevistas con voto + simpatía (voto_sim) no vacío, voten seguro
#            o no, sin pesos. Solo las que traen provincia.
# Ponderado: las mismas, con pesos de raking por sexo, edad, estudios y
#            provincia, sin recuerdo de voto (ponderaciones.R).
# MRP:       partido con mayor % medio en los 1.000 draws (como el mapa de
#            España). Participación del 80 %, casa media, octubre de 2026.
# Los tres sobre voto válido: partidos + OTROS + BLANCO.
#
# Salida: completo/<comunidad>_mapa_ganador.png
#
#   Rscript 2026/11/mrp-multiencuesta/completo/24_mapa_ganador_bruto_mrp.R Andalucía
#   (sin argumento: Galicia; ~15 s)

library(tidyverse)
library(sf)

dir_completo <- here::here("2026/11/mrp-multiencuesta/completo/datos")
source(here::here("2026/11/mrp-multiencuesta/completo/ponderaciones.R"))

args <- commandArgs(trailingOnly = TRUE)
comunidad <- if (length(args) > 0) args[[1]] else "Galicia"
# "Andalucía" -> "andalucia" (iconv en macOS deja un apóstrofo: "Andaluc'ia")
slug <- comunidad |> iconv(to = "ASCII//TRANSLIT") |> tolower() |>
  str_remove_all("[^a-z ]") |> str_replace_all(" +", "_")

colores <- c(PP = "#1D84CE", PSOE = "#E30613", VOX = "#5AC035", SUMAR = "#E5007D",
             PODEMOS = "#6B2E68", ERC = "#FFB232", JUNTS = "#00C3B2", BILDU = "#00A39A",
             PNV = "#008135", BNG = "#ADCFEF", CCA = "#FFD700", AA = "#2E8B57",
             UPN = "#0A3A80", OTROS = "grey60", BLANCO = "grey90")

tramo_de <- function(edad) {
  case_when(edad %in% c("18-20", "21-24", "25-34") ~ "18-34",
            edad == "65+" ~ "65+",
            .default = "35-64")
}

celdas <- readRDS(file.path(dir_completo, "tabla_post.rds")) |>
  filter(ccaa == comunidad) |>
  mutate(tramo = tramo_de(edad))

# ---- Bruto -------------------------------------------------------------------

encuestas_ccaa <- readRDS(file.path(dir_completo, "encuestas_completo.rds")) |>
  filter(ccaa == comunidad)

encuestas <- encuestas_ccaa |>
  filter(!is.na(voto_sim), !is.na(prov)) |>
  mutate(tramo = tramo_de(edad), cod = prov)

bruto <- encuestas |>
  count(cod, tramo, partido = as.character(voto_sim)) |>
  mutate(n_grupo = sum(n), pct = 100 * n / sum(n), .by = c(cod, tramo)) |>
  select(-n)

# ---- Ponderado sin recuerdo ----------------------------------------------------
# Se pondera toda la muestra y el % se calcula sobre quien da partido.

ponderadas <- pondera_sin_rec(encuestas_ccaa, celdas)

# comprobación: los marginales ponderados coinciden con la población
ponderadas |>
  summarise(muestra = sum(peso_rk), .by = sexo) |>
  left_join(celdas |> summarise(poblacion = sum(N), .by = sexo), by = "sexo")

ponderado <- ponderadas |>
  filter(!is.na(voto_sim)) |>
  mutate(tramo = tramo_de(edad), cod = prov, partido = as.character(voto_sim)) |>
  summarise(votos = sum(peso_rk), .by = c(cod, tramo, partido)) |>
  mutate(pct = 100 * votos / sum(votos), .by = c(cod, tramo)) |>
  select(-votos)

# ---- MRP ---------------------------------------------------------------------

posterior <- readRDS(file.path(dir_completo, "posterior_celdas_80.rds")) |>
  semi_join(celdas, by = "celda")
partidos <- setdiff(names(posterior), c("draw", "celda", "part"))

# votos = N * part * p; sumar en cada draw; % del grupo; media de los draws
mrp <- posterior |>
  inner_join(select(celdas, celda, N, cod, tramo), by = "celda") |>
  summarise(across(all_of(partidos), ~ sum(N * part * .x)), .by = c(draw, cod, tramo)) |>
  pivot_longer(all_of(partidos), names_to = "partido", values_to = "votos") |>
  mutate(pct = 100 * votos / sum(votos), .by = c(draw, cod, tramo)) |>
  summarise(pct = mean(pct), .by = c(cod, tramo, partido))

# ---- Ganador y segundo ---------------------------------------------------------

fuentes <- c("Encuesta en bruto", "Ponderada sin recuerdo", "MRP")

ganador <- bind_rows(Bruto = bruto, Ponderada = ponderado, MRP = mrp, .id = "fuente") |>
  arrange(desc(pct)) |>
  # nombres nuevos: si se llamasen partido y pct, summarise los sobrescribiría
  # antes de calcular el segundo
  summarise(primero = first(partido), pct1 = first(pct),
            segundo = nth(partido, 2), pct2 = nth(pct, 2),
            n_grupo = first(n_grupo),
            .by = c(fuente, cod, tramo)) |>
  rename(partido = primero, pct = pct1) |>
  mutate(
    fuente = factor(fuente, c("Bruto", "Ponderada", "MRP"), fuentes),
    # empate a la unidad en el primer puesto (solo posible en bruto)
    empate = pct == pct2,
    etiqueta = paste0(
      if_else(empate,
              paste0(partido, " = ", segundo, " ", round(pct)),
              paste0(partido, " ", round(pct), "\n", segundo, " ", round(pct2))),
      if_else(is.na(n_grupo), "", paste0("\nn = ", n_grupo))
    )
  )

# En consola
ganador |>
  left_join(distinct(celdas, cod, provincia), by = "cod") |>
  arrange(tramo, provincia, fuente) |>
  mutate(across(c(pct, pct2), round)) |>
  select(tramo, provincia, fuente, partido, pct, segundo, pct2, n_grupo) |>
  print(n = Inf)

# ---- Mapa --------------------------------------------------------------------

ccaa_sf <- readRDS(file.path(dir_completo, "provincias_sf.rds")) |>
  filter(codigo_provincia %in% celdas$cod)

# Empates en bruto, para la nota al pie
empates <- ganador |>
  filter(empate) |>
  left_join(distinct(celdas, cod, provincia), by = "cod") |>
  mutate(txt = paste0(provincia, " ", tramo)) |>
  pull(txt)

mapa <- ccaa_sf |>
  inner_join(ganador, by = c("codigo_provincia" = "cod"), relationship = "one-to-many")

# Etiquetas más pequeñas si hay muchas provincias
tam <- if (nrow(ccaa_sf) > 5) 2.2 else 2.9

g <- ggplot(mapa) +
  geom_sf(aes(fill = partido), colour = "white", linewidth = 0.4) +
  geom_sf_text(aes(label = etiqueta), size = tam, lineheight = 0.9, colour = "grey10",
               # sf avisa de que el punto interior se calcula en grados; para
               # colocar una etiqueta da igual
               fun.geometry = \(g) suppressWarnings(st_point_on_surface(g))) +
  facet_grid(fuente ~ tramo, switch = "y",
             labeller = labeller(fuente = label_wrap_gen(14))) +
  scale_fill_manual(values = colores) +
  labs(fill = NULL,
       title = paste0(comunidad, ": partido más votado por provincia y edad"),
       subtitle = paste(
         "Arriba, la encuesta sin ponderar. En medio, ponderada por sexo, edad, estudios y provincia (sin recuerdo de voto). Abajo, el MRP.",
         "Etiqueta: primero y segundo (% de voto válido); en bruto, también las entrevistas.",
         sep = "\n"),
       caption = paste(
         "Bruto: entrevistas con voto + simpatía y provincia (CIS, 40dB, More in Common y Ateneo del Dato, jun-oct 2026), sin ponderar.",
         "Ponderada: raking a la población de 18 y más por sexo, edad, estudios y provincia; quedan fuera las entrevistas sin estudios.",
         "MRP: partido con mayor % medio en 1.000 draws. Octubre de 2026, participación del 80 %, casa media.",
         if (length(empates) > 0)
           paste0("Empate en bruto (", paste(empates, collapse = ", "),
                  "): color del primero por orden alfabético."),
         sep = "\n")) +
  theme_void(base_size = 12) +
  theme(plot.title = element_text(face = "bold"),
        plot.subtitle = element_text(colour = "grey30", size = 10),
        plot.caption = element_text(colour = "grey50", hjust = 0, size = 8),
        strip.text = element_text(face = "bold", size = 12, margin = margin(4, 4, 4, 4)),
        strip.text.y.left = element_text(angle = 90),
        legend.position = "bottom",
        plot.margin = margin(10, 10, 10, 10))

# Ancho según la forma de la comunidad
caja <- st_bbox(ccaa_sf)
ancho <- if ((caja$xmax - caja$xmin) > 1.5 * (caja$ymax - caja$ymin)) 14 else 10
ggsave(here::here("2026/11/mrp-multiencuesta/completo", paste0(slug, "_mapa_ganador.png")), g,
       width = ancho, height = 10.5, dpi = 200, bg = "white")
