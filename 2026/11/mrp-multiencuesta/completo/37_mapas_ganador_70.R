# Mapas del ganador por provincia, con su seguridad, y la participación del
# 23-J (70,4 %): sin separar por edad, por tramos (18-34, 35-64, 65+) y por las
# 7 edades. Misma lógica que 28_mapa_seguridad_ganador.R (que usa el 80 %).
#
# Ganador: el partido con mayor % medio en los 1.000 draws. Seguridad: en qué %
# de los draws es el primero (contar). En Navarra, UPN y PP sumados.
#
# Entradas: completo/datos/tabla_post.rds (tabla con semilla de CCAA) y
#           posterior_celdas_70.rds (PART=0.704 Rscript 21_posterior_celdas.R)
# Salidas:  completo/mapa_ganador_70_total.png, _tramos.png y _edades.png
#
#   Rscript 2026/11/mrp-multiencuesta/completo/37_mapas_ganador_70.R   (~2 min)

pdf(NULL) # que no escriba Rplots.pdf en la raíz del repo
library(tidyverse)
library(sf)

dir_completo <- here::here("2026/11/mrp-multiencuesta/completo/datos")
dir_salida <- here::here("2026/11/mrp-multiencuesta/completo")

colores <- c(PP = "#1D84CE", PSOE = "#E30613", VOX = "#5AC035", SUMAR = "#E5007D",
             PODEMOS = "#6B2E68", ERC = "#FFB232", JUNTS = "#00C3B2", BILDU = "#00A39A",
             PNV = "#008135", BNG = "#ADCFEF", CCA = "#FFD700", AA = "#2E8B57",
             UPN = "#0A3A80", "UPN+PP" = "#0A3A80", OTROS = "grey60", BLANCO = "grey90")

celdas <- readRDS(file.path(dir_completo, "tabla_post.rds")) |>
  mutate(tramo = factor(case_when(edad %in% c("18-20", "21-24", "25-34") ~ "18-34",
                                  edad == "65+" ~ "65+",
                                  .default = "35-64"), c("18-34", "35-64", "65+")),
         total = factor("Todas las edades"))
posterior <- readRDS(file.path(dir_completo, "posterior_celdas_70.rds"))
provincias_sf <- readRDS(file.path(dir_completo, "provincias_sf.rds"))
partidos <- setdiff(names(posterior), c("draw", "celda", "part"))

# % de voto por draw, provincia y grupo; en Navarra (31), UPN y PP sumados
voto_por <- function(grupo) {
  posterior |>
    inner_join(select(celdas, celda, N, cod, grupo = all_of(grupo)), by = "celda") |>
    summarise(across(all_of(partidos), ~ sum(N * part * .x)), .by = c(draw, cod, grupo)) |>
    pivot_longer(all_of(partidos), names_to = "partido", values_to = "votos") |>
    mutate(partido = if_else(cod == 31 & partido %in% c("UPN", "PP"), "UPN+PP", partido)) |>
    summarise(votos = sum(votos), .by = c(draw, cod, grupo, partido)) |>
    mutate(pct = 100 * votos / sum(votos), .by = c(draw, cod, grupo))
}

# Ganador (mayor % medio) y seguridad (% de draws en que es el primero)
seguridad_por <- function(voto) {
  stopifnot(all(abs(summarise(voto, s = sum(pct), .by = c(draw, cod, grupo))$s - 100) < 1e-9))
  ganador <- voto |>
    summarise(pct = mean(pct), .by = c(cod, grupo, partido)) |>
    slice_max(pct, n = 1, by = c(cod, grupo))
  p_gana <- voto |>
    mutate(primero = pct == max(pct), .by = c(draw, cod, grupo)) |>
    semi_join(ganador, by = c("cod", "grupo", "partido")) |>
    summarise(p_gana = mean(primero), .by = c(cod, grupo))
  ganador |>
    left_join(p_gana, by = c("cod", "grupo")) |>
    mutate(nivel = cut(p_gana, c(0, 0.6, 0.8, 0.95, 1.0001), right = FALSE,
                       labels = c("Menos del 60 %", "60-80 %", "80-95 %", "95 % o más")))
}

pie <- paste0("MRP multiencuesta (CIS, 40dB, More in Common y Ateneo del Dato), octubre de 2026.\n",
              "Participación del 70,4 % (la del 23-J). En Navarra, UPN y PP sumados.\n",
              "Ganador: mayor % medio. Seguridad: % de las 1.000 simulaciones (draws de la posterior)\n",
              "en que ese partido es el primero. muestrear-no-es-pecado.es")

dibuja <- function(seguridad, titulo, ncol) {
  provincias_sf |>
    inner_join(seguridad, by = c("codigo_provincia" = "cod"), relationship = "one-to-many") |>
    ggplot() +
    geom_sf(aes(fill = partido, alpha = nivel), colour = "white", linewidth = 0.1) +
    facet_wrap(~grupo, ncol = ncol) +
    scale_fill_manual(values = colores) +
    scale_alpha_manual(values = c(0.2, 0.45, 0.75, 1), drop = FALSE) +
    guides(fill = guide_legend(order = 1, override.aes = list(alpha = 1)),
           alpha = guide_legend(order = 2, override.aes = list(fill = "grey30"))) +
    labs(fill = NULL, alpha = "Gana en el … de las simulaciones",
         title = titulo,
         subtitle = "Si votase el 70,4 %, como en 2023. Color pálido: el ganador cambia de unas simulaciones a otras.",
         caption = pie) +
    theme_void(base_size = 12) +
    theme(plot.title = element_text(face = "bold"),
          plot.subtitle = element_text(colour = "grey30", size = 10),
          plot.caption = element_text(colour = "grey50", hjust = 0, size = 8),
          strip.text = element_text(face = "bold", size = 12),
          legend.position = "bottom", legend.box = "vertical",
          plot.margin = margin(10, 10, 10, 10))
}

# ---- 1. Sin separar por edad ----------------------------------------------------

voto_total <- voto_por("total")
seg_total <- seguridad_por(voto_total)
stopifnot(nrow(seg_total) == 52, !anyNA(seg_total$nivel))

# Comprobación independiente: el ganador sale igual con los votos de 12
# (escenarios.rds, método seg, escenario 0,704)
esc <- readRDS(file.path(dir_completo, "escenarios_seg", "escenarios.rds"))
i_esc <- which(abs(esc$escenarios - 0.704) < 1e-9)
stopifnot(length(i_esc) == 1)
ref <- esc$votos["seg", i_esc, , , ] # draw x provincia x partido
votos_media <- apply(ref, c(2, 3), mean) # provincia x partido
cod_ref <- as.integer(esc$prov_ref$codigo_provincia)
nav <- which(cod_ref == 31)
votos_media[nav, "PP"] <- votos_media[nav, "PP"] + votos_media[nav, "UPN"]
votos_media[nav, "UPN"] <- 0
gan_ref <- tibble(cod = cod_ref,
                  partido = colnames(votos_media)[max.col(votos_media, "first")]) |>
  mutate(partido = if_else(cod == 31 & partido == "PP", "UPN+PP", partido))
comprueba <- inner_join(seg_total |> select(cod, partido), gan_ref, by = "cod", suffix = c("", "_ref"))
stopifnot(nrow(comprueba) == 52, all(comprueba$partido == comprueba$partido_ref))
cat("comprobación del ganador total con escenarios.rds: OK\n")

g_total <- dibuja(seg_total, "Partido más votado por provincia: ¿con qué seguridad?", ncol = 1) +
  theme(strip.text = element_blank())
ggsave(file.path(dir_salida, "mapa_ganador_70_total.png"), g_total,
       width = 7.5, height = 6.5, dpi = 200, bg = "white")

# ---- 2. Por tramos de edad ------------------------------------------------------

seg_tramos <- seguridad_por(voto_por("tramo"))
stopifnot(nrow(seg_tramos) == 52 * 3, !anyNA(seg_tramos$nivel))
g_tramos <- dibuja(seg_tramos, "Partido más votado por provincia y edad: ¿con qué seguridad?", ncol = 3)
ggsave(file.path(dir_salida, "mapa_ganador_70_tramos.png"), g_tramos,
       width = 11, height = 4.8, dpi = 200, bg = "white")

# ---- 3. Por las 7 edades --------------------------------------------------------

seg_edades <- seguridad_por(voto_por("edad"))
stopifnot(nrow(seg_edades) == 52 * 7, !anyNA(seg_edades$nivel))
g_edades <- dibuja(seg_edades, "Partido más votado por provincia y edad: ¿con qué seguridad?", ncol = 4)
ggsave(file.path(dir_salida, "mapa_ganador_70_edades.png"), g_edades,
       width = 13, height = 7.5, dpi = 200, bg = "white")

# ---- Resúmenes ------------------------------------------------------------------

cat("\nProvincias por ganador:\n")
print(bind_rows(Total = seg_total, Tramos = seg_tramos, Edades = seg_edades, .id = "mapa") |>
        count(mapa, grupo, partido) |>
        pivot_wider(names_from = partido, values_from = n, values_fill = 0), n = Inf)
cat("\nRecuadros por nivel de seguridad:\n")
print(bind_rows(Total = seg_total, Tramos = seg_tramos, Edades = seg_edades, .id = "mapa") |>
        count(mapa, nivel) |>
        pivot_wider(names_from = nivel, values_from = n, values_fill = 0))
saveRDS(list(total = seg_total, tramos = seg_tramos, edades = seg_edades),
        file.path(dir_completo, "mapas_ganador_70.rds"))
