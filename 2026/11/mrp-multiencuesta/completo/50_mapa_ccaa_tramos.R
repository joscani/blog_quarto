# Primer y segundo partido por COMUNIDAD y tramo de edad (16 nov 2026).
# Como 41_mapa_primero_segundo.R, pero agregando por comunidad: menos ruido que
# por provincia. % de voto válido, participación del 80 %, media de 1.000 draws;
# P = proporción de draws en que el partido ocupa ese puesto. En Navarra, UPN y PP
# sumados (van juntos el 29-N).
#
# VARIANTE=semilla_mn_gp: el modelo nuevo; sin variable: lo publicado.
# Salidas: completo/mapa_ccaa_tramos_80[_variante].png, completo/datos/ccaa_tramos_80[_variante].rds
#
#   VARIANTE=semilla_mn_gp Rscript 2026/11/mrp-multiencuesta/completo/50_mapa_ccaa_tramos.R

pdf(NULL) # que no escriba Rplots.pdf en la raíz del repo
suppressPackageStartupMessages({
  library(tidyverse)
  library(sf)
})
variante <- Sys.getenv("VARIANTE", "")
stopifnot(variante %in% c("", "semilla_mn", "semilla_mn_gp", "semilla_mn_lr", "semilla_mn_lr_np24", "semilla_mn_lr_c24"))
suf <- if (variante == "") "" else paste0("_", variante)
# FUENTE=numpyro (18 nov 2026): salidas de 21 con FUENTE=numpyro (sufijo _numpyro)
if (Sys.getenv("FUENTE", "stan") == "numpyro") suf <- paste0(suf, "_numpyro")
# SUF_EXTRA (18 nov 2026): p. ej. "_casa_sin40dB" (21 con CASA=... CASA_COMPLETO=1)
suf <- paste0(suf, Sys.getenv("SUF_EXTRA", ""))
# PART=70 (18 nov 2026): posterior_celdas_70 (participación del 23-J, 70,4 %), como el post IV;
# por defecto, 80. Ficheros y textos llevan la participación.
part_cod <- Sys.getenv("PART", "80")
stopifnot(part_cod %in% c("70", "80"))
part_txt <- if (part_cod == "70") "70,4 %" else "80 %"
dir_completo <- here::here("2026/11/mrp-multiencuesta/completo/datos")
dir_salida <- here::here("2026/11/mrp-multiencuesta/completo")

colores <- c(PP = "#1D84CE", PSOE = "#E30613", VOX = "#5AC035", SUMAR = "#E5007D",
             PODEMOS = "#6B2E68", ERC = "#FFB232", JUNTS = "#00C3B2", BILDU = "#00A39A",
             PNV = "#008135", BNG = "#ADCFEF", CCA = "#FFD700", AA = "#2E8B57",
             "UPN+PP" = "#0A3A80", OTROS = "grey60", BLANCO = "grey90")

celdas <- readRDS(file.path(dir_completo, paste0("tabla_post", suf, ".rds"))) |>
  mutate(grupo = factor(case_when(edad %in% c("18-20", "21-24", "25-34") ~ "18-34",
                                  edad == "65+" ~ "65+", .default = "35-64"),
                        c("18-34", "35-64", "65+")))
posterior <- readRDS(file.path(dir_completo, paste0("posterior_celdas_", part_cod, suf, ".rds")))
partidos <- setdiff(names(posterior), c("draw", "celda", "part"))
stopifnot(nrow(posterior) == 1000 * nrow(celdas))

voto <- posterior |>
  inner_join(select(celdas, celda, N, ccaa, grupo), by = "celda") |>
  summarise(across(all_of(partidos), ~ sum(N * part * .x)), .by = c(draw, ccaa, grupo)) |>
  pivot_longer(all_of(partidos), names_to = "partido", values_to = "votos") |>
  mutate(partido = if_else(ccaa == "Navarra" & partido %in% c("UPN", "PP"), "UPN+PP", partido)) |>
  summarise(votos = sum(votos), .by = c(draw, ccaa, grupo, partido)) |>
  mutate(pct = 100 * votos / sum(votos), .by = c(draw, ccaa, grupo))
stopifnot(all(abs(summarise(voto, s = sum(pct), .by = c(draw, ccaa, grupo))$s - 100) < 1e-9))

puestos <- voto |>
  mutate(puesto = rank(-pct, ties.method = "first"), .by = c(draw, ccaa, grupo)) |>
  summarise(pct = mean(pct), p1 = mean(puesto == 1), p2 = mean(puesto == 2), .by = c(ccaa, grupo, partido)) |>
  arrange(ccaa, grupo, desc(pct)) |>
  mutate(posicion = row_number(), .by = c(ccaa, grupo)) |>
  filter(posicion <= 2) |>
  mutate(posicion = factor(posicion, 1:2, c("Primer partido", "Segundo partido")),
         p_puesto = if_else(posicion == "Primer partido", p1, p2)) |>
  mutate(nivel = cut(p_puesto, c(0, 0.6, 0.8, 0.95, 1.0001), right = FALSE,
                     labels = c("Menos del 60 %", "60-80 %", "80-95 %", "95 % o más")))
stopifnot(nrow(puestos) == 19 * 3 * 2, !anyNA(puestos$pct), !anyNA(puestos$nivel))

# geometría: provincias unidas por comunidad
prov_ccaa <- celdas |> distinct(cod, ccaa)
ccaa_sf <- readRDS(file.path(dir_completo, "provincias_sf.rds")) |>
  inner_join(prov_ccaa, by = c("codigo_provincia" = "cod")) |>
  group_by(ccaa) |> summarise(.groups = "drop")
stopifnot(nrow(ccaa_sf) == 19)

et <- ccaa_sf |> inner_join(puestos, by = "ccaa", relationship = "one-to-many") |>
  mutate(texto = sprintf("%s\n%.0f", partido, pct))
pt <- suppressWarnings(st_point_on_surface(et))
pie <- paste0("MRP multiencuesta (CIS, 40dB, More in Common y Ateneo del Dato), octubre de 2026. Participación del ", part_txt, ".\n",
              "% de voto válido dentro de cada tramo, media de 1.000 simulaciones. En Navarra, UPN y PP sumados.",
              if (variante == "semilla_mn_gp") " Semilla multinivel y predictor de grupo (provisional)."
              else if (variante == "semilla_mn_lr_c24") " Semilla multinivel, recuerdo latente de los 18-20 y predictor de grupo de 18-24 (provisional)." else "",
              "\nmuestrear-no-es-pecado.es")
g <- ggplot(et) +
  geom_sf(aes(fill = partido, alpha = nivel), colour = "white", linewidth = 0.2) +
  geom_sf_text(data = pt, aes(label = texto), size = 2.2, lineheight = 0.85, fontface = "bold") +
  facet_grid(rows = vars(posicion), cols = vars(grupo), switch = "y") +
  scale_fill_manual(values = colores) +
  scale_alpha_manual(values = c(0.2, 0.45, 0.75, 1), drop = FALSE) +
  guides(fill = guide_legend(order = 1, override.aes = list(alpha = 1)),
         alpha = guide_legend(order = 2, override.aes = list(fill = "grey30"))) +
  labs(fill = NULL, alpha = "Ocupa ese puesto en el … de las simulaciones", title = "Primer y segundo partido por comunidad y edad",
       subtitle = paste0("Partido y % de voto dentro de cada tramo. Si votase el ", part_txt, ". Color pálido: el puesto cambia de unas simulaciones a otras."), caption = pie) +
  theme_void(base_size = 12) +
  theme(plot.title = element_text(face = "bold"), plot.subtitle = element_text(colour = "grey30", size = 10),
        plot.caption = element_text(colour = "grey50", hjust = 0, size = 8),
        strip.text = element_text(face = "bold", size = 12), strip.text.y.left = element_text(angle = 90),
        legend.position = "bottom", legend.box = "vertical", plot.margin = margin(10, 10, 10, 10))
f_png <- file.path(dir_salida, paste0("mapa_ccaa_tramos_", part_cod, "", suf, ".png"))
suppressWarnings(ggsave(f_png, g, width = 16, height = 11, dpi = 250, bg = "white"))
saveRDS(puestos, file.path(dir_completo, paste0("ccaa_tramos_", part_cod, "", suf, ".rds")))
print(as.data.frame(puestos |> filter(posicion == "Primer partido") |> select(ccaa, grupo, partido, pct, p1) |>
                      mutate(across(where(is.double), ~ round(.x, 2))) |> pivot_wider(names_from = grupo, values_from = c(partido, pct, p1))),
      row.names = FALSE)
cat("guardado:", f_png, "\n")
