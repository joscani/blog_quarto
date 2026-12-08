# Mapas del primer y del segundo partido por provincia, con su % de voto,
# para todas las edades y por tramo de edad (18-34, 35-64, 65+). Participación del 80 % (posterior_celdas_80).
#
# Primero / segundo: partidos con el mayor y el segundo mayor % medio en los
# 1.000 draws. % = media de los draws de votos del partido / votos válidos
# de la provincia (los que van a partido, OTROS o BLANCO). En Navarra, UPN y
# PP sumados.
#
# VARIANTE=semilla_mn: tabla con semilla multinivel y su posterior
# (tabla_post_semilla_mn.rds, posterior_celdas_80_semilla_mn.rds, de
# VARIANTE=semilla_mn Rscript 21_posterior_celdas.R). Sin variable: lo publicado.
#
# Salidas: completo/mapa_primero_segundo_80[_semilla_mn].png (todas las edades)
#          completo/mapa_primero_segundo_80_tramos[_semilla_mn].png (18-34, 35-64, 65+)
#          completo/datos/primero_segundo_80[_semilla_mn].rds
#
#   Rscript 2026/11/mrp-multiencuesta/completo/41_mapa_primero_segundo.R   (~1 min)

pdf(NULL) # que no escriba Rplots.pdf en la raíz del repo
suppressPackageStartupMessages({
  library(tidyverse)
  library(sf)
})

variante <- Sys.getenv("VARIANTE", "")
stopifnot(variante %in% c("", "semilla_mn", "semilla_mn_ct", "semilla_mn_np", "semilla_mn_gp", "semilla_mn_lr", "semilla_mn_lr_np24", "semilla_mn_lr_c24"))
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
             UPN = "#0A3A80", "UPN+PP" = "#0A3A80", OTROS = "grey60", BLANCO = "grey90")

celdas <- readRDS(file.path(dir_completo, paste0("tabla_post", suf, ".rds"))) |>
  mutate(tramo = factor(case_when(edad %in% c("18-20", "21-24", "25-34") ~ "18-34",
                                  edad == "65+" ~ "65+",
                                  .default = "35-64"), c("18-34", "35-64", "65+")),
         total = factor("Todas las edades"))
posterior <- readRDS(file.path(dir_completo, paste0("posterior_celdas_", part_cod, suf, ".rds")))
provincias_sf <- readRDS(file.path(dir_completo, "provincias_sf.rds"))
partidos <- setdiff(names(posterior), c("draw", "celda", "part"))
stopifnot(nrow(posterior) == 1000 * nrow(celdas))

# % de voto por draw y provincia; en Navarra (31), UPN y PP sumados
voto_por <- function(grupo) {
  v <- posterior |>
    inner_join(select(celdas, celda, N, cod, grupo = all_of(grupo)), by = "celda") |>
    summarise(across(all_of(partidos), ~ sum(N * part * .x)), .by = c(draw, cod, grupo)) |>
    pivot_longer(all_of(partidos), names_to = "partido", values_to = "votos") |>
    mutate(partido = if_else(cod == 31 & partido %in% c("UPN", "PP"), "UPN+PP", partido)) |>
    summarise(votos = sum(votos), .by = c(draw, cod, grupo, partido)) |>
    mutate(pct = 100 * votos / sum(votos), .by = c(draw, cod, grupo))
  stopifnot(all(abs(summarise(v, s = sum(pct), .by = c(draw, cod, grupo))$s - 100) < 1e-9))
  v
}

# primero y segundo por % medio; P(ser primero) y P(ser segundo) en los draws
puestos <- function(voto) {
  m <- voto |>
    mutate(puesto = rank(-pct, ties.method = "first"), .by = c(draw, cod, grupo)) |>
    summarise(pct = mean(pct), p1 = mean(puesto == 1), p2 = mean(puesto == 2),
              .by = c(cod, grupo, partido)) |>
    arrange(cod, grupo, desc(pct)) |>
    mutate(posicion = row_number(), .by = c(cod, grupo)) |>
    filter(posicion <= 2) |>
    mutate(posicion = factor(posicion, 1:2, c("Primer partido", "Segundo partido")),
           p_puesto = if_else(posicion == "Primer partido", p1, p2)) |>
    mutate(nivel = cut(p_puesto, c(0, 0.6, 0.8, 0.95, 1.0001), right = FALSE,
                       labels = c("Menos del 60 %", "60-80 %", "80-95 %", "95 % o más")))
  stopifnot(!anyNA(m$nivel))
  n_grupos <- n_distinct(m$grupo)
  stopifnot(nrow(m) == 52 * 2 * n_grupos, !anyNA(m$pct),
            all(m$pct[m$posicion == "Primer partido"] >= m$pct[m$posicion == "Segundo partido"]))
  m
}
medias <- puestos(voto_por("total"))
medias_tramo <- puestos(voto_por("tramo"))

# Comprobación independiente del primero: votos medios por provincia sumados
# directamente sobre draws y celdas (otro orden de agregación).
rec <- posterior |>
  inner_join(select(celdas, celda, N, cod), by = "celda") |>
  mutate(across(all_of(partidos), ~ N * part * .x)) |>
  summarise(across(all_of(partidos), sum), .by = cod)
m <- as.matrix(rec[, partidos])
m[rec$cod == 31, "PP"] <- m[rec$cod == 31, "PP"] + m[rec$cod == 31, "UPN"]
m[rec$cod == 31, "UPN"] <- 0
gan_rec <- tibble(cod = rec$cod, partido = colnames(m)[max.col(m, "first")]) |>
  mutate(partido = if_else(cod == 31 & partido == "PP", "UPN+PP", partido))
comp <- medias |> filter(posicion == "Primer partido") |>
  inner_join(gan_rec, by = "cod", suffix = c("", "_rec"))
stopifnot(nrow(comp) == 52, all(comp$partido == comp$partido_rec))
cat("comprobación del primer partido con la suma directa de votos: OK\n")


pie <- paste0("MRP multiencuesta (CIS, 40dB, More in Common y Ateneo del Dato), octubre de 2026.\n",
              "Participación del ", part_txt, ". % sobre voto válido, media de 1.000 simulaciones (draws de la posterior).\n",
              "En Navarra, UPN y PP sumados.",
              switch(variante, semilla_mn = " Tabla de postestratificación con semilla multinivel (provisional).",
         semilla_mn_ct = " Semilla multinivel y efecto edad x comunidad en el voto (provisional).",
         semilla_mn_np = " Semilla multinivel y predictor de grupo para los de 18-20 (provisional).",
         semilla_mn_gp = " Semilla multinivel y predictor de grupo (23-J por provincia) en el voto (provisional).",
         semilla_mn_lr_c24 = " Semilla multinivel, recuerdo latente de los 18-20 y predictor de grupo de 18-24 (provisional).", ""),
              "\nmuestrear-no-es-pecado.es")

dibuja <- function(m, filas, tam) {
  et <- provincias_sf |>
    inner_join(m, by = c("codigo_provincia" = "cod"), relationship = "one-to-many") |>
    mutate(texto = sprintf("%s\n%.0f", partido, pct))
  pt <- suppressWarnings(st_point_on_surface(et))
  ggplot(et) +
    geom_sf(aes(fill = partido, alpha = nivel), colour = "white", linewidth = 0.15) +
    geom_sf_text(data = pt, aes(label = texto), size = tam, lineheight = 0.85,
                 colour = "black", fontface = "bold") +
    facet_grid(rows = vars(!!sym(filas[1])), cols = vars(!!sym(filas[2])), switch = "y") +
    scale_fill_manual(values = colores) +
    scale_alpha_manual(values = c(0.2, 0.45, 0.75, 1), drop = FALSE) +
    guides(fill = guide_legend(order = 1, override.aes = list(alpha = 1)),
           alpha = guide_legend(order = 2, override.aes = list(fill = "grey30"))) +
    labs(fill = NULL, alpha = "Ocupa ese puesto en el … de las simulaciones", x = NULL, y = NULL, caption = pie) +
    theme_void(base_size = 12) +
    theme(plot.title = element_text(face = "bold"),
          plot.subtitle = element_text(colour = "grey30", size = 10),
          plot.caption = element_text(colour = "grey50", hjust = 0, size = 8),
          strip.text = element_text(face = "bold", size = 12),
          strip.text.y.left = element_text(angle = 90),
          legend.position = "bottom", legend.box = "vertical",
          plot.margin = margin(10, 10, 10, 10))
}

g <- dibuja(mutate(medias, nada = ""), c("nada", "posicion"), 1.9) +
  labs(title = "Primer y segundo partido por provincia",
       subtitle = paste0("Partido y % de voto. Si votase el ", part_txt, ". Color pálido: el puesto cambia de unas simulaciones a otras."))
f_png <- file.path(dir_salida, paste0("mapa_primero_segundo_", part_cod, "", suf, ".png"))
suppressWarnings(ggsave(f_png, g, width = 13, height = 6.5, dpi = 250, bg = "white"))

g_t <- dibuja(medias_tramo, c("posicion", "grupo"), 1.4) +
  labs(title = "Primer y segundo partido por provincia y edad",
       subtitle = paste0("Partido y % de voto dentro de cada tramo. Si votase el ", part_txt, ". Color pálido: el puesto cambia de unas simulaciones a otras."))
f_png_t <- file.path(dir_salida, paste0("mapa_primero_segundo_", part_cod, "_tramos", suf, ".png"))
suppressWarnings(ggsave(f_png_t, g_t, width = 16, height = 11, dpi = 250, bg = "white"))
saveRDS(list(total = medias, tramos = medias_tramo),
        file.path(dir_completo, paste0("primero_segundo_", part_cod, "", suf, ".rds")))

cat("\nProvincias por partido y puesto:\n")
print(bind_rows(medias, medias_tramo) |> count(grupo, posicion, partido) |>
        pivot_wider(names_from = c(grupo, posicion), values_from = n, values_fill = 0), width = 200)
cat("\nProvincias más ajustadas (diferencia primero - segundo < 3 puntos):\n")
print(medias |> select(cod, posicion, partido, pct) |>
        pivot_wider(names_from = posicion, values_from = c(partido, pct)) |>
        mutate(dif = `pct_Primer partido` - `pct_Segundo partido`) |>
        filter(dif < 3) |> arrange(dif) |>
        left_join(st_drop_geometry(provincias_sf) |> select(cod = codigo_provincia, any_of("provincia")), by = "cod"),
      n = Inf)
cat("guardado:", f_png, "\n", f_png_t, "\n")
