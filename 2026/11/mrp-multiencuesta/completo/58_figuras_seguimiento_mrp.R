# Seguimiento frente a MRP (18 nov 2026, post V): tres figuras.
#   1. Ganador por provincia en cada método, con su % (voto a candidaturas, sin blancos).
#   2. Escaños en España por partido: media e intervalo del 90 % en cada método.
#   3. Escaños por provincia en cada método (pesas: un punto por método).
# MRP: c24 (NumPyro), participación del 70,4 %, método "seg" de 12; los escaños por
#   provincia se rehacen aquí con el D'Hondt de 12 (umbral del 3 % sobre voto válido con
#   blancos; UPN y PP juntos en Navarra) y se comprueba que suman lo de escenarios.rds.
# Seguimiento: 2026/10/full-bayesian/vivo/conjunto_sim.rds (prov_voto, prov_escanos).
# En las figuras de escaños, UPN va sumado al PP en los dos métodos.
#
#   Rscript 2026/11/mrp-multiencuesta/completo/58_figuras_seguimiento_mrp.R
# Salidas (completo/): fig_ganador_seguimiento_mrp_70.png, fig_escanos_espana_seguimiento_mrp_70.png,
#   fig_escanos_provincia_seguimiento_mrp_70.png, fig_distribucion_escanos_{grandes,pequenos}_seguimiento_mrp_70.png; completo/datos/figuras_seguimiento_mrp_70.rds

pdf(NULL)
suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(ggplot2)
  library(sf)
})
options(width = 150)
d <- here::here("2026/11/mrp-multiencuesta/completo/datos")
dir_salida <- here::here("2026/11/mrp-multiencuesta/completo")
suf <- "_semilla_mn_lr_c24_numpyro"
colores <- c(PP = "#1D84CE", PSOE = "#E30613", VOX = "#5AC035", SUMAR = "#E5007D",
             PODEMOS = "#6B2E68", ERC = "#FFB232", JUNTS = "#00C3B2", BILDU = "#00A39A",
             PNV = "#008135", BNG = "#ADCFEF", CC = "#FFD700", AA = "#2E8B57", SALF = "#7A7A7A",
             UPN = "#0A3A80", "UPN+PP" = "#0A3A80", OTROS = "grey60")
metodos <- c(seguimiento = "Seguimiento (proyección del 23-J)", mrp = "MRP (encuestas por provincia)")
pie <- paste0("Seguimiento: pronóstico para el 29-N, voto nacional del metaanálisis repartido con el patrón del 23-J.\n",
              "MRP: CIS, 40dB, More in Common y Ateneo del Dato (junio-octubre de 2026), participación del 70,4 %.\n",
              "muestrear-no-es-pecado.es")

# ---- datos ---------------------------------------------------------------------
cmp <- readRDS(file.path(d, paste0("compara_seguimiento", suf, ".rds")))$comparacion # 56_compara_seguimiento.R
x <- readRDS(here::here("2026/10/full-bayesian/vivo/conjunto_sim.rds"))
e <- readRDS(file.path(d, "escenarios_seg_numpyro_semilla_mn_lr_c24", "escenarios.rds"))
prov_ref <- e$prov_ref
stopifnot(identical(dimnames(x$prov_escanos)[[2]], prov_ref$provincia), sum(prov_ref$diputados) == 350)

# ---- 1. ganador por provincia ------------------------------------------------------
gan <- cmp |>
  select(provincia, partido, seguimiento = pct_seguimiento, mrp = pct_mrp) |>
  pivot_longer(c(seguimiento, mrp), names_to = "metodo", values_to = "pct") |>
  mutate(partido = if_else(provincia == "Navarra" & partido %in% c("PP", "UPN"), "UPN+PP", partido)) |>
  summarise(pct = sum(pct), .by = c(metodo, provincia, partido)) |>
  slice_max(pct, n = 1, by = c(metodo, provincia), with_ties = FALSE)
stopifnot(nrow(gan) == 2 * 52)
cat("ganadores distintos:", sum(table(gan$provincia, gan$partido)[, ] == 1) / 2, "(provincias con distinto partido)\n")
prov_sf <- readRDS(file.path(d, "provincias_sf.rds")) |>
  mutate(cod = as.integer(codigo_provincia)) |>
  left_join(prov_ref |> transmute(cod = as.integer(codigo_provincia), provincia), by = "cod")
stopifnot(!anyNA(prov_sf$provincia), setequal(prov_sf$provincia, gan$provincia))
mapa <- prov_sf |> inner_join(gan, by = "provincia", relationship = "many-to-many") |>
  mutate(metodo = factor(metodos[metodo], metodos),
         texto = paste0(partido, "\n", format(round(pct), nsmall = 0)))
stopifnot(nrow(mapa) == 104)
pt <- suppressWarnings(st_point_on_surface(mapa))
g1 <- ggplot(mapa) +
  geom_sf(aes(fill = partido), colour = "white", linewidth = 0.15) +
  geom_sf_text(data = pt, aes(label = texto), size = 1.9, lineheight = 0.85, fontface = "bold", colour = "grey10") +
  scale_fill_manual(values = colores, name = NULL) +
  facet_wrap(~metodo) +
  labs(title = "Partido más votado por provincia: proyección del 23-J frente a MRP",
       subtitle = "% de voto a candidaturas (sin blancos), media de las simulaciones. En Navarra, UPN y PP sumados. OTROS en Soria y Teruel: sobre todo Soria ¡Ya! y Teruel Existe (solo en el seguimiento).",
       caption = pie) +
  theme_void(base_size = 11) +
  theme(plot.title = element_text(face = "bold"), plot.subtitle = element_text(colour = "grey30", size = 9),
        plot.caption = element_text(colour = "grey45", size = 7.5, hjust = 0), strip.text = element_text(face = "bold", size = 11),
        legend.position = "bottom", plot.background = element_rect(fill = "white", colour = NA))
f1 <- file.path(dir_salida, "fig_ganador_seguimiento_mrp_70.png")
suppressWarnings(ggsave(f1, g1, width = 14, height = 7.5, dpi = 250, bg = "white"))

# ---- 2. escaños por provincia y draw en cada método ---------------------------------
dhondt <- function(v, escanos) { # el de 12_escenarios_voto_seg.R
  r <- setNames(numeric(length(v)), names(v))
  for (i in seq_len(escanos)) {
    k <- which.max(v / (r + 1))
    r[k] <- r[k] + 1
  }
  r
}
i_e <- which(abs(e$escenarios - 0.704) < 1e-9)
stopifnot(length(i_e) == 1)
i_nav <- which(as.integer(prov_ref$codigo_provincia) == 31)
# D'Hondt por draw y provincia (no se vectoriza: el reparto es secuencial), para un método de 12
escanos_mrp <- function(metodo) {
  vot <- e$votos[metodo, i_e, , , ] # draw x provincia x partido
  out <- array(0, dim(vot), dimnames(vot))
  for (k in seq_len(dim(vot)[1])) for (i in seq_len(52)) {
    v <- vot[k, i, ]
    if (i == i_nav) { v["PP"] <- v["PP"] + v["UPN"]; v["UPN"] <- 0 }
    v <- v / sum(v)
    v[v < 0.03] <- 0
    v[c("OTROS", "BLANCO")] <- 0
    out[k, i, ] <- dhondt(v, prov_ref$diputados[i])
  }
  tot_ref <- e$totales[metodo, i_e, , ]
  stopifnot(all(apply(out, 1, sum) == 350),
            max(abs(apply(out, c(1, 3), sum)[, colnames(tot_ref)] - tot_ref)) == 0) # = 12
  dimnames(out)[[2]] <- prov_ref$provincia
  out
}
esc_mrp <- escanos_mrp("seg")
esc_mrp_celda <- escanos_mrp("celda") # el otro extremo del rango (decisión del 18 nov)
nom_seg <- c(PP = "PP", PSOE = "PSOE", VOX = "VOX", SUMAR = "SUMAR", PODEMOS = "PODEMOS", SALF = "SALF",
             Junts = "JUNTS", ERC = "ERC", PNV = "PNV", "EH Bildu" = "BILDU", BNG = "BNG", CC = "CC",
             UPN = "UPN", RESTO = "OTROS", AA = "AA")
largo <- function(a, metodo, renombra = NULL) {
  out <- as.data.frame.table(a, responseName = "escanos", stringsAsFactors = FALSE) |>
    setNames(c("draw", "provincia", "partido", "escanos")) |>
    mutate(draw = as.integer(factor(draw, unique(draw))), metodo = metodo)
  if (!is.null(renombra)) out$partido <- unname(renombra[out$partido])
  out |> mutate(partido = case_when(partido == "UPN" ~ "PP", partido == "CCA" ~ "CC", TRUE ~ partido)) |>
    summarise(escanos = sum(escanos), .by = c(metodo, draw, provincia, partido))
}
ep <- bind_rows(largo(esc_mrp, "mrp"), largo(x$prov_escanos, "seguimiento", nom_seg)) |>
  filter(!partido %in% c("OTROS", "BLANCO"))
chk <- ep |> summarise(s = sum(escanos), .by = c(metodo, draw))
stopifnot(all(chk$s == 350))

# ---- 2a. España ----
metodos_nac <- c(seguimiento = metodos[["seguimiento"]], mrp = "MRP, método seg (votan todos los seguros)",
                 mrp_celda = "MRP, método celda (seguros y dudosos en su proporción)")
nac <- bind_rows(ep, largo(esc_mrp_celda, "mrp_celda") |> filter(!partido %in% c("OTROS", "BLANCO"))) |>
  summarise(escanos = sum(escanos), .by = c(metodo, draw, partido)) |>
  summarise(media = mean(escanos), q5 = quantile(escanos, .05), q95 = quantile(escanos, .95), .by = c(metodo, partido)) |>
  filter(media >= 0.5 | q95 >= 1)
orden <- nac |> summarise(m = max(media), .by = partido) |> arrange(m) |> pull(partido)
nac <- nac |> mutate(partido = factor(partido, orden), metodo = factor(metodos_nac[metodo], metodos_nac))
cat("\n== Escaños en España (media [5 %, 95 %]) ==\n")
nac |> mutate(txt = sprintf("%.1f [%.0f-%.0f]", media, q5, q95)) |> select(partido, metodo, txt) |>
  pivot_wider(names_from = metodo, values_from = txt) |> arrange(desc(partido)) |> as.data.frame() |> print(row.names = FALSE)
g2 <- ggplot(nac, aes(y = partido, x = media, colour = metodo)) +
  geom_linerange(aes(xmin = q5, xmax = q95), linewidth = 2, alpha = 0.35, position = position_dodge(width = 0.75)) +
  geom_point(size = 3, position = position_dodge(width = 0.75)) +
  geom_text(aes(x = q95, label = round(media), group = metodo), position = position_dodge(width = 0.75), hjust = -0.4, size = 3, colour = "grey20") +
  scale_colour_manual(values = c("#7A7A7A", "#1B3A5C", "#6FA8DC"), name = NULL) +
  scale_x_continuous(expand = expansion(mult = c(0.02, 0.08))) +
  labs(title = "Escaños en el Congreso: proyección del 23-J frente a MRP",
       subtitle = paste0("Punto y cifra: media de las simulaciones. Barra: intervalo del 90 %. UPN sumado al PP. ",
                         "Los dos métodos del MRP son los extremos del rango.\n",
                         "Ojo: el intervalo del seguimiento incluye el error histórico de las encuestas; el del MRP, no (solo la incertidumbre del modelo)."),
       x = "escaños", y = NULL, caption = pie) +
  theme_minimal(base_size = 11) +
  theme(plot.title = element_text(face = "bold"), plot.subtitle = element_text(colour = "grey30", size = 9),
        plot.caption = element_text(colour = "grey45", size = 7, hjust = 0), legend.position = "top",
        panel.grid.major.y = element_blank(), panel.grid.minor = element_blank(), plot.background = element_rect(fill = "white", colour = NA))
f2 <- file.path(dir_salida, "fig_escanos_espana_seguimiento_mrp_70.png")
ggsave(f2, g2, width = 10, height = 7, dpi = 250, bg = "white")

# ---- 2b. por provincia: pesas, un panel por partido ----
pr <- ep |> summarise(media = mean(escanos), .by = c(metodo, provincia, partido)) |>
  pivot_wider(names_from = metodo, values_from = media, values_fill = 0) |>
  mutate(dif = mrp - seguimiento)
stopifnot(abs(sum(pr$mrp) - 350) < 1e-6, abs(sum(pr$seguimiento) - 350) < 1e-6)
grandes <- c("PP", "PSOE", "VOX", "SUMAR")
cat("\n== Suma de |MRP - seguimiento| en escaños medios por provincia ==\n")
pr |> summarise(dif_abs = sum(abs(dif)), dif_neta = sum(dif), .by = partido) |> arrange(desc(dif_abs)) |>
  mutate(across(where(is.double), \(v) round(v, 1))) |> as.data.frame() |> print(row.names = FALSE)
orden_prov <- prov_ref |> arrange(diputados, desc(provincia)) |> pull(provincia)
pg <- pr |> filter(partido %in% grandes) |>
  mutate(provincia = factor(provincia, orden_prov), partido = factor(partido, grandes),
         destaca = abs(dif) >= 0.5)
pg_l <- pg |> pivot_longer(c(seguimiento, mrp), names_to = "metodo", values_to = "media") |>
  mutate(metodo = factor(metodos[metodo], metodos))
g3 <- ggplot(pg, aes(y = provincia)) +
  geom_segment(aes(x = seguimiento, xend = mrp, yend = provincia, colour = destaca), linewidth = 0.8) +
  geom_point(data = pg_l, aes(x = media, shape = metodo, fill = partido), size = 2, colour = "grey15", stroke = 0.4) +
  scale_colour_manual(values = c(`FALSE` = "grey80", `TRUE` = "grey25"), guide = "none") +
  scale_shape_manual(values = c(21, 24), name = NULL) +
  scale_fill_manual(values = colores, guide = "none") +
  facet_grid(~partido, scales = "free_x", space = "free_x") +
  scale_x_continuous(breaks = scales::breaks_pretty(n = 4), labels = scales::label_number(decimal.mark = ","),
                     expand = expansion(mult = c(0.05, 0.08))) +
  labs(title = "Escaños por provincia: proyección del 23-J frente a MRP",
       subtitle = "Escaños medios en las simulaciones. Provincias ordenadas por diputados. Línea oscura: diferencia de medio escaño o más. UPN sumado al PP.",
       x = "escaños (media)", y = NULL, caption = pie) +
  theme_minimal(base_size = 10) +
  theme(plot.title = element_text(face = "bold"), plot.subtitle = element_text(colour = "grey30", size = 8.5),
        plot.caption = element_text(colour = "grey45", size = 7, hjust = 0), legend.position = "top",
        axis.text.y = element_text(size = 7), panel.grid.minor = element_blank(), panel.grid.major.y = element_line(colour = "grey94"),
        strip.text = element_text(face = "bold"), panel.spacing.x = unit(1.2, "lines"),
        plot.background = element_rect(fill = "white", colour = NA))
f3 <- file.path(dir_salida, "fig_escanos_provincia_seguimiento_mrp_70.png")
ggsave(f3, g3, width = 12, height = 11, dpi = 250, bg = "white")

cat("\n== Provincias y partidos con diferencia de medio escaño o más ==\n")
pr |> filter(abs(dif) >= 0.5) |> arrange(desc(abs(dif))) |>
  mutate(across(where(is.double), \(v) round(v, 1))) |> as.data.frame() |> print(row.names = FALSE)
# ---- 4. distribución de escaños en España (como fig-escanos-grandes del seguimiento) ----
# Crestas superpuestas por partido: seguimiento (claro, 6.000 simulaciones) y MRP
# (oscuro, 1.000). Línea blanca: media; discontinua: escaños del 23-J (Sumar con Podemos).
dist <- ep |> summarise(escanos = sum(escanos), .by = c(metodo, draw, partido))
ref_23j <- tibble(partido = c("PP", "PSOE", "VOX", "SUMAR"), escanos = c(138, 121, 33, 31)) # PP + UPN
grandes_o <- c("SUMAR", "VOX", "PSOE", "PP")
dg <- dist |> filter(partido %in% grandes_o) |> mutate(partido = factor(partido, grandes_o),
                                                       metodo = factor(metodos[metodo], metodos))
rg <- dg |> summarise(media = mean(escanos), lo = quantile(escanos, .05), hi = quantile(escanos, .95), .by = c(partido, metodo))
cat("\n== Escaños de los grandes (media, IC90) ==\n"); print(as.data.frame(mutate(rg, across(where(is.double), \(v) round(v, 1)))), row.names = FALSE)
y_m <- c(0.05, 0) # MRP algo más arriba para que se vea su cifra
g4 <- ggplot(dg, aes(escanos, partido)) +
  ggridges::geom_density_ridges(aes(fill = partido, alpha = metodo, group = interaction(partido, metodo)),
                                scale = 0.95, bandwidth = 1.5, colour = "grey30", linewidth = 0.2) +
  geom_segment(data = rg, aes(x = media, xend = media, y = as.numeric(partido), yend = as.numeric(partido) + 0.5,
                              linetype = metodo), colour = "white", linewidth = 0.8) +
  geom_segment(data = ref_23j |> mutate(partido = factor(partido, grandes_o)),
               aes(x = escanos, xend = escanos, y = as.numeric(partido), yend = as.numeric(partido) + 0.85),
               colour = "grey20", linewidth = 0.5, linetype = "dashed", inherit.aes = FALSE) +
  geom_text(data = rg, aes(x = media + if_else(partido == "SUMAR", 14, 0), # SUMAR: a la derecha de su curva, que es alta
                           y = as.numeric(partido) + if_else(partido == "SUMAR", 0.35, 0.62) + if_else(metodo == metodos[["mrp"]], 0.18, 0),
                           label = paste0(round(media), if_else(metodo == metodos[["mrp"]], " MRP", " seg."))),
            size = 3.2, fontface = "bold", colour = "grey15") +
  scale_fill_manual(values = colores, guide = "none") +
  scale_alpha_manual(values = c(0.35, 0.9), name = NULL) +
  scale_linetype_manual(values = c("solid", "solid"), guide = "none") +
  scale_x_continuous(breaks = scales::breaks_width(20), expand = expansion(mult = 0.03)) +
  labs(title = "¿Cuántos escaños? Proyección del 23-J frente a MRP",
       subtitle = paste0("Distribución en las simulaciones (claro: seguimiento; oscuro: MRP). Línea blanca y cifra: media. ",
                         "Discontinua: 23-J (Sumar con Podemos). UPN sumado al PP.\n",
                         "El seguimiento incluye el error histórico de las encuestas; el MRP, no: por eso su curva es más estrecha."),
       x = "Escaños", y = NULL, caption = pie) +
  theme_minimal(base_size = 12) +
  theme(plot.title = element_text(face = "bold"), plot.subtitle = element_text(colour = "grey30", size = 9),
        plot.caption = element_text(colour = "grey45", size = 7, hjust = 0), legend.position = "top",
        panel.grid.major.y = element_blank(), panel.grid.minor = element_blank(), plot.background = element_rect(fill = "white", colour = NA))
f4 <- file.path(dir_salida, "fig_distribucion_escanos_grandes_seguimiento_mrp_70.png")
suppressMessages(ggsave(f4, g4, width = 10, height = 6.5, dpi = 250, bg = "white"))

# ---- 5. partidos pequeños: % de simulaciones con cada número de escaños ----
peq <- c("ERC", "JUNTS", "BILDU", "PNV", "BNG", "CC", "PODEMOS", "AA")
dp <- dist |> filter(partido %in% peq) |>
  count(metodo, partido, escanos) |> mutate(p = n / sum(n), .by = c(metodo, partido)) |>
  mutate(partido = factor(partido, peq), metodo = factor(metodos[metodo], metodos))
stopifnot(all(abs(summarise(dp, s = sum(p), .by = c(metodo, partido))$s - 1) < 1e-9))
g5 <- ggplot(dp, aes(escanos, p, fill = metodo)) +
  geom_col(position = position_dodge2(preserve = "single", padding = 0.1), width = 0.85) +
  facet_wrap(~partido, scales = "free", ncol = 4) +
  scale_fill_manual(values = c("#BDBDBD", "#1B3A5C"), name = NULL) +
  scale_x_continuous(breaks = scales::breaks_width(1)) +
  scale_y_continuous(labels = scales::label_percent(accuracy = 1), expand = expansion(mult = c(0, 0.05))) +
  labs(title = "Partidos pequeños: escaños en las simulaciones",
       subtitle = "% de simulaciones con cada número de escaños. El seguimiento incluye el error histórico; el MRP, no.",
       x = "Escaños", y = NULL, caption = pie) +
  theme_minimal(base_size = 11) +
  theme(plot.title = element_text(face = "bold"), plot.subtitle = element_text(colour = "grey30", size = 9),
        plot.caption = element_text(colour = "grey45", size = 7, hjust = 0), legend.position = "top",
        panel.grid.minor = element_blank(), panel.grid.major.x = element_blank(), strip.text = element_text(face = "bold"),
        plot.background = element_rect(fill = "white", colour = NA))
f5 <- file.path(dir_salida, "fig_distribucion_escanos_pequenos_seguimiento_mrp_70.png")
ggsave(f5, g5, width = 11, height = 6, dpi = 250, bg = "white")
cat("\nguardado:", f4, "\n        ", f5, "\n")

# ---- 6. escaños con el MRP de cada casa (CASA= en 21_posterior_celdas.R) ----------
# Mismo modelo y misma tabla; en vez de la casa media, el efecto de una sola casa. Junto a
# la casa media (método seg) y el seguimiento. Media e IC90 de 1.000 draws.
casas <- c(CIS = "CIS", "40dB" = "40dB", "More in Common" = "More_in_Common", "Ateneo del Dato" = "Ateneo_del_Dato")
esc_casa <- bind_rows(lapply(names(casas), \(cs) {
  vp <- readRDS(file.path(d, paste0("voto_nacional_casa_", casas[[cs]], "_70", suf, ".rds")))$provincial
  pts_c <- setdiff(names(vp), c("draw", "cod"))
  vp <- vp |> left_join(prov_ref |> transmute(cod = as.integer(codigo_provincia), diputados), by = "cod")
  stopifnot(!anyNA(vp$diputados), nrow(vp) == 1000 * 52)
  m <- as.matrix(vp[pts_c])
  e_m <- t(vapply(seq_len(nrow(vp)), \(i) { # D'Hondt de 12, fila a fila (secuencial)
    v <- m[i, ]
    if (vp$cod[i] == 31) { v["PP"] <- v["PP"] + v["UPN"]; v["UPN"] <- 0 }
    v <- v / sum(v); v[v < 0.03] <- 0; v[c("OTROS", "BLANCO")] <- 0
    dhondt(v, vp$diputados[i])
  }, numeric(length(pts_c))))
  colnames(e_m) <- pts_c
  tot <- rowsum(e_m, vp$draw)
  stopifnot(all(rowSums(tot) == 350))
  as_tibble(tot) |> mutate(draw = seq_len(n()), metodo = cs)
}))
dist_casa <- esc_casa |> mutate(PP_VOX = PP + VOX) |>
  select(metodo, draw, PP, PSOE, VOX, SUMAR, PP_VOX) |>
  pivot_longer(-c(metodo, draw), names_to = "partido", values_to = "escanos")
otros <- dist |> filter(partido %in% c("PP", "PSOE", "VOX", "SUMAR")) |>
  bind_rows(dist |> filter(partido %in% c("PP", "VOX")) |> summarise(escanos = sum(escanos), .by = c(metodo, draw)) |> mutate(partido = "PP_VOX")) |>
  mutate(metodo = c(mrp = "Casa media (MRP)", seguimiento = "Seguimiento")[metodo])
orden_m <- c("Seguimiento", "CIS", "Ateneo del Dato", "Casa media (MRP)", "More in Common", "40dB")
ec <- bind_rows(dist_casa, otros) |>
  summarise(media = mean(escanos), lo = quantile(escanos, .05), hi = quantile(escanos, .95), .by = c(metodo, partido)) |>
  mutate(metodo = factor(metodo, rev(orden_m)),
         partido = factor(partido, c("PP", "PSOE", "VOX", "SUMAR", "PP_VOX"), c("PP", "PSOE", "VOX", "SUMAR", "PP + VOX")))
stopifnot(!anyNA(ec$metodo), nrow(ec) == 6 * 5)
cat("\n== Escaños con el MRP de cada casa (media [IC90]) ==\n")
ec |> mutate(txt = sprintf("%.0f [%.0f-%.0f]", media, lo, hi)) |> select(metodo, partido, txt) |>
  pivot_wider(names_from = partido, values_from = txt) |> arrange(desc(metodo)) |> as.data.frame() |> print(row.names = FALSE)
col_m <- c("Seguimiento" = "#7A7A7A", "Casa media (MRP)" = "#1B3A5C", CIS = "#6FA8DC", "Ateneo del Dato" = "#6FA8DC",
           "More in Common" = "#6FA8DC", "40dB" = "#6FA8DC")
g6 <- ggplot(ec, aes(y = metodo, x = media, colour = metodo)) +
  geom_vline(data = tibble(partido = factor("PP + VOX", levels(ec$partido)), x = 176), aes(xintercept = x),
             linetype = "dashed", colour = "grey40") +
  geom_linerange(aes(xmin = lo, xmax = hi), linewidth = 2, alpha = 0.4) +
  geom_point(size = 2.8) +
  geom_text(aes(x = hi, label = round(media)), hjust = -0.35, size = 3, colour = "grey20") +
  facet_wrap(~partido, scales = "free_x", nrow = 1) +
  scale_colour_manual(values = col_m, guide = "none") +
  scale_x_continuous(expand = expansion(mult = c(0.08, 0.25))) +
  labs(title = "¿Cuántos escaños? Depende de qué casa se mire",
       subtitle = paste0("Mismo modelo y misma tabla; cada fila usa el efecto de una casa en vez de la casa media. Media e intervalo del 90 %. ",
                         "UPN sumado al PP. Discontinua: mayoría absoluta (176).\nEl seguimiento incluye el error histórico de las encuestas; el MRP, no."),
       x = "escaños", y = NULL, caption = pie) +
  theme_minimal(base_size = 11) +
  theme(plot.title = element_text(face = "bold"), plot.subtitle = element_text(colour = "grey30", size = 8.5),
        plot.caption = element_text(colour = "grey45", size = 7, hjust = 0), panel.grid.minor = element_blank(),
        panel.grid.major.y = element_blank(), strip.text = element_text(face = "bold"),
        plot.background = element_rect(fill = "white", colour = NA))
f6 <- file.path(dir_salida, "fig_escanos_por_casa_mrp_70.png")
ggsave(f6, g6, width = 13, height = 4.8, dpi = 250, bg = "white")
cat("guardado:", f6, "\n")

saveRDS(list(ganador = gan, espana = nac, provincia = pr, por_casa = ec), file.path(d, "figuras_seguimiento_mrp_70.rds"))
cat("\nguardado:", f1, "\n        ", f2, "\n        ", f3, "\n")
