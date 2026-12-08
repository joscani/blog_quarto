# Cifras del post V (balance del experimento) que no guardaba ningún otro script
# (18 nov 2026). Todo va a completo/datos/cifras_post_v.rds; v-funciones.R lo lee.
#   1. VOX por casa: lo que publica cada casa (media jun-oct 2026, encuestas_con_partidos_regionales.csv)
#      frente al MRP con el efecto de esa casa (21 con CASA=..., voto_nacional_casa_*).
#   2. Abstencionistas del 23-J por casa: perfil y VOX por ideología (encuestas_completo.rds).
#   3. Origen del voto a VOX en el MRP por recuerdo y por edad (posterior c24 al 70,4 %).
#   4. Estabilidad del voto por provincia: modelo del post IV (gp) frente al del post V (c24).
#   5. Métodos seg y celda en España (escenarios.rds de c24).
#
#   Rscript 2026/11/mrp-multiencuesta/completo/60_cifras_post_v.R   (~3 min)

pdf(NULL)
suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
})
options(width = 150)
d <- here::here("2026/11/mrp-multiencuesta/completo/datos")
suf <- "_semilla_mn_lr_c24_numpyro"
casas <- c("CIS", "40dB", "More in Common", "Ateneo del Dato")
out <- list()

# ---- 1. VOX por casa -------------------------------------------------------------------
e <- read.csv(here::here("encuestas_con_partidos_regionales.csv"), check.names = FALSE)
mes <- c(ene = 1, feb = 2, mar = 3, abr = 4, may = 5, jun = 6, jul = 7, ago = 8, sep = 9, oct = 10, nov = 11, dic = 12)
tok <- regmatches(e$Campo, regexpr("[a-z]{3} [0-9]{2}$", e$Campo))
stopifnot(length(tok) == nrow(e))
e <- e |> mutate(mes_fin = unname(mes[substr(tok, 1, 3)]), anio = 2000 + as.integer(substr(tok, 5, 6)))
stopifnot(!anyNA(e$mes_fin))
publicado <- e |> filter(anio == 2026, mes_fin %in% 6:10, Encuestadora %in% casas) |>
  summarise(n_encuestas = n(), PP = mean(PP), PSOE = mean(PSOE), VOX = mean(VOX), .by = Encuestadora) |>
  rename(casa = Encuestadora)
stopifnot(setequal(publicado$casa, casas))
mrp_casa <- bind_rows(lapply(casas, \(cs) {
  x <- readRDS(file.path(d, paste0("voto_nacional_casa_", gsub(" ", "_", cs), "_70", suf, ".rds")))$nacional
  tibble(casa = cs, PP = mean(x$PP), PSOE = mean(x$PSOE), VOX = mean(x$VOX))
}))
n_casa <- readRDS(file.path(d, "encuestas_completo.rds")) |> filter(!is.na(voto_sim)) |> count(casa, name = "entrevistas")
out$vox_casa <- publicado |> select(casa, n_encuestas, vox_publicado = VOX) |>
  left_join(mrp_casa |> select(casa, vox_mrp = VOX), by = "casa") |>
  left_join(n_casa, by = "casa") |> mutate(dif = vox_mrp - vox_publicado)
stopifnot(nrow(out$vox_casa) == 4, !anyNA(out$vox_casa))
out$vox_casa_media <- c(publicado = mean(publicado$VOX), mrp = mean(mrp_casa$VOX))

# ---- 2. Abstencionistas del 23-J por casa ------------------------------------------------
enc <- readRDS(file.path(d, "encuestas_completo.rds")) |> filter(!is.na(voto_sim), !is.na(rec))
out$abst_perfil <- enc |> filter(!rec %in% "NO_PODIA") |>
  mutate(grupo = if_else(rec == "ABST", "Se abstuvo el 23-J", "Votó el 23-J")) |>
  summarise(n = n(), ideol_0_10 = 10 * mean(ideol01, na.rm = TRUE),
            derecha = 100 * mean(ideol5 %in% c("cder", "der"), na.rm = TRUE),
            vox = 100 * mean(voto_sim == "VOX"), .by = c(grupo, casa))
out$abst_ideologia <- enc |> filter(rec == "ABST", !is.na(ideol5)) |>
  summarise(n = n(), vox = 100 * mean(voto_sim == "VOX"), .by = c(casa, ideol5)) |>
  mutate(ideol5 = factor(ideol5, c("izq", "cizq", "centro", "cder", "der")))
out$votantes_ideologia <- enc |> filter(!rec %in% c("ABST", "NO_PODIA"), !is.na(ideol5)) |>
  summarise(n = n(), vox = 100 * mean(voto_sim == "VOX"), .by = c(casa, ideol5)) |>
  mutate(ideol5 = factor(ideol5, c("izq", "cizq", "centro", "cder", "der")))

# ---- 3. Origen del voto a VOX (MRP c24, 70,4 %) -------------------------------------------
ce <- readRDS(file.path(d, paste0("tabla_post", suf, ".rds")))
po <- readRDS(file.path(d, paste0("posterior_celdas_70", suf, ".rds")))
x <- po |> inner_join(ce |> select(celda, N, rec, edad, provincia), by = "celda") |> mutate(v = N * part)
tot <- x |> summarise(V = sum(v), .by = draw)
out$origen_vox <- x |> summarise(vox = sum(v * VOX), votantes = sum(v), .by = c(draw, rec)) |>
  left_join(tot, by = "draw") |>
  mutate(puntos = 100 * vox / V, pct_vox = 100 * vox / votantes, peso = 100 * votantes / V) |>
  summarise(across(c(puntos, pct_vox, peso), mean), .by = rec) |> arrange(desc(puntos))
stopifnot(abs(sum(out$origen_vox$peso) - 100) < 1e-6)
out$vox_edad <- x |> summarise(vox = sum(v * VOX), votantes = sum(v), .by = c(draw, edad)) |>
  left_join(tot, by = "draw") |>
  mutate(peso = 100 * votantes / V, pct_vox = 100 * vox / votantes, puntos = 100 * vox / V) |>
  summarise(across(c(peso, pct_vox, puntos), mean), .by = edad) |> arrange(edad)

# ---- 4. Estabilidad del voto por provincia: post IV (gp) frente a post V (c24) --------------
voto_prov <- function(s) {
  cc <- readRDS(file.path(d, paste0("tabla_post", s, ".rds")))
  pp <- readRDS(file.path(d, paste0("posterior_celdas_70", s, ".rds")))
  pt <- setdiff(names(pp), c("draw", "celda", "part"))
  pp |> inner_join(cc |> select(celda, N, provincia), by = "celda") |>
    summarise(across(all_of(pt), \(p) sum(N * part * p)), v = sum(N * part), .by = c(draw, provincia)) |>
    mutate(across(all_of(pt), \(y) 100 * y / v)) |> select(-v) |>
    pivot_longer(all_of(pt), names_to = "partido", values_to = "pct") |>
    summarise(q5 = quantile(pct, .05), q95 = quantile(pct, .95), pct = mean(pct), .by = c(provincia, partido))
}
rm(po, x); gc(verbose = FALSE)
a <- voto_prov("_semilla_mn_gp")
b <- voto_prov(suf)
w <- inner_join(a, b, by = c("provincia", "partido"), suffix = c("_iv", "_v")) |> mutate(dif = pct_v - pct_iv)
stopifnot(nrow(w) == 52 * 15)
gan <- function(col) w |> slice_max(.data[[col]], n = 1, by = provincia, with_ties = FALSE) |> select(provincia, partido)
out$provincia_estable <- list(
  dif_mediana = median(abs(w$dif)), dif_p95 = quantile(abs(w$dif), .95), dif_max = max(abs(w$dif)),
  mayores = w |> arrange(desc(abs(dif))) |> head(6) |> transmute(provincia, partido, post_iv = pct_iv, post_v = pct_v, ancho_ic90 = q95_iv - q5_iv),
  cambia_ganador = sum(gan("pct_iv")$partido != gan("pct_v")$partido))

# ---- 5. seg frente a celda en España ----------------------------------------------------------
esc <- readRDS(file.path(d, "escenarios_seg_numpyro_semilla_mn_lr_c24", "escenarios.rds"))
i_e <- which(abs(esc$escenarios - 0.704) < 1e-9)
vn <- esc$votos[, i_e, , , , drop = TRUE] # metodo x draw x provincia x partido
out$seg_celda <- bind_rows(lapply(c("seg", "celda"), \(m) {
  v <- apply(vn[m, , , ], c(1, 3), sum) # draw x partido
  tibble(metodo = m, partido = colnames(v), pct = colMeans(100 * v / rowSums(v)),
         escanos = colMeans(esc$totales[m, i_e, , ])[colnames(v)])
}))

saveRDS(out, file.path(d, "cifras_post_v.rds"))
cat("guardado: completo/datos/cifras_post_v.rds\n")
str(out, max.level = 1)
print(out$vox_casa)
print(out$provincia_estable[c("dif_max", "cambia_ganador")])
