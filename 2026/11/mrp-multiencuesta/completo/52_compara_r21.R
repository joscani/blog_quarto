# Versión barata de los 18-20 (IMPUTA_1820=1, sufijo _r21) frente al modelo
# publicado (semilla_mn_gp), participación del 70,4 %, media de 1.000 draws.
#   1. 18-20 por comunidad: bruto, publicado y r21 (PSOE, PP, VOX, regional).
#   2. Participación por edad.
#   3. Total nacional (voto y escaños de escenarios.rds).
#
#   Rscript 2026/11/mrp-multiencuesta/completo/52_compara_r21.R

pdf(NULL)
suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
})
options(width = 170)
d <- here::here("2026/11/mrp-multiencuesta/completo/datos")
modelos <- c(publicado = "_semilla_mn_gp", r21 = "_semilla_mn_gp_r21", r21b = "_semilla_mn_gp_r21b")
# lr: la versión cara (recuerdo latente, VARIANTE=semilla_mn_lr), si ya está ajustada
modelos <- c(modelos, lr = "_semilla_mn_lr", lr_d2534 = "_semilla_mn_lr_d2534", lr_d2134 = "_semilla_mn_lr_d2134",
             np24 = "_semilla_mn_lr_np24_numpyro", c24 = "_semilla_mn_lr_c24_numpyro") # ajustes en NumPyro (18 nov 2026)
# lr_d2534 / lr_d2134: misma posterior, tabla de los 18-20 con el recuerdo de 25-34 o de 21-34 (DONANTE_1820)
modelos <- modelos[file.exists(file.path(here::here("2026/11/mrp-multiencuesta/completo/datos"),
                                         paste0("posterior_celdas_70", modelos, ".rds")))]
cat("modelos:", names(modelos), "\n")
# r21: donante por provincia x sexo x estudios; r21b: por provincia x sexo (copia también los estudios)

lee <- function(suf) {
  ce <- readRDS(file.path(d, paste0("tabla_post", suf, ".rds")))
  po <- readRDS(file.path(d, paste0("posterior_celdas_70", suf, ".rds")))
  list(ce = ce, po = po, pt = setdiff(names(po), c("draw", "celda", "part")))
}
M <- lapply(modelos, lee)
stopifnot(all(sapply(M, \(m) identical(m$pt, M$publicado$pt))))
pt <- M$publicado$pt
# la población por comunidad y edad es la misma en las dos tablas
pob <- lapply(M, \(m) m$ce |> summarise(N = sum(N), .by = c(ccaa, edad)) |> arrange(ccaa, edad))
stopifnot(all(sapply(pob, \(p) max(abs(p$N - pob$publicado$N)) < 1e-6)))

# % de voto y participación por grupo, media de los draws
voto_grupo <- function(m, por) {
  m$po |>
    inner_join(m$ce |> select(celda, N, all_of(por)), by = "celda") |>
    summarise(across(all_of(pt), \(p) sum(N * part * p)), votantes = sum(N * part),
              N = sum(N), .by = c(draw, all_of(por))) |>
    mutate(across(all_of(pt), \(v) 100 * v / votantes), part = 100 * votantes / N) |>
    summarise(across(c(all_of(pt), part), mean), .by = all_of(por))
}

# ---- 1. 18-20 por comunidad --------------------------------------------------
e <- readRDS(file.path(d, "encuestas_completo.rds")) |>
  filter(edad == "18-20", !is.na(voto_sim)) |>
  mutate(partido = if_else(as.character(voto_sim) %in% pt, as.character(voto_sim), "OTROS"))
bruto <- e |>
  count(ccaa = as.character(ccaa), partido) |>
  mutate(pct = 100 * n / sum(n), n_ccaa = sum(n), .by = ccaa)
regional <- c("País Vasco" = "BILDU", "Cataluña" = "ERC", "Galicia" = "BNG",
              "Navarra" = "BILDU", "Canarias" = "CCA")
mrp18 <- bind_rows(lapply(names(M), \(k) voto_grupo(M[[k]], c("ccaa", "edad")) |>
  filter(edad == "18-20") |> mutate(fuente = k)))
t1 <- mrp18 |>
  select(ccaa, fuente, PSOE, PP, VOX, BILDU, ERC, BNG, CCA) |>
  pivot_longer(-c(ccaa, fuente), names_to = "partido", values_to = "pct") |>
  bind_rows(bruto |> transmute(ccaa, fuente = "bruto", partido, pct)) |>
  filter(partido %in% c("PSOE", "PP", "VOX") | partido == regional[ccaa]) |>
  mutate(partido = if_else(partido %in% c("PSOE", "PP", "VOX"), partido, "regional")) |>
  pivot_wider(names_from = c(partido, fuente), values_from = pct, values_fill = 0) |>
  left_join(distinct(bruto, ccaa, n_ccaa), by = "ccaa") |>
  filter(n_ccaa >= 20) |>
  arrange(desc(n_ccaa))
cat("1. 18-20 por comunidad, % de voto válido (bruto: voto + simpatía sin ponderar; regional =",
    "BILDU en PV y Navarra, ERC en Cataluña, BNG en Galicia, CCA en Canarias)\n")
print(t1 |> select(ccaa, n_ccaa, starts_with("PSOE"), starts_with("VOX"), starts_with("regional")) |>
        mutate(across(where(is.double), \(x) round(x, 1))), n = Inf)
print(t1 |> select(ccaa, n_ccaa, starts_with("PP")) |>
        mutate(across(where(is.double), \(x) round(x, 1))), n = Inf)

# ---- 2. Participación por edad -------------------------------------------------
t2 <- bind_rows(lapply(names(M), \(k) voto_grupo(M[[k]], "edad") |> mutate(fuente = k))) |>
  select(edad, fuente, part) |>
  pivot_wider(names_from = fuente, values_from = part) |>
  arrange(edad)
cat("\n2. Participación por edad (%), 70,4 % en total\n")
print(t2 |> mutate(across(where(is.double), \(x) round(x, 1))))

# ---- 3. Total nacional ---------------------------------------------------------
nac <- bind_rows(lapply(names(modelos), \(k) {
  x <- readRDS(file.path(d, paste0("escenarios_seg", modelos[[k]]), "escenarios.rds"))
  ie <- which(abs(x$escenarios - 0.704) < 1e-9)
  v <- apply(x$votos["seg", ie, , , ], c(1, 3), sum) # draw x partido
  esc <- x$totales["seg", ie, , ]
  tibble(fuente = k, partido = colnames(v), voto = colMeans(100 * v / rowSums(v))) |>
    left_join(tibble(partido = colnames(esc), escanos = colMeans(esc)), by = "partido")
}))
t3 <- nac |>
  pivot_wider(names_from = fuente, values_from = c(voto, escanos)) |>
  mutate(dif_escanos_b = escanos_r21b - escanos_publicado) |>
  filter(partido %in% c("PP", "PSOE", "VOX", "SUMAR", "ERC", "BILDU", "PNV"))
cat("\n3. Total nacional al 70,4 % (voto %, escaños media)\n")
print(t3 |> select(partido, starts_with("voto_"), starts_with("escanos_")) |>
        mutate(across(where(is.double), \(x) round(x, 2))))

# ---- 4. España, 18-20 frente a 21-24 (en bruto votan igual) ---------------------
t4 <- bind_rows(lapply(names(M), \(k) voto_grupo(M[[k]], "edad") |> mutate(fuente = k))) |>
  filter(edad %in% c("18-20", "21-24")) |>
  select(fuente, edad, PP, PSOE, VOX, SUMAR)
cat("\n4. España, % de voto válido (bruto 18-20: PP 18,0, PSOE 26,1, VOX 23,2, SUMAR 7,8; 21-24: 18,7, 25,7, 23,1, 7,4)\n")
print(t4 |> mutate(across(where(is.double), \(x) round(x, 1))))
