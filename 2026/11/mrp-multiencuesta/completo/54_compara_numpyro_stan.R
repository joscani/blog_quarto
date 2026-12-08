# Validación del port a NumPyro (18 nov 2026): mismo modelo y mismos datos en Stan
# (fit_voto_seg_<variante>.rds) y en NumPyro (voto_seg_numpyro_draws_nuts_<variante>.npz).
#
# 1. Parámetros: para cada bloque, diferencia de medias en unidades de la sd posterior
#    de Stan, z = (media NumPyro - media Stan) / sd Stan, y cociente de sd.
#    Con dos muestras de la misma posterior y ESS ~500, |z| rara vez pasa de ~0,2-0,3.
# 2. Postestratificación (si ya están las salidas de 12 y 21 con FUENTE=numpyro):
#    voto nacional y 18-20 por comunidad al 70,4 %.
#
#   VARIANTE=semilla_mn_lr Rscript 2026/11/mrp-multiencuesta/completo/54_compara_numpyro_stan.R

pdf(NULL)
suppressPackageStartupMessages({
  library(posterior)
  library(dplyr)
  library(tidyr)
})
options(width = 150)
variante <- Sys.getenv("VARIANTE", "semilla_mn_lr")
stopifnot(variante %in% c("semilla_mn_lr", "semilla_mn_lr_np24"))
suf <- paste0("_", variante)
d <- here::here("2026/11/mrp-multiencuesta/completo/datos")

# ---- 1. Parámetros -------------------------------------------------------------
fit <- readRDS(file.path(d, paste0("fit_voto_seg", suf, ".rds")))
voto_lv <- as.character(fit$lv$voto)
reticulate::use_virtualenv("~/.virtualenvs/r-mrp-numpyro", required = TRUE)
np <- reticulate::import("numpy", convert = FALSE)
z <- np$load(file.path(d, paste0("voto_seg_numpyro_draws_nuts", suf, ".npz")))
en_np <- reticulate::py_to_r(z$files)
gz <- function(k) reticulate::py_to_r(z$`__getitem__`(k))
stopifnot(identical(as.character(gz("voto_lv")), voto_lv))
cat("NumPyro: minutos", round(gz("minutos"), 1), "  divergencias", sum(gz("diverging")),
    "  pasos (mediana)", median(gz("num_steps")), "\n")
cat("Stan:    minutos", round(fit$min, 1), "\n\n")

bloques <- c("alpha", "b_mujer", "b_dud", "a_casa", "a_mes", "a_edad", "a_edu", "a_rec", "a_ccaa",
             "a_prov", "a_casa_rec", "a_dud_edad", "a_dud_rec",
             "sd_casa", "sd_mes", "sd_edad", "sd_edu", "sd_rec", "sd_ccaa", "sd_prov", "sd_casa_rec",
             "sd_dud_edad", "sd_dud_rec", "b_np", "mu_np", "sd_np", "b_gp", "mu_gp", "sd_gp", "b_lp", "sd_lp")
bloques <- intersect(bloques, en_np)
dv <- as_draws_rvars(fit$fit$draws(bloques))
stopifnot(all(bloques %in% names(dv)))
compara <- function(k) {
  s <- draws_of(dv[[k]])
  n <- gz(k)
  s <- array(s, c(dim(s)[1], prod(dim(s)[-1])))
  n <- array(n, c(dim(n)[1], prod(dim(n)[-1])))
  stopifnot(ncol(s) == ncol(n))
  ms <- colMeans(s); mn <- colMeans(n)
  ss <- apply(s, 2, sd); sn <- apply(n, 2, sd)
  ok <- ss > 1e-8 # efectos fijados a 0 (suma cero, fuera de territorio)
  tibble(bloque = k, n_par = sum(ok), z_max = max(abs(mn - ms)[ok] / ss[ok]),
         z_medio = mean(abs(mn - ms)[ok] / ss[ok]),
         sd_cociente_mediana = median(sn[ok] / ss[ok]),
         sd_cociente_min = min(sn[ok] / ss[ok]), sd_cociente_max = max(sn[ok] / ss[ok]))
}
res <- bind_rows(lapply(bloques, compara))
cat("== diferencia de medias / sd de Stan (z) y cociente de sd (NumPyro / Stan) ==\n")
print(as.data.frame(mutate(res, across(where(is.double), \(x) round(x, 2)))), row.names = FALSE)

# predictor de grupo, a la vista
gp <- intersect(c("mu_np", "sd_np", "mu_gp", "sd_gp", "sd_lp"), bloques)
cat("\n== hiperparámetros del predictor de grupo (mediana [5 %, 95 %]) ==\n")
for (k in gp) {
  s <- as.vector(draws_of(dv[[k]])); n <- as.vector(gz(k))
  f <- \(v) sprintf("%.2f [%.2f, %.2f]", median(v), quantile(v, .05), quantile(v, .95))
  cat(sprintf("%-6s Stan %s   NumPyro %s\n", k, f(s), f(n)))
}
saveRDS(res, file.path(d, paste0("compara_numpyro_stan", suf, ".rds")))

# ---- 2. Postestratificación ------------------------------------------------------
f_np <- file.path(d, paste0("posterior_celdas_70", suf, "_numpyro.rds"))
if (!file.exists(f_np)) {
  cat("\n(sin postestratificación de NumPyro: FUENTE=numpyro VARIANTE=", variante,
      " en 12 y PART=0.704 en 21)\n", sep = "")
  quit(save = "no")
}
voto_grupo <- function(f_tabla, f_post, por) {
  ce <- readRDS(file.path(d, f_tabla)); po <- readRDS(file.path(d, f_post))
  pt <- setdiff(names(po), c("draw", "celda", "part"))
  po |> inner_join(ce |> select(celda, N, all_of(por)), by = "celda") |>
    summarise(across(all_of(pt), \(p) sum(N * part * p)), v = sum(N * part), .by = c(draw, all_of(por))) |>
    mutate(across(all_of(pt), \(x) 100 * x / v)) |>
    pivot_longer(all_of(pt), names_to = "partido", values_to = "pct") |>
    summarise(media = mean(pct), q5 = quantile(pct, .05), q95 = quantile(pct, .95), .by = c(all_of(por), partido))
}
st <- \(por) voto_grupo(paste0("tabla_post", suf, ".rds"), paste0("posterior_celdas_70", suf, ".rds"), por)
nu <- \(por) voto_grupo(paste0("tabla_post", suf, "_numpyro.rds"), paste0("posterior_celdas_70", suf, "_numpyro.rds"), por)
nac <- inner_join(st(character(0)) |> mutate(k = 1), nu(character(0)) |> mutate(k = 1),
                  by = c("k", "partido"), suffix = c("_stan", "_np")) |> select(-k)
cat("\n== voto nacional al 70,4 % (%, media y q5-q95) ==\n")
nac |> filter(media_stan > 1) |>
  transmute(partido, stan = round(media_stan, 1), numpyro = round(media_np, 1),
            dif = round(media_np - media_stan, 2), ancho_stan = round(q95_stan - q5_stan, 1),
            ancho_np = round(q95_np - q5_np, 1)) |> as.data.frame() |> print(row.names = FALSE)
cc <- inner_join(st(c("ccaa", "edad")), nu(c("ccaa", "edad")), by = c("ccaa", "edad", "partido"),
                 suffix = c("_stan", "_np")) |> filter(edad == "18-20")
cat("\n== 18-20 por comunidad: |NumPyro - Stan| (puntos), partidos con > 3 % ==\n")
cc |> filter(media_stan > 3) |> summarise(dif_max = max(abs(media_np - media_stan)),
                                          dif_media = mean(abs(media_np - media_stan)), .by = ccaa) |>
  arrange(desc(dif_max)) |> mutate(across(where(is.double), \(x) round(x, 2))) |>
  as.data.frame() |> print(row.names = FALSE)
cat("\n== País Vasco y Cataluña, 18-20 (%, media) ==\n")
cc |> filter(ccaa %in% c("País Vasco", "Cataluña"), media_stan > 3) |>
  transmute(ccaa, partido, stan = round(media_stan, 1), numpyro = round(media_np, 1)) |>
  as.data.frame() |> print(row.names = FALSE)
