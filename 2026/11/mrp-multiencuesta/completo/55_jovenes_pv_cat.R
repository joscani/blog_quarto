# Voto de los jóvenes (18-20, 21-24, 25-34) en País Vasco y Cataluña, y VOX joven por
# comunidad: bruto frente a los modelos (18 nov 2026), participación del 70,4 %.
#   publicado: semilla_mn_gp (post IV)
#   lr:        recuerdo latente de los 18-20 (Stan)
#   np24:      lr + predictor de grupo de 18-24 + lengua cooficial x 18-24 (NumPyro)
# Bruto: voto + simpatía, sin ponderar. Modelo: media de 1.000 draws, ponderada por
# N x participación de cada celda.
#
#   Rscript 2026/11/mrp-multiencuesta/completo/55_jovenes_pv_cat.R

pdf(NULL)
suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
})
options(width = 150)
d <- here::here("2026/11/mrp-multiencuesta/completo/datos")
mods <- c(publicado = "_semilla_mn_gp", lr = "_semilla_mn_lr", np24 = "_semilla_mn_lr_np24_numpyro",
          c24 = "_semilla_mn_lr_c24_numpyro") # c24: np24 sin lengua (NumPyro)
mods <- mods[file.exists(file.path(d, paste0("posterior_celdas_70", mods, ".rds")))]
cat("modelos:", names(mods), "\n")
edades <- c("18-20", "21-24", "25-34")

voto <- function(suf) {
  ce <- readRDS(file.path(d, paste0("tabla_post", suf, ".rds")))
  po <- readRDS(file.path(d, paste0("posterior_celdas_70", suf, ".rds")))
  pt <- setdiff(names(po), c("draw", "celda", "part"))
  po |> inner_join(ce |> select(celda, N, ccaa, edad), by = "celda") |>
    filter(edad %in% edades) |>
    summarise(across(all_of(pt), \(p) sum(N * part * p)), v = sum(N * part), .by = c(draw, ccaa, edad)) |>
    mutate(across(all_of(pt), \(x) 100 * x / v)) |>
    pivot_longer(all_of(pt), names_to = "partido", values_to = "pct") |>
    summarise(pct = mean(pct), .by = c(ccaa, edad, partido)) |>
    mutate(ccaa = as.character(ccaa), edad = as.character(edad))
}
m <- bind_rows(lapply(names(mods), \(k) voto(mods[k]) |> mutate(fuente = k)))
stopifnot(all(abs(summarise(m, s = sum(pct), .by = c(fuente, ccaa, edad))$s - 100) < 1e-6))

e <- readRDS(file.path(d, "encuestas_completo.rds")) |>
  filter(as.character(edad) %in% edades, !is.na(voto_sim)) |>
  mutate(partido = if_else(as.character(voto_sim) %in% unique(m$partido), as.character(voto_sim), "OTROS"),
         ccaa = as.character(ccaa), edad = as.character(edad))
b <- e |> count(ccaa, edad, partido) |> mutate(pct = 100 * n / sum(n), n = sum(n), .by = c(ccaa, edad))
nn <- distinct(b, ccaa, edad, n)
t <- m |> pivot_wider(names_from = fuente, values_from = pct) |>
  left_join(b |> select(ccaa, edad, partido, bruto = pct), by = c("ccaa", "edad", "partido")) |>
  mutate(bruto = coalesce(bruto, 0))

sel <- list("País Vasco" = c("PNV", "BILDU", "PSOE", "PP", "VOX", "SUMAR", "PODEMOS"),
            "Cataluña" = c("PSOE", "ERC", "JUNTS", "PP", "VOX", "SUMAR", "PODEMOS"),
            "Navarra" = c("UPN", "PP", "PSOE", "BILDU", "VOX", "SUMAR", "PODEMOS"))
for (cc in names(sel)) for (ed in edades) {
  cat("\n==", cc, ed, " n bruto =", nn$n[nn$ccaa == cc & nn$edad == ed], "\n")
  t |> filter(ccaa == cc, edad == ed, partido %in% sel[[cc]]) |>
    mutate(partido = factor(partido, sel[[cc]])) |> arrange(partido) |>
    select(partido, bruto, all_of(names(mods))) |>
    mutate(across(where(is.double), \(x) round(x, 1))) |>
    as.data.frame() |> print(row.names = FALSE)
}

cat("\n== VOX 18-24 por comunidad (%), comunidades con al menos 50 entrevistas de 18-24 ==\n")
pob <- readRDS(file.path(d, paste0("tabla_post", mods[1], ".rds"))) # pesos de 18-20 y 21-24 dentro de 18-24
vox24 <- t |> filter(partido == "VOX", edad %in% c("18-20", "21-24"))
n24 <- e |> filter(edad %in% c("18-20", "21-24")) |> summarise(n = n(), bruto = 100 * mean(partido == "VOX"), .by = ccaa)
w <- pob |> filter(edad %in% c("18-20", "21-24")) |> summarise(N = sum(N), .by = c(ccaa, edad)) |>
  mutate(ccaa = as.character(ccaa), edad = as.character(edad))
vox24 |> left_join(w, by = c("ccaa", "edad")) |>
  summarise(across(all_of(names(mods)), \(x) sum(x * N) / sum(N)), .by = ccaa) |>
  left_join(n24, by = "ccaa") |> filter(n >= 50) |> arrange(desc(n)) |>
  select(ccaa, n, bruto, all_of(names(mods))) |>
  mutate(across(where(is.double), \(x) round(x, 1))) |> as.data.frame() |> print(row.names = FALSE)
cat("(18-24 del modelo: media de 18-20 y 21-24 ponderada por población, no por votantes)\n")
saveRDS(list(modelos = mods, jovenes = t, n = nn), file.path(d, "jovenes_pv_cat_nav.rds"))
cat("guardado: completo/datos/jovenes_pv_cat_nav.rds\n")
