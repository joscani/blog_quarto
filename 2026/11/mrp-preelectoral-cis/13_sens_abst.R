# Sensibilidad a la participación de los abstencionistas del 23-J (23 nov 2026).
#
# Mismo modelo, mismas celdas y mismos draws que 08_postestrat.R (IDEOL=1
# FUENTE=3584 MODO=nuts). Solo cambia el peso de participación. r = % de los ABST
# de la tabla que votan el 29-N. La base (un delta común en el logit, total 70,4 %)
# implica un r que se calcula aquí. Dos diseños para cada r:
#   A: el total sigue en 70,4 %; los demás recuerdos suben (o bajan) con otro delta;
#   B: los demás se quedan como en la base; el total cambia.
# Dentro de ABST, el logit se desplaza por igual: el reparto entre tramos, edades y
# provincias cambia poco, y el voto de los ABST que votan es el del modelo.
# La mezcla seguro/dudoso (pi sin calibrar) no se toca, como en 08.
#
# Salida: datos/sens_abst_3584_ideol_nuts.csv
#   Rscript 2026/11/mrp-preelectoral-cis/13_sens_abst.R

suppressMessages({
  library(dplyr)
  library(tidyr)
  library(readr)
})
reticulate::use_virtualenv("~/.virtualenvs/r-mrp-numpyro", required = TRUE)
source("2026/11/mrp-preelectoral-cis/00_partidos.R")
source("2026/11/mrp-preelectoral-cis/funciones_mrp.R")
source("2026/11/mrp-preelectoral-cis/06_escanos.R")

dir_datos <- "2026/11/mrp-preelectoral-cis/datos"
suf <- "3584_ideol"
total_base <- 0.704
r_lv <- c(0.10, 0.20, 0.30, 0.50)

dr <- lee_draws(file.path(dir_datos, paste0("draws_", suf, "_nuts.npz")))
lv <- readRDS(file.path(dir_datos, paste0("celdas_", suf, ".rds")))$lv
pob <- readRDS(file.path(dir_datos, paste0("participacion_", suf, ".rds"))) |>
  mutate(across(any_of(c("sexo", "edad", "edu", "rec", "ideol3")), as.character))
pob$ideol3 <- factor(pob$ideol3, levels = c("izq", "centro", "der"))
i <- indices_celdas(pob, lv)
off <- ifelse(mascara_29n()[pob$prov, ] == 1, 0, -20)
abst <- pob$rec == "ABST"

# Desplazamiento del logit que da participación media `obj` en las celdas `sel`
desplaza <- function(sel, obj) {
  f <- function(x) sum(pob$N[sel] * plogis(qlogis(pob$pi[sel]) + x)) / sum(pob$N[sel]) - obj
  plogis(qlogis(pob$pi[sel]) + uniroot(f, c(-15, 15), tol = 1e-12)$root)
}
media <- function(p, sel = rep(TRUE, nrow(pob))) sum((pob$N * p)[sel]) / sum(pob$N[sel])

p_base <- desplaza(rep(TRUE, nrow(pob)), total_base)
r_base <- media(p_base, abst)
resto_base <- media(p_base, !abst)
f_abst <- sum(pob$N[abst]) / sum(pob$N)
cat(sprintf("ABST: %.1f%% de la población; base: votan %.1f%% de los ABST y %.1f%% del resto\n",
            100 * f_abst, 100 * r_base, 100 * resto_base))

peso <- function(r, diseno) {
  p <- p_base
  p[abst] <- desplaza(abst, r)
  if (diseno == "A") p[!abst] <- desplaza(!abst, (total_base - f_abst * r) / (1 - f_abst))
  p
}
esc_tab <- bind_rows(
  tibble(diseno = "base", r = r_base),
  expand_grid(diseno = c("A", "B"), r = r_lv)
)
W <- cbind(p_base, mapply(peso, esc_tab$r[-1], esc_tab$diseno[-1]))
colnames(W) <- NULL
esc_tab$part_total <- apply(W, 2, media)
esc_tab$part_resto <- apply(W, 2, media, sel = !abst)
stopifnot(
  abs(esc_tab$part_total[esc_tab$diseno %in% c("base", "A")] - total_base) < 1e-6,
  abs(apply(W, 2, media, sel = abst) - esc_tab$r) < 1e-6,
  all(W > 0 & W < 1)
)

# Voto por provincia y draw en cada escenario (mismos draws que 08)
D_total <- dim(dr$alpha)[1]
d_sel <- round(seq(1, D_total, length.out = min(1000, D_total)))
bloques <- split(d_sel, ceiling(seq_along(d_sel) / 50))
J <- length(partidos_29n)
E <- nrow(esc_tab)
t0 <- Sys.time()
por_bloque <- lapply(bloques, function(b) {
  pr <- prob_celdas_draws(dr, i, off, b)
  mez <- rep(pob$pi, each = length(b)) * pr$seguro + rep(1 - pob$pi, each = length(b)) * pr$dudoso
  lapply(seq_len(E), function(e) postestratifica(mez, pob$N * W[, e], pob$prov))
})
une <- function(l) {
  out <- aperm(array(unlist(lapply(l, aperm, c(1, 3, 2))), c(52, J, length(d_sel))), c(1, 3, 2))
  dimnames(out) <- list(dimnames(l[[1]])[[1]], NULL, partidos_29n)
  out
}
voto <- lapply(seq_len(E), function(e) une(lapply(por_bloque, `[[`, e)))
cat("voto postestratificado en", round(as.numeric(difftime(Sys.time(), t0, units = "secs"))), "s\n")
esc <- lapply(voto, escanos)
stopifnot(all(vapply(esc, function(x) all(apply(x, 2, sum) == 350), TRUE)))

# La base tiene que ser la de 08
ref <- readRDS(file.path(dir_datos, paste0("postestrat_", suf, "_nuts.rds")))
e_ref <- which(abs(ref$escenarios - total_base) < 1e-9)
stopifnot(
  identical(ref$d_sel, d_sel),
  max(abs(ref$voto[[e_ref]] - voto[[1]])) < 1e-9,
  all(ref$escanos[[e_ref]] == esc[[1]])
)
cat("OK: el escenario base reproduce 08_postestrat.R\n")

votantes <- apply(W * pob$N, 2, function(w) as.vector(rowsum(w, pob$prov)))
resumen <- bind_rows(lapply(seq_len(E), function(e) {
  nac <- 100 * apply(voto[[e]] * votantes[, e], 2:3, sum) / sum(votantes[, e])
  ne <- apply(esc[[e]], 2:3, sum)
  dimnames(nac) <- dimnames(ne) <- list(NULL, partidos_29n)
  tibble(
    esc_tab[e, ], abst_en_votantes = sum((W[, e] * pob$N)[abst]) / sum(W[, e] * pob$N),
    partido = partidos_29n, voto = colMeans(nac),
    esc_med = apply(ne, 2, median), esc_p05 = apply(ne, 2, quantile, 0.05), esc_p95 = apply(ne, 2, quantile, 0.95),
    ppvox_med = median(ne[, "PP"] + ne[, "VOX"]), ppvox_p05 = quantile(ne[, "PP"] + ne[, "VOX"], 0.05),
    ppvox_p95 = quantile(ne[, "PP"] + ne[, "VOX"], 0.95)
  )
}))
stopifnot(!anyNA(resumen), abs(tapply(resumen$voto, paste(resumen$diseno, resumen$r), sum) - 100) < 1e-6)
write_csv(resumen, file.path(dir_datos, "sens_abst_3584_ideol_nuts.csv"))

cat("\n== escenarios (%) ==\n")
print(resumen |> distinct(diseno, r, part_total, part_resto, abst_en_votantes, ppvox_med, ppvox_p05, ppvox_p95) |>
        mutate(across(c(r, part_total, part_resto, abst_en_votantes), ~ round(100 * .x, 1))), width = 120)
ver <- function(v) resumen |> filter(partido %in% c("PSOE", "PP", "VOX", "FA", "SALF", "OTROS")) |>
  transmute(diseno, r = round(100 * r, 1), partido, x = round(.data[[v]], 1)) |>
  pivot_wider(names_from = partido, values_from = x)
cat("\n== voto (%) ==\n"); print(ver("voto"))
cat("\n== escaños (mediana) ==\n"); print(ver("esc_med"))
cat("\nguardado:", file.path(dir_datos, "sens_abst_3584_ideol_nuts.csv"), "\n")
