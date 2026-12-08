# Recuperación de la variante por bloques en los datos falsos (14_falsos_rl.R):
# m, voto nacional y transiciones por recuerdo VERDADERO, con y sin recuerdo latente.
#   Rscript 2026/11/mrp-preelectoral-cis/15_recupera_rl.R
suppressMessages({library(dplyr); library(tidyr)})
reticulate::use_virtualenv("~/.virtualenvs/r-mrp-numpyro", required = TRUE)
source("2026/11/mrp-preelectoral-cis/00_partidos.R")
source("2026/11/mrp-preelectoral-cis/funciones_mrp.R")
dir_datos <- "2026/11/mrp-preelectoral-cis/datos"
v0 <- readRDS(file.path(dir_datos, "falsos_rl_verdad.rds"))
lv <- readRDS(file.path(dir_datos, "celdas_rlfalsos_ideol.rds"))$lv
pob <- readRDS(file.path(dir_datos, "participacion_3584_ideol.rds")) |>
  mutate(across(any_of(c("sexo", "edad", "edu", "rec", "ideol3")), as.character))
pob$ideol3 <- factor(pob$ideol3, levels = c("izq", "centro", "der"))
i <- indices_celdas(pob, lv)
off <- ifelse(mascara_29n()[pob$prov, ] == 1, 0, -20)
del <- uniroot(function(x) sum(pob$N * plogis(qlogis(pob$pi) + x)) / sum(pob$N) - 0.704, c(-10, 10), tol = 1e-10)$root
w <- pob$N * plogis(qlogis(pob$pi) + del)
recs <- c("PSOE", "SUMAR", "PP", "VOX")
grupos <- c(list(ES = rep(TRUE, nrow(pob))), setNames(lapply(recs, function(r) pob$rec == r), recs))
G <- vapply(grupos, as.numeric, numeric(nrow(pob)))          # C x G
Gw <- sweep(G * w, 2, colSums(G * w), "/")

ppar <- prob_celdas(v0$par, i, off)
mezcla <- function(p) pob$pi * p$seguro + (1 - pob$pi) * p$dudoso
verdad <- 100 * t(Gw) %*% mezcla(ppar) # G x J
dimnames(verdad) <- list(names(grupos), partidos_29n)

resume <- function(f) {
  dr <- lee_draws(file.path(dir_datos, f))
  D <- dim(dr$alpha)[1]
  d_sel <- round(seq(1, D, length.out = min(400, D)))
  por <- lapply(split(d_sel, ceiling(seq_along(d_sel) / 50)), function(b) {
    pr <- prob_celdas_draws(dr, i, off, b)
    mez <- rep(pob$pi, each = length(b)) * pr$seguro + rep(1 - pob$pi, each = length(b)) * pr$dudoso
    m <- matrix(aperm(mez, c(2, 1, 3)), nrow = nrow(pob))
    array(100 * crossprod(Gw, m), c(ncol(Gw), length(b), length(partidos_29n)))
  })
  a <- array(unlist(lapply(por, aperm, c(1, 3, 2))), c(ncol(Gw), length(partidos_29n), length(d_sel)))
  list(media = apply(a, 1:2, mean), lo = apply(a, 1:2, quantile, 0.05), hi = apply(a, 1:2, quantile, 0.95), dr = dr)
}
rl <- resume("draws_rlfalsos_ideol_nuts_rl.npz")
bs <- resume("draws_rlfalsos_ideol_nuts.npz")
q <- function(x) round(quantile(x, c(.05, .5, .95)), 3)
cat("m_izq verdad", v0$m_izq, " posterior p05/p50/p95:", q(rl$dr$m_izq), "\n")
cat("m_der verdad", v0$m_der, " posterior p05/p50/p95:", q(rl$dr$m_der), "\n")
stopifnot(identical(dim(rl$media), dim(verdad)))
tab <- function(g, ps) {
  k <- match(ps, partidos_29n); r <- match(g, names(grupos))
  tibble(grupo = g, partido = ps, verdad = verdad[r, k], base = bs$media[r, k], bloques = rl$media[r, k],
         rl_lo = rl$lo[r, k], rl_hi = rl$hi[r, k])
}
out <- bind_rows(tab("ES", c("PSOE", "PP", "VOX", "FA", "ERC", "PODEMOS", "SALF", "OTROS")),
                 tab("SUMAR", c("PSOE", "FA")), tab("PSOE", c("PSOE", "FA")),
                 tab("PP", c("PP", "VOX")), tab("VOX", c("PP", "VOX"))) |>
  mutate(cubre = verdad >= rl_lo & verdad <= rl_hi)
stopifnot(!anyNA(out))
print(out |> mutate(across(where(is.numeric), ~ round(.x, 1))), n = 30)
cat("MAE nacional (18 candidaturas): base", round(mean(abs(bs$media[1, ] - verdad[1, ])), 2),
    " rl", round(mean(abs(rl$media[1, ] - verdad[1, ])), 2), "puntos\n")
readr::write_csv(out, file.path(dir_datos, "recupera_rlfalsos.csv"))
