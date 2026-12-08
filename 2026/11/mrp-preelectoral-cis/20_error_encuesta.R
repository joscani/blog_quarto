# Capa de error de encuesta sobre el MRP del 3584 (24 nov 2026), sin reajustar nada.
#
# Parte de los draws de voto por provincia de 08_postestrat.R y añade, por capas:
#   0. MRP: solo la posterior del modelo de voto.
#   1. + error nacional: e = err_new - mu_gen del seguimiento (vivo/fit_conjunto.rds),
#      en logit, para PP, PSOE, VOX y el grupo FA (FA, Podemos, Compromís, UPC, Ara Més).
#      Solo el tamaño y la correlación; sin el sesgo medio (mu_gen).
#   2. + antelación: e x 1,36 (factor agregado MIX de factor_antelacion.csv, ventana
#      36-56 días; mediana del campo del 3584: 44 días antes del 29-N).
#   3. + shocks geográficos del seguimiento (tau_shock_draws.csv, tau_regionales.csv):
#      p x exp(eta_comunidad + eps_provincia), recentrado para no mover el voto nacional.
# Sensibilidades: 2b con el factor de cada partido; 3b capa 3 con el sesgo medio mu_gen.
#
# Límites: el error es el del PROMEDIO de encuestas en la víspera; el de una sola casa
# puede ser mayor. Los tau miden cuánto cambia la geografía entre dos elecciones, no el
# error geográfico de un MRP con 300 entrevistas por provincia (puede ser menor).
# Los regionales, SALF, OTROS y BLANCO no llevan error nacional: absorben en proporción.
#
# VERSION=sin_ideol (por defecto), ideol, ideol_bloques
# Salidas: datos/error_<version>.csv, datos/error_<version>_totales.rds
#   Rscript 2026/11/mrp-preelectoral-cis/20_error_encuesta.R

suppressMessages({
  library(dplyr)
  library(tidyr)
  library(readr)
})
source("2026/11/mrp-preelectoral-cis/00_partidos.R")
source("2026/11/mrp-preelectoral-cis/06_escanos.R")
dir_p <- "2026/11/mrp-preelectoral-cis"
version <- Sys.getenv("VERSION", "sin_ideol")
fich <- c(sin_ideol = "3584_nuts", ideol = "3584_ideol_nuts", ideol_bloques = "3584_ideol_nuts_rl")[[version]]
suf <- c(sin_ideol = "3584", ideol = "3584_ideol", ideol_bloques = "3584_ideol")[[version]]
part <- 0.704
REP <- 4 # simulaciones por draw del MRP
set.seed(2411)

# ---- draws del MRP ------------------------------------------------------------
p <- readRDS(file.path(dir_p, "datos", paste0("postestrat_", fich, ".rds")))
e0 <- which(abs(p$escenarios - part) < 1e-9)
v0 <- p$voto[[e0]] # 52 x 1000 x J
pob <- readRDS(file.path(dir_p, "datos", paste0("participacion_", suf, ".rds")))
del <- uniroot(function(x) sum(pob$N * plogis(qlogis(pob$pi) + x)) / sum(pob$N) - part, c(-10, 10), tol = 1e-10)$root
w <- as.vector(rowsum(pob$N * plogis(qlogis(pob$pi) + del), pob$prov))
w <- w / sum(w)
stopifnot(dim(v0)[1] == 52, identical(dimnames(v0)[[3]], partidos_29n), length(w) == 52,
          identical(as.integer(dimnames(v0)[[1]]), sort(unique(as.integer(as.character(pob$prov))))))
D <- dim(v0)[2] * REP
v <- v0[, rep(seq_len(dim(v0)[2]), REP), ]
J <- length(partidos_29n)

grupo <- setNames(partidos_29n, partidos_29n)
grupo[c("FA", "PODEMOS", "COMPROMIS", "UPC", "ARA_MES")] <- "SUMAR"
g4 <- c("PP", "PSOE", "VOX", "SUMAR")
nacional <- function(a) 100 * apply(a * w, 2:3, sum) # draw x partido

# ---- error nacional -------------------------------------------------------------
fit <- readRDS("2026/10/full-bayesian/vivo/fit_conjunto.rds")
er <- unclass(fit$draws("err_new", format = "draws_matrix"))[, 1:4]
mu <- unclass(fit$draws("mu_gen", format = "draws_matrix"))[, 1:4]
i_e <- sample.int(nrow(er), D, replace = FALSE)
e_tam <- er[i_e, ] - mu[i_e, ]
e_mu <- mu[i_e, ]
colnames(e_tam) <- colnames(e_mu) <- g4
fa <- read_csv("2026/10/factor_antelacion.csv", show_col_types = FALSE)
f_mix <- fa$factor[fa$familia == "MIX"]
f_par <- c(PP = fa$factor[fa$familia == "PP"], PSOE = fa$factor[fa$familia == "PSOE"],
           VOX = fa$factor[fa$familia == "VOX"], SUMAR = f_mix)
stopifnot(abs(f_mix - 1.36) < 0.01)

# Desplaza en logit los cuatro grupos en cada provincia (el mismo e en todas); el
# resto absorbe en proporción a su tamaño. Como combinar_conjunto() del seguimiento.
aplica_error <- function(a, e) {
  G <- vapply(g4, function(g) apply(a[, , grupo == g, drop = FALSE], 1:2, sum), matrix(0, 52, D)) # 52 x D x 4
  G2 <- plogis(qlogis(pmin(pmax(G, 1e-12), 1 - 1e-12)) + aperm(array(e, c(D, 4, 52)), c(3, 1, 2)))
  mult <- ifelse(G > 1e-12, G2 / pmax(G, 1e-12), 1)
  out <- a
  for (g in g4) out[, , grupo == g] <- a[, , grupo == g] * as.vector(mult[, , g])
  out / as.vector(apply(out, 1:2, sum))
}

# ---- shocks geográficos ------------------------------------------------------------
tg <- read_csv("2026/10/tau_shock_draws.csv", show_col_types = FALSE)
tr <- read_csv("2026/10/tau_regionales.csv", show_col_types = FALSE)
i_t <- sample.int(max(tg$draw), D, replace = TRUE)
tau_g <- function(f, col) (tg |> filter(familia == f) |> arrange(draw) |> pull(all_of(col)))[i_t]
TC <- vapply(g4, tau_g, numeric(D), col = "tau_c")
TP <- vapply(g4, tau_g, numeric(D), col = "tau_p")
rms <- function(M) sqrt(rowMeans(M^2))
reg <- c(ERC = "ERC", JUNTS = "Junts", PNV = "PNV", BILDU = "EH Bildu", BNG = "BNG", CCA = "CC")
tau_de <- function(f, M, col) {
  if (f %in% g4) return(M[, f])
  if (f %in% names(reg)) return(rep(tr[[col]][tr$familia == reg[[f]]], D))
  rms(M) # SALF y AA heredan el RMS de los grandes, como en el seguimiento
}
fam_shock <- c(g4, names(reg), "SALF", "AA")
ccaa <- prov_tab$ccaa[match(as.integer(dimnames(v)[[1]]), prov_tab$prov)]
ic <- match(ccaa, sort(unique(ccaa)))
aplica_shock <- function(a) {
  out <- a
  for (f in fam_shock) { # una familia cada vez: matrices 52 x D
    s <- matrix(rnorm(max(ic) * D), max(ic), D)[ic, ] * rep(tau_de(f, TC, "tau_c"), each = 52) +
      matrix(rnorm(52 * D), 52, D) * rep(tau_de(f, TP, "tau_p"), each = 52)
    k <- which(grupo == f)
    tot <- apply(a[, , k, drop = FALSE], 1:2, sum)
    m <- exp(s)
    m <- m * rep(colSums(tot * w) / pmax(colSums(tot * m * w), 1e-15), each = 52) # recentrado nacional
    out[, , k] <- a[, , k] * as.vector(m)
  }
  out / as.vector(apply(out, 1:2, sum))
}

capas <- list(
  `0 MRP` = v,
  `1 + error nacional` = aplica_error(v, e_tam),
  `2 + antelación` = aplica_error(v, e_tam * f_mix),
  `2b antelación por partido` = aplica_error(v, sweep(e_tam, 2, f_par[g4], `*`))
)
set.seed(2412)
capas[["3 + shocks provinciales"]] <- aplica_shock(capas[["2 + antelación"]])
set.seed(2412)
capas[["3b como 3, con sesgo medio"]] <- aplica_shock(aplica_error(v, e_tam * f_mix + e_mu))
stopifnot(all(vapply(capas, function(a) max(abs(apply(a, 1:2, sum) - 1)) < 1e-9 && all(a >= 0), TRUE)))

trozos <- split(seq_len(D), ceiling(seq_len(D) / 1000))
totales <- lapply(capas, function(a) {
  t <- do.call(rbind, lapply(trozos, function(i) apply(escanos(a[, i, , drop = FALSE]), 2:3, sum)))
  stopifnot(all(rowSums(t) == 350), nrow(t) == D)
  t
})
nac <- lapply(capas, nacional)

# ---- comprobaciones -----------------------------------------------------------------
res8 <- read_csv(file.path(dir_p, "datos", paste0("escanos_", fich, ".csv")), show_col_types = FALSE) |> filter(participacion == part)
stopifnot(all(apply(totales[[1]], 2, median)[res8$partido] == res8$esc_mediana),
          max(abs(colMeans(nac[[1]])[res8$partido] - res8$voto_media)) < 1e-6)
cat("OK: la capa 0 reproduce 08_postestrat.R\n")
desv <- function(M, f) { # sd del voto nacional del grupo, en puntos
  sd(rowSums(M[, grupo == f, drop = FALSE]))
}
p4 <- vapply(g4, function(f) mean(rowSums(nac[[1]][, grupo == f, drop = FALSE])), 0)
cat("\nsd del voto nacional (puntos); esperada = sd(e) x p(1-p), capa 1\n")
print(round(rbind(esperada_capa1 = apply(e_tam, 2, sd) * p4 / 100 * (1 - p4 / 100) * 100,
                  t(vapply(names(capas), function(k) vapply(g4, function(f) desv(nac[[k]], f), 0), numeric(4)))), 2))
cat("\nmedia del voto nacional por capa\n")
print(round(t(vapply(names(capas), function(k) vapply(g4, function(f) mean(rowSums(nac[[k]][, grupo == f, drop = FALSE])), 0), numeric(4))), 2))

# ---- resumen ---------------------------------------------------------------------------
resumen <- bind_rows(lapply(names(capas), function(k) {
  t <- totales[[k]]
  n <- nac[[k]]
  tibble(capa = k, partido = partidos_29n, voto = colMeans(n), voto_p05 = apply(n, 2, quantile, 0.05), voto_p95 = apply(n, 2, quantile, 0.95),
         esc_media = colMeans(t), esc_med = apply(t, 2, median), esc_p05 = apply(t, 2, quantile, 0.05), esc_p95 = apply(t, 2, quantile, 0.95))
}))
mayor <- bind_rows(lapply(names(capas), function(k) {
  t <- totales[[k]]
  n <- nac[[k]]
  ppv <- t[, "PP"] + t[, "VOX"]
  tibble(capa = k, ppvox = median(ppv), ppvox_p05 = quantile(ppv, 0.05), ppvox_p95 = quantile(ppv, 0.95),
         p_ppvox_176 = mean(ppv >= 176), p_pp_mas_voto = mean(n[, "PP"] > n[, "PSOE"]), p_pp_mas_esc = mean(t[, "PP"] > t[, "PSOE"]),
         p_vox_segundo = mean(t[, "VOX"] > pmin(t[, "PP"], t[, "PSOE"])))
}))
cat("\n== escaños: mediana [p5-p95] ==\n")
print(resumen |> filter(partido %in% c("PSOE", "PP", "VOX", "FA", "ERC")) |>
        transmute(capa, partido, x = sprintf("%g [%g-%g]", esc_med, round(esc_p05), round(esc_p95))) |>
        pivot_wider(names_from = partido, values_from = x), width = 140)
cat("\n== voto: media [p5-p95] (%) ==\n")
print(resumen |> filter(partido %in% c("PSOE", "PP", "VOX")) |>
        transmute(capa, partido, x = sprintf("%.1f [%.1f-%.1f]", voto, voto_p05, voto_p95)) |>
        pivot_wider(names_from = partido, values_from = x), width = 140)
cat("\n== mayorías y orden ==\n")
print(mayor |> mutate(across(starts_with("p_"), ~ round(100 * .x, 1))), width = 140)
write_csv(resumen, file.path(dir_p, "datos", paste0("error_", version, ".csv")))
write_csv(mayor, file.path(dir_p, "datos", paste0("error_", version, "_mayorias.csv")))
saveRDS(list(totales = totales, mayorias = mayor, resumen = resumen), file.path(dir_p, "datos", paste0("error_", version, "_totales.rds")))
cat("\nguardados datos/error_", version, "{.csv,_mayorias.csv,_totales.rds}\n", sep = "")
