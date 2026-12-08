# Escaños del Congreso por provincia a partir del voto por provincia y draw.
#
# Reglas (como mrp-multiencuesta/completo/12_escenarios_voto_seg.R):
#   - umbral del 3 % sobre el voto válido CON blancos (LOREG);
#   - después OTROS y BLANCO no compiten;
#   - D'Hondt con los diputados del 29-N: los del 23-J (ref_provincial_23J_13.csv)
#     con Madrid 38 y Cádiz 8.
# Aquí no hay reglas de coalición: las candidaturas del 3584 ya son las del 29-N.
#
# D'Hondt sin bucles: se generan todos los cocientes v / k (k = 1..S de la
# provincia) de todas las provincias y draws a la vez, se ordenan dentro de
# cada (provincia, draw) y se cuentan por partido los S mayores.
#
# Al ejecutar el script se comprueba contra el D'Hondt con bucle de
# 12_escenarios_voto_seg.R y se reparte el voto verdadero de los datos falsos.
#
#   Rscript 2026/11/mrp-preelectoral-cis/06_escanos.R

library(readr)
library(dplyr)

diputados_29n <- function() {
  ref13 <- read_csv("2026/10/ref_provincial_23J_13.csv", show_col_types = FALSE)
  d <- ref13 |>
    distinct(prov = as.integer(codigo_provincia), diputados) |>
    arrange(prov)
  d$diputados[d$prov == 28] <- 38
  d$diputados[d$prov == 11] <- 8
  stopifnot(nrow(d) == 52, sum(d$diputados) == 350)
  setNames(d$diputados, d$prov)
}

# votos: array provincia x draw x partido (proporciones o votos), con dimnames
# [[1]] = códigos de provincia y [[3]] = partidos. Devuelve un array igual con
# escaños (enteros).
escanos <- function(votos, diputados = diputados_29n(), umbral = 0.03, fuera = c("OTROS", "BLANCO")) {
  P <- dim(votos)[1]
  D <- dim(votos)[2]
  J <- dim(votos)[3]
  S <- unname(diputados[dimnames(votos)[[1]]])
  stopifnot(!anyNA(S))
  v <- votos / as.vector(apply(votos, 1:2, sum)) # proporción del voto válido con blancos
  v[v < umbral] <- 0
  v[, , dimnames(votos)[[3]] %in% fuera] <- 0

  # cocientes: una fila por (provincia, draw, partido, k), k = 1..S_provincia
  n_k <- rep(S, times = D * J) # el array va en orden provincia, draw, partido
  base <- rep(seq_len(P * D * J), n_k)
  k <- sequence(n_k)
  q <- as.vector(v)[base] / k
  g <- ((base - 1) %% (P * D)) + 1 # grupo (provincia, draw)
  pj <- ((base - 1) %/% (P * D)) + 1 # partido
  o <- order(g, -q)
  rango <- sequence(tabulate(g[o], nbins = P * D))
  gana <- o[rango <= rep(S, times = D)[g[o]]]
  out <- array(0L, dim(votos), dimnames(votos))
  t <- tabulate((pj[gana] - 1) * (P * D) + g[gana], nbins = P * D * J)
  out[] <- t
  out
}

if (sys.nframe() == 0) {
  source("2026/11/mrp-preelectoral-cis/00_partidos.R")
  dip <- diputados_29n()

  # 1. Comprobación contra el D'Hondt con bucle, con voto al azar
  dhondt_bucle <- function(v, n) {
    r <- setNames(numeric(length(v)), names(v))
    for (i in seq_len(n)) {
      k <- which.max(v / (r + 1))
      r[k] <- r[k] + 1
    }
    r
  }
  set.seed(1)
  D <- 20
  J <- length(partidos_29n)
  vv <- array(rgamma(52 * D * J, 1), c(52, D, J), list(names(dip), NULL, partidos_29n))
  e1 <- escanos(vv, dip)
  vn <- vv / as.vector(apply(vv, 1:2, sum))
  vn[vn < 0.03] <- 0
  vn[, , c("OTROS", "BLANCO")] <- 0
  e2 <- array(0, dim(vv), dimnames(vv))
  for (p in 1:52) for (d in 1:D) e2[p, d, ] <- dhondt_bucle(vn[p, d, ], dip[p])
  cat("D'Hondt sin bucles = con bucle:", identical(as.vector(e1), as.vector(as.integer(e2))), "\n")
  stopifnot(identical(as.vector(e1), as.vector(as.integer(e2))), all(apply(e1, 2, sum) == 350))

  # 2. Voto verdadero de los datos falsos
  verdad <- readRDS("2026/11/mrp-preelectoral-cis/datos/falsos_verdad.rds")
  vf <- array(verdad$voto_prov, c(52, 1, J), list(rownames(verdad$voto_prov), NULL, partidos_29n))
  ef <- escanos(vf, dip)
  cat("\nescaños con el voto verdadero de los datos falsos:\n")
  print(colSums(ef[, 1, ])[colSums(ef[, 1, ]) > 0])
}
