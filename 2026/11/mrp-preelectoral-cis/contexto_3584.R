# Predictor de grupo del 3584 (23 nov 2026): log % del partido en la provincia el 23-J.
#
# Misma definición que mrp-multiencuesta/completo/contexto_18_20.R:
#   ctx[i, k] = log(% de k en la provincia el 23-J) - log(% de k en España el 23-J)
# (% sobre votos a partido, sin ABST ni NO_PODIA; targets_prov.rds). Se usa con dos
# coeficientes por partido en el modelo: b_np en las filas de 18-20 (`ctx`) y b_gp en
# las de 21+ (`ctx21`).
#
# Cambios por las candidaturas del 29-N:
#   - FA toma el % de SUMAR del 23-J (es su sucesora).
#   - PP toma PP + UPN (en Navarra van juntos el 29-N; en 2023, por separado).
#   - Sin equivalente en el 23-J (PODEMOS, COMPROMIS, AA, UPC, ARA_MES, SALF, BLANCO):
#     ctx = 0. Fuera del territorio: ctx = 0 (ya tienen offset -20).
#   - % = 0 dentro del territorio: el de la comunidad.
# El centrado con el % nacional no cambia el ajuste (lo absorben NO_PODIA y alpha).

ctx_3584 <- function(prov, filas, voto_lv, dir_multi = "2026/11/mrp-multiencuesta/datos") {
  prov <- as.character(prov)
  stopifnot(length(prov) == length(filas), !anyNA(prov), all(filas %in% 0:1))
  prov_ccaa <- readRDS(file.path(dir_multi, "prov_ccaa.rds"))
  rp <- readRDS(file.path(dir_multi, "targets_prov.rds"))$rec_prov |>
    dplyr::mutate(prov = as.character(prov), rec = as.character(rec)) |>
    dplyr::filter(!rec %in% c("ABST", "NO_PODIA"))
  equiv <- c(SUMAR = "FA", UPN = "PP") # 23-J -> 29-N
  rp$k <- ifelse(rp$rec %in% names(equiv), equiv[rp$rec], rp$rec)
  rp$ccaa <- as.character(prov_ccaa$ccaa[match(rp$prov, as.character(prov_ccaa$prov))])
  stopifnot(!anyNA(rp$ccaa))

  tot_prov <- rowsum(rp$N, rp$prov)[, 1]
  tot_ccaa <- rowsum(rp$N, rp$ccaa)[, 1]
  partidos <- intersect(voto_lv, unique(rp$k))
  s_prov <- xtabs(N ~ prov + k, rp)[, partidos, drop = FALSE] / tot_prov[rownames(xtabs(N ~ prov + k, rp))]
  s_ccaa <- xtabs(N ~ ccaa + k, rp)[, partidos, drop = FALSE] / tot_ccaa[rownames(xtabs(N ~ ccaa + k, rp))]
  s_nac <- colSums(xtabs(N ~ prov + k, rp)[, partidos, drop = FALSE]) / sum(rp$N)

  ccaa <- as.character(prov_ccaa$ccaa[match(prov, as.character(prov_ccaa$prov))])
  stopifnot(!anyNA(ccaa), all(prov %in% rownames(s_prov)))
  s <- s_prov[prov, , drop = FALSE]
  s <- ifelse(s > 0, s, s_ccaa[ccaa, , drop = FALSE]) # 0 dentro del territorio: el de la comunidad
  l <- ifelse(s > 0, log(s), NA_real_)
  l <- sweep(l, 2, log(s_nac))
  l[is.na(l)] <- 0
  # fuera del territorio del 29-N: 0
  m <- mascara_29n()[as.integer(prov), partidos, drop = FALSE]
  l[m == 0] <- 0
  out <- matrix(0, length(prov), length(voto_lv), dimnames = list(NULL, voto_lv))
  out[, partidos] <- l * filas
  stopifnot(all(is.finite(out)), all(out[filas == 0, ] == 0))
  out
}
