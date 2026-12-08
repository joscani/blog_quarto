# Predictor de grupo para los de 18-20 (VARIANTE=semilla_mn_np, 16 nov 2026).
# Lo usan 11 (ajuste), 12 y 21 (postestratificación), para que sea el mismo.
#
# Los de 18-20 tienen recuerdo NO_PODIA y no reciben la información política de
# su provincia que el recuerdo da al resto. En sus filas, para cada partido k:
#   ctx[i, k] = log(% de k en la provincia el 23-J) - log(% de k en España el 23-J)
# y el modelo suma b_ctx * ctx[i, k] al predictor lineal (un solo b para toda España;
# probado en 49_vox_18_20_contexto.R y en la pendiente aleatoria por CCAA).
# - % sobre los votos a partido del 23-J (targets_prov.rds, sin ABST ni NO_PODIA).
# - Sin provincia conocida: el % de su comunidad.
# - % = 0 dentro del territorio (VOX en Santa Cruz de Tenerife): el de la comunidad.
# - Partidos sin equivalente en el 23-J (PODEMOS, AA, BLANCO) y regionales fuera de
#   su territorio: ctx = 0 (sin término; fuera del territorio ya tienen offset -Inf).
# - Resto de filas (21 y más): ctx = 0.
# El centrado (con el % nacional, un número fijo) no cambia el ajuste: lo absorbe el
# efecto NO_PODIA de cada partido. Es el mismo en el ajuste y en la postestratificación.

contexto_18_20 <- function(prov, ccaa, np, voto_lv, dir_datos) {
  stopifnot(length(prov) == length(ccaa), length(np) == length(ccaa), !anyNA(ccaa), !anyNA(np))
  prov_ccaa <- readRDS(file.path(dir_datos, "prov_ccaa.rds"))
  prov_ccaa <- data.frame(prov = as.character(prov_ccaa$prov), ccaa = as.character(prov_ccaa$ccaa))
  rp <- readRDS(file.path(dir_datos, "targets_prov.rds"))$rec_prov
  rp <- data.frame(prov = as.character(rp$prov), rec = as.character(rp$rec), N = rp$N)
  rp <- rp[!rp$rec %in% c("ABST", "NO_PODIA"), ]
  rp$ccaa <- prov_ccaa$ccaa[match(rp$prov, prov_ccaa$prov)]
  partidos <- intersect(voto_lv, unique(rp$rec))
  # % por provincia y por comunidad (matrices con un partido por columna)
  s_prov <- xtabs(N ~ prov + rec, rp)[, partidos, drop = FALSE]
  s_prov <- s_prov / rowSums(xtabs(N ~ prov + rec, rp))
  s_ccaa <- xtabs(N ~ ccaa + rec, rp)[, partidos, drop = FALSE]
  s_ccaa <- s_ccaa / rowSums(xtabs(N ~ ccaa + rec, rp))
  ccaa <- as.character(ccaa)
  prov <- as.character(prov)
  s <- s_ccaa[ccaa, , drop = FALSE]
  con_prov <- !is.na(prov)
  stopifnot(all(prov[con_prov] %in% rownames(s_prov)), all(ccaa %in% rownames(s_ccaa)))
  s[con_prov, ] <- s_prov[prov[con_prov], , drop = FALSE]
  s_cc <- s_ccaa[ccaa, , drop = FALSE]
  s <- ifelse(s > 0, s, s_cc) # 0 dentro del territorio: el de la comunidad
  l <- ifelse(s > 0, log(s), NA_real_)
  # centrado con el % nacional (NA = fuera del territorio)
  s_nac <- colSums(xtabs(N ~ prov + rec, rp)[, partidos, drop = FALSE]) / sum(rp$N)
  l <- sweep(l, 2, log(s_nac))
  l[is.na(l)] <- 0
  out <- matrix(0, length(ccaa), length(voto_lv), dimnames = list(NULL, voto_lv))
  out[, partidos] <- l * np
  stopifnot(all(is.finite(out)), all(out[np == 0, ] == 0))
  out
}
