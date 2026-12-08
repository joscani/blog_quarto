# Lengua cooficial x 18-24 (VARIANTE=semilla_mn_lr_np24, 17 nov 2026). Lo usan 11, 12 y 21.
# Comunidades con lengua cooficial; jóvenes = 18-20 y 21-24. El efecto b_lp solo se
# estima para los partidos de toda España (los que no tienen territorio en 00_partidos.R).
lengua_cooficial <- c("Cataluña", "País Vasco", "Galicia", "Navarra", "Comunitat Valenciana", "Baleares")
edades_jovenes_24 <- c("18-20", "21-24")

lengua_joven <- function(ccaa, edad) {
  ccaa <- as.character(ccaa)
  stopifnot(!anyNA(ccaa), !anyNA(edad), all(lengua_cooficial %in% ccaa))
  as.numeric(ccaa %in% lengua_cooficial & as.character(edad) %in% edades_jovenes_24)
}

# índices (en voto_lv) de los partidos de toda España; necesita `territorio` (00_partidos.R)
partidos_lp <- function(voto_lv) {
  idx <- which(!voto_lv %in% names(territorio))
  stopifnot(length(idx) >= 2, all(c("PP", "PSOE", "VOX", "SUMAR") %in% voto_lv[idx]))
  idx
}
