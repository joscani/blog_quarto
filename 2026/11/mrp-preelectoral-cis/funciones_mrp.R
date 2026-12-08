# Funciones comunes del MRP del 3584: leer draws de NumPyro y calcular las
# probabilidades de voto de un conjunto de celdas. Las usan 04_datos_falsos.R
# y la postestratificación.
#
# Las celdas son un data.frame con prov (1..52), sexo ("H"/"M"), edad, edu,
# rec (factores con los niveles de lv) y, si el modelo la tiene, ideol3.
# Índices igual que en 03_celdas.R y numpyro/mrp_3584_np.py.

source("2026/11/mrp-preelectoral-cis/contexto_3584.R") # ctx_3584

lee_draws <- function(f) {
  np <- reticulate::import("numpy")
  z <- np$load(f)
  nombres <- reticulate::py_to_r(z$files)
  out <- lapply(nombres, function(k) reticulate::py_to_r(z$get(k)))
  names(out) <- nombres
  out
}

# Media posterior de cada parámetro (draws en la primera dimensión)
medias_draws <- function(dr) {
  par <- intersect(c("alpha", "b_mujer", "b_dud", "b_np", "b_gp", grep("^a_", names(dr), value = TRUE)), names(dr))
  lapply(dr[par], function(x) if (is.null(dim(x))) x else colMeans(x, dims = 1))
}

# Índices 1-based de las celdas en cada efecto
indices_celdas <- function(celdas, lv) {
  ccaa_de_prov <- prov_tab$ccaa[match(as.integer(as.character(celdas$prov)), prov_tab$prov)]
  i <- list(
    mujer = as.integer(celdas$sexo == "M"),
    edad = as.integer(factor(celdas$edad, levels = lv$edad)),
    edu = as.integer(factor(celdas$edu, levels = lv$edu)),
    rec = as.integer(factor(celdas$rec, levels = lv$rec)),
    ccaa = match(ccaa_de_prov, lv$ccaa),
    prov = match(as.integer(as.character(celdas$prov)), lv$prov)
  )
  i$ccaa_rec <- (i$ccaa - 1L) * length(lv$rec) + i$rec
  # predictor de grupo (contexto_3584.R): C x J, 18-20 en ctx y 21+ en ctx21
  joven <- as.integer(as.character(celdas$edad) == "18-20")
  i$ctx <- ctx_3584(celdas$prov, joven, lv$voto)
  i$ctx21 <- ctx_3584(celdas$prov, 1L - joven, lv$voto)
  if ("ideol3" %in% names(celdas)) i$ideol <- as.integer(celdas$ideol3)
  stopifnot(!anyNA(unlist(i)))
  i
}

# Lo mismo con D draws a la vez, sin bucles: arrays D x celdas x partidos.
# dr: salida de lee_draws(); d_sel: índices de los draws que se usan.
prob_celdas_draws <- function(dr, i, off, d_sel = seq_len(dim(dr$alpha)[1])) {
  D <- length(d_sel)
  C <- length(i$mujer)
  J <- dim(dr$alpha)[2]
  rep_c <- function(v) aperm(array(v[d_sel, ], c(D, J, C)), c(1, 3, 2)) # D x J -> D x C x J
  ef <- function(nombre, idx) dr[[nombre]][d_sel, idx, , drop = FALSE]
  eta <- rep_c(dr$alpha) + rep_c(dr$b_mujer) * rep(i$mujer, each = D) +
    ef("a_edad", i$edad) + ef("a_edu", i$edu) + ef("a_rec", i$rec) +
    ef("a_ccaa", i$ccaa) + ef("a_prov", i$prov) + rep(off, each = D)
  if (!is.null(dr$a_ccaa_rec)) eta <- eta + ef("a_ccaa_rec", i$ccaa_rec)
  if (!is.null(dr$a_ideol)) eta <- eta + ef("a_ideol", i$ideol)
  if (!is.null(dr$b_np)) eta <- eta + rep(i$ctx, each = D) * rep_c(dr$b_np) + rep(i$ctx21, each = D) * rep_c(dr$b_gp)
  softmax3 <- function(x) {
    e <- exp(x - as.vector(apply(x, 1:2, max)))
    e / as.vector(apply(e, 1:2, sum))
  }
  # Modelo sin parte de dudosos (ideología): dudoso = seguro
  if (is.null(dr$b_dud)) {
    p <- softmax3(eta)
    return(list(seguro = p, dudoso = p))
  }
  d <- rep_c(dr$b_dud) + ef("a_dud_edad", i$edad) + ef("a_dud_rec", i$rec)
  if (!is.null(dr$a_dud_ideol)) d <- d + ef("a_dud_ideol", i$ideol)
  list(seguro = softmax3(eta), dudoso = softmax3(eta + d))
}

# Suma por grupo (p. ej. provincia) de un array D x C x J ponderado por N:
# devuelve G x D x J con la proporción de cada partido en el grupo.
postestratifica <- function(p, N, grupo) {
  D <- dim(p)[1]
  C <- dim(p)[2]
  J <- dim(p)[3]
  m <- matrix(aperm(p, c(2, 1, 3)) * N, nrow = C) # C x (D*J)
  s <- rowsum(m, grupo) / as.vector(rowsum(N, grupo))
  array(s, c(nrow(s), D, J), dimnames = list(rownames(s), NULL, NULL))
}

# Probabilidades (celdas x partidos) para seguros y dudosos con un juego de
# parámetros `par` (lista: alpha, b_mujer, b_dud y matrices a_<efecto>)
prob_celdas <- function(par, i, off) {
  eta <- outer(rep(1, length(i$mujer)), par$alpha) + outer(i$mujer, par$b_mujer) +
    par$a_edad[i$edad, ] + par$a_edu[i$edu, ] + par$a_rec[i$rec, ] +
    par$a_ccaa[i$ccaa, ] + par$a_prov[i$prov, ] + off
  if (!is.null(par$a_ccaa_rec)) eta <- eta + par$a_ccaa_rec[i$ccaa_rec, ]
  if (!is.null(par$a_ideol)) eta <- eta + par$a_ideol[i$ideol, ]
  if (!is.null(par$b_np)) eta <- eta + sweep(i$ctx, 2, par$b_np, `*`) + sweep(i$ctx21, 2, par$b_gp, `*`)
  softmax <- function(x) {
    x <- x - apply(x, 1, max)
    e <- exp(x)
    e / rowSums(e)
  }
  if (is.null(par$b_dud)) {
    p <- softmax(eta)
    return(list(seguro = p, dudoso = p))
  }
  d <- outer(rep(1, length(i$mujer)), par$b_dud) + par$a_dud_edad[i$edad, ] + par$a_dud_rec[i$rec, ]
  if (!is.null(par$a_dud_ideol)) d <- d + par$a_dud_ideol[i$ideol, ]
  list(seguro = softmax(eta), dudoso = softmax(eta + d))
}
