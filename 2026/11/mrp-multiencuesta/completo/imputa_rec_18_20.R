# Los de 18-20 sin recuerdo (NO_PODIA): darles el recuerdo de los de 21-24 de su
# provincia (17 nov 2026). Dos usos:
#
# 1. Versión barata (IMPUTA_1820=1 en 12 y 21, sin reajustar): cada celda de
#    18-20 se parte en filas por recuerdo y se predice como si fuese de 21-24
#    (edad, recuerdo, predictor de grupo de 21+ y participación de 21-24).
#    - IMPUTA_1820_EDU=1 (sufijo _r21): donante provincia x sexo x estudios.
#      DESCARTADA: a los 18-20 los estudios aún no son los finales (estudios
#      medios = estudiando) y emparejar por estudios copia a los de 21-24 que no
#      fueron a la universidad: 18-20 con 31,4 % de VOX frente a 28,3 % de 21-24
#      (70,4 %), cuando en bruto votan igual (23,2 / 23,1; n 628 / 1.209).
#    - IMPUTA_1820_EDU=0 (sufijo _r21b): donante provincia x sexo; se copian
#      recuerdo y estudios.
#
# 2. Versión cara (VARIANTE=semilla_mn_lr, recuerdo latente): el recuerdo de cada
#    entrevistado de 18-20 es desconocido; el modelo (voto y participación) mezcla
#    sobre los recuerdos con los pesos pi_rec_21_24() de su provincia y sexo, y
#    conserva el efecto de edad propio de los 18-20 y su predictor de grupo. En la
#    tabla, cada celda de 18-20 se parte por recuerdo con los mismos pesos, pero
#    sigue siendo de 18-20 y conserva sus estudios (como_21_24 = FALSE).
#
# imputa_rec_18_20() devuelve post con tres columnas más: edad_real, rec_real y
# edu_real (las de la tabla: 18-20 y NO_PODIA para las filas partidas). edad, rec
# y edu son las que usa el modelo.

# Reparto del recuerdo de los de 21-24 por provincia y sexo, de la tabla de
# postestratificación. Array n_prov x 2 (H, M) x n_rec que suma 1 en el recuerdo.
pi_rec_21_24 <- function(post, prov_lv, rec_lv) {
  post <- as.data.frame(post)
  d <- post[as.character(post$edad) == "21-24", ]
  stopifnot(!any(as.character(d$rec) == "NO_PODIA"))
  ip <- match(as.character(d$prov), prov_lv)
  is <- match(as.character(d$sexo), c("H", "M"))
  ir <- match(as.character(d$rec), rec_lv)
  stopifnot(!anyNA(ip), !anyNA(is), !anyNA(ir))
  a <- array(0, c(length(prov_lv), 2, length(rec_lv)), list(prov_lv, c("H", "M"), rec_lv))
  for (k in seq_along(ip)) a[ip[k], is[k], ir[k]] <- a[ip[k], is[k], ir[k]] + d$N[k]
  tot <- apply(a, 1:2, sum)
  stopifnot(all(tot > 0))
  a <- sweep(a, 1:2, tot, "/")
  stopifnot(max(abs(apply(a, 1:2, sum) - 1)) < 1e-12)
  a
}

imputa_rec_18_20 <- function(post, con_edu = TRUE, como_21_24 = TRUE, donante = "21-24") {
  post <- as.data.frame(post)
  post$edad_real <- post$edad
  post$rec_real <- post$rec
  post$edu_real <- post$edu
  es18 <- as.character(post$edad) == "18-20"
  stopifnot(all(as.character(post$rec[es18]) == "NO_PODIA"))
  clave <- function(d) if (con_edu) paste(d$prov, d$sexo, d$edu) else paste(d$prov, d$sexo)
  # donante: tramos de edad que prestan el reparto. Por defecto 21-24; la
  # sensibilidad de la tabla (17 nov 2026, DONANTE_1820 en 12 y 21) usa 25-34 o 21-24 + 25-34
  stopifnot(all(donante %in% c("21-24", "25-34")), como_21_24 || !con_edu || identical(donante, "21-24"))
  don <- post[as.character(post$edad) %in% donante, ]
  stopifnot(nrow(don) > 0, !any(as.character(don$rec) == "NO_PODIA"))
  don$k <- clave(don)
  don$w <- don$N / ave(don$N, don$k, FUN = sum) # reparto en su grupo
  if (!como_21_24) { # versión cara: solo el recuerdo, por provincia x sexo
    stopifnot(!con_edu)
    don <- aggregate(w ~ k + rec, don, sum)
  }
  j18 <- post[es18, ]
  j18$k <- clave(j18)
  stopifnot(all(j18$k %in% don$k))
  copia <- c("rec", if (como_21_24 && !con_edu) "edu")
  m <- merge(j18[, setdiff(names(j18), copia)], don[, c("k", copia, "w")], by = "k")
  m$N <- m$N * m$w
  if (como_21_24) m$edad <- factor("21-24", levels(post$edad))
  m$rec <- factor(as.character(m$rec), levels(post$rec))
  if ("edu" %in% copia) m$edu <- factor(as.character(m$edu), levels(post$edu))
  nuevo <- rbind(post[!es18, ], m[, names(post)])
  # comprobaciones: la población no cambia, ni en total ni en los de 18-20
  stopifnot(abs(sum(nuevo$N) - sum(post$N)) < 1e-6 * sum(post$N),
            abs(sum(nuevo$N[as.character(nuevo$edad_real) == "18-20"]) - sum(post$N[es18])) < 1e-6,
            !anyNA(nuevo$rec), !anyNA(nuevo$edad), !anyNA(nuevo$edu))
  rownames(nuevo) <- NULL
  nuevo
}

# Factor de selección de los entrevistados (17 nov 2026). En el ajuste, el peso de
# cada recuerdo para un entrevistado de 18-20 debe ser el de los ENTREVISTADOS de
# 21-24, no el de la población: entre los de 21-24 que contestan, solo el 23 % se
# abstuvo (45 % en la población) y el PSOE pesa el 28 % (15 %). Con el reparto de la
# población, el modelo cree que los entrevistados de 18-20 son muy abstencionistas y
# compensa subiendo su efecto de edad (la participación de 18-20 seguía en el 57 %).
#   theta[r] = % de r entre los entrevistados de 21-24 / % de r en la población de 21-24
# (toda España). Recuerdos con menos de n_min entrevistas: un theta común, el del
# conjunto de esos recuerdos. Peso en el ajuste ∝ pi_rec_21_24() * theta.
# La tabla de postestratificación sigue con el reparto de la población.
theta_muestra <- function(rec_muestra, post, rec_lv, n_min = 30) {
  post <- as.data.frame(post)
  d <- post[as.character(post$edad) == "21-24", ]
  pob <- tapply(d$N, factor(as.character(d$rec), rec_lv), sum)
  pob[is.na(pob)] <- 0
  n <- table(factor(as.character(rec_muestra), rec_lv))
  n <- as.numeric(n[rec_lv]); names(n) <- rec_lv
  pob <- as.numeric(pob[rec_lv]); names(pob) <- rec_lv
  th <- (n / sum(n)) / (pob / sum(pob))
  peq <- n < n_min & pob > 0
  th[peq] <- (sum(n[peq]) / sum(n)) / (sum(pob[peq]) / sum(pob))
  th[pob == 0] <- 0 # NO_PODIA: no hay de 21-24
  th
}

# pi ponderado por theta y normalizado, en la matriz que esperan los .stan:
# fila (prov - 1) * 2 + sexo (1 H, 2 M), columna recuerdo
pi_ajuste <- function(pi_pob, theta) {
  stopifnot(identical(dimnames(pi_pob)[[3]], names(theta)))
  a <- sweep(pi_pob, 3, theta, "*")
  a <- sweep(a, 1:2, apply(a, 1:2, sum), "/")
  stopifnot(max(abs(apply(a, 1:2, sum) - 1)) < 1e-12)
  matrix(aperm(a, c(2, 1, 3)), dim(a)[1] * 2, dim(a)[3])
}
