# Escenarios de participación con el modelo de voto seguro / dudoso
# (completo/stan/mrp_voto_seg.stan; con FUENTE=numpyro, su port a NumPyro) y la
# participación del (II) (stan/mrp_part.stan). Casa media, mes 2026-10, celdas del (II).
#
# En cada celda q y draw:
#   p_seg = softmax(eta_q),  p_dud = softmax(eta_q + d_q)     (modelo de voto)
#   pi    = P("10" | q), sin calibrar;  pi_cal = plogis(logit(pi) + delta_e)
# con delta_e tal que la participación de la población es la del escenario e.
# Dos métodos:
#   seg:   votan los seguros (N * pi) con p_seg y, si pi_cal > pi, los dudosos
#          que entran (N * (pi_cal - pi)) con p_dud. Si pi_cal < pi, votan
#          N * pi_cal seguros. Los que entran votan como los dudosos de su celda.
#   celda: votan N * pi_cal con el reparto medio de la celda,
#          m * p_seg + (1 - m) * p_dud, m = P(seguro | da partido) =
#          plogis(logit(pi) + c_mezcla). Es lo que daría un modelo sin
#          seguro / dudoso: los que entran votan como la media de su celda.
#
# Escaños: D'Hondt por provincia con el mapa del 29-N, como 08_escanos.R. El
# umbral del 3 % se aplica sobre el voto válido CON blancos (LOREG: el voto en
# blanco es válido); después BLANCO y OTROS no compiten.
#
# Entradas: completo/datos/fit_voto_seg.rds (con FUENTE=numpyro,
# completo/datos/voto_seg_numpyro_draws_nuts.npz), datos/fit_separado_nuts_part.rds,
# completo/datos/entradas_escenarios.rds (celdas y niveles, de 11b_entradas_escenarios.R),
# completo/datos/datos_voto_seg.rds (c_mezcla).
# Salidas en completo/datos/escenarios_seg/ (con FUENTE=numpyro,
# escenarios_seg_numpyro/): escenarios_{voto,escanos,mayorias,entrantes}.csv,
# escenarios_part.png, escenarios.rds.
#
#   Rscript 2026/11/mrp-multiencuesta/completo/12_escenarios_voto_seg.R
#   FUENTE=numpyro Rscript ...

library(dplyr)
library(tidyr)
library(readr)
library(ggplot2)
library(posterior)

fuente <- Sys.getenv("FUENTE", "stan")
stopifnot(fuente %in% c("stan", "numpyro"))
dir_proy <- here::here("2026/11/mrp-multiencuesta")
dir_datos <- file.path(dir_proy, "datos")
dir_completo <- file.path(dir_proy, "completo", "datos")
# VARIANTE=con_nov (solo con FUENTE=numpyro): datos y draws con el 40dB de noviembre
variante <- Sys.getenv("VARIANTE", "")
# VARIANTE=tabla_ccaa: draws de NumPyro reajustados con los pesos de provincia de
# la tabla con semilla de CCAA (14 nov 2026)
# VARIANTE=tabla_ccaa_cjoven: lo mismo con el efecto CCAA x joven (--ccaa-joven)
# VARIANTE=semilla_mn (16 nov 2026, solo con FUENTE=stan): tabla con semilla multinivel,
# su ajuste de participación y fit_voto_seg_semilla_mn.rds. Escribe escenarios_seg_semilla_mn/.
# VARIANTE=semilla_mn_ct (16 nov 2026, FUENTE=stan): lo mismo con el modelo con
# tramo x CCAA (fit_voto_seg_semilla_mn_ct.rds). Escribe escenarios_seg_semilla_mn_ct/.
# VARIANTE=semilla_mn_np: modelo con predictor de grupo de los 18-20. Escribe escenarios_seg_semilla_mn_np/.
# VARIANTE=semilla_mn_lr (17 nov 2026): como semilla_mn_gp, con el recuerdo de los 18-20
# latente (fit_voto_seg_semilla_mn_lr.rds y fit_separado_nuts_part_semilla_mn_lr.rds).
# VARIANTE=semilla_mn_lr_np24 (17 nov 2026): como semilla_mn_lr, con el predictor de los
# jóvenes para 18-24 y lengua cooficial x 18-24 (fit_voto_seg_semilla_mn_lr_np24.rds)
es_mn <- variante %in% c("semilla_mn", "semilla_mn_ct", "semilla_mn_np", "semilla_mn_gp", "semilla_mn_lr",
                         "semilla_mn_lr_np24", "semilla_mn_lr_c24")
con_ct <- variante == "semilla_mn_ct"
# VARIANTE=semilla_mn_lr_c24 (18 nov 2026): como semilla_mn_lr_np24 sin lengua (solo el corte en 24)
con_np24 <- variante == "semilla_mn_lr_np24" # lengua x 18-24
corte24 <- variante %in% c("semilla_mn_lr_np24", "semilla_mn_lr_c24") # predictor de los jóvenes para 18-24
con_lr <- variante %in% c("semilla_mn_lr", "semilla_mn_lr_np24", "semilla_mn_lr_c24")
con_gp <- variante %in% c("semilla_mn_gp", "semilla_mn_lr", "semilla_mn_lr_np24", "semilla_mn_lr_c24")
con_np <- variante %in% c("semilla_mn_np", "semilla_mn_gp", "semilla_mn_lr", "semilla_mn_lr_np24", "semilla_mn_lr_c24")
stopifnot(variante %in% c("", "con_nov", "tabla_ccaa", "tabla_ccaa_cjoven", "semilla_mn", "semilla_mn_ct",
                          "semilla_mn_np", "semilla_mn_gp", "semilla_mn_lr", "semilla_mn_lr_np24", "semilla_mn_lr_c24"),
          # variantes viejas (con_nov, tabla_ccaa*): solo NumPyro; semilla_mn_*: Stan o, desde el
          # 18 nov 2026, NumPyro (numpyro/mrp_voto_seg_np.py con el npz de la variante)
          variante == "" || es_mn || fuente == "numpyro",
          fuente == "stan" || !con_ct)
suf <- if (variante == "") "" else paste0("_", variante)
suf_mn <- if (es_mn) "_semilla_mn" else "" # entradas y participación propias de semilla_mn
suf_fit <- if (es_mn) suf else "" # fit del voto de la variante
dir_salida <- file.path(dir_completo, paste0(if (fuente == "stan") "escenarios_seg" else "escenarios_seg_numpyro", suf))
dir.create(dir_salida, showWarnings = FALSE)
source(file.path(dir_proy, "00_partidos.R")) # territorio

nd <- 1000L
set.seed(2026)

# ---- 1. Celdas, niveles, escenarios -------------------------------------------

entradas <- readRDS(file.path(dir_completo, paste0("entradas_escenarios", suf_mn, ".rds")))
post <- entradas$post
# IMPUTA_1820=1 (17 nov 2026): los de 18-20 se predicen como los de 21-24 de su
# provincia, sexo y estudios (imputa_rec_18_20.R). Mismos fits; salidas con _r21.
imputa_1820 <- Sys.getenv("IMPUTA_1820", "") == "1"
if (imputa_1820) {
  source(file.path(dir_proy, "completo", "imputa_rec_18_20.R"))
  con_edu_1820 <- Sys.getenv("IMPUTA_1820_EDU", "1") == "1"
  post <- imputa_rec_18_20(post, con_edu = con_edu_1820)
}
# VARIANTE=semilla_mn_lr (17 nov 2026): recuerdo latente de los 18-20 en el ajuste;
# en la tabla, sus celdas se parten por el recuerdo de los de 21-24 de su provincia
# y sexo, pero siguen siendo de 18-20 (su edad, estudios y predictor de grupo)
if (con_lr) {
  stopifnot(!imputa_1820)
  source(file.path(dir_proy, "completo", "imputa_rec_18_20.R"))
  # DONANTE_1820 (17 nov 2026): sensibilidad de la tabla. "2534" = reparto de 25-34;
  # "2134" = 21-24 y 25-34 juntos. El ajuste no cambia (sigue con 21-24); salidas _d2534 / _d2134
  donante_1820 <- Sys.getenv("DONANTE_1820", "2124")
  stopifnot(donante_1820 %in% c("2124", "2534", "2134"))
  post <- imputa_rec_18_20(post, con_edu = FALSE, como_21_24 = FALSE,
                           donante = switch(donante_1820, "2124" = "21-24", "2534" = "25-34", "2134" = c("21-24", "25-34")))
}
suf_1820 <- if (!imputa_1820) "" else if (con_edu_1820) "_r21" else "_r21b"
if (con_lr && donante_1820 != "2124") suf_1820 <- paste0("_d", donante_1820)
if (nzchar(suf_1820)) {
  dir_salida <- paste0(dir_salida, suf_1820)
  dir.create(dir_salida, showWarnings = FALSE)
}
lv <- entradas$lv
part_obj <- entradas$part_obj
mes_post <- entradas$mes_post # índice del mes en el ajuste de participación del (II)
# mes de la postestratificación del voto. Por defecto, el del (II) (2026-10).
# En la variante con_nov, noviembre (MES_POST); la participación sigue con el
# efecto de octubre, porque el ajuste del (II) no tiene noviembre
mes_post_txt <- Sys.getenv("MES_POST", if (variante == "con_nov") "2026-11" else as.character(lv$mes[mes_post]))
x_voto <- readRDS(file.path(dir_completo, paste0("datos_voto_seg", sub("_cjoven$|_lr_np24$|_lr_c24$|_ct$|_np$|_gp$|_lr$", "", suf), ".rds")))
c_mezcla <- x_voto$c_mezcla
# los índices de las celdas valen para los draws solo si los niveles son los del ajuste
# (en la variante, los meses nuevos van al final: basta con que los de antes coincidan)
for (k in names(lv)) {
  a <- as.character(lv[[k]]); b <- as.character(x_voto$lv[[k]])
  stopifnot(if (k == "mes" && variante != "") identical(a, head(b, length(a))) else identical(a, b))
}
mes_post_voto <- match(mes_post_txt, as.character(x_voto$lv$mes))
stopifnot(!is.na(mes_post_voto))
cat("postestratificación del voto en", mes_post_txt, "(participación con", as.character(lv$mes[mes_post]), ")\n")
if (mes_post_txt != "2026-10") dir_salida <- paste0(dir_salida, "_post", sub("-", "", mes_post_txt))
dir.create(dir_salida, showWarnings = FALSE)
P <- nrow(post)
N <- post$N
mujer <- as.numeric(post$sexo == "M")
ix <- function(x, niveles) {
  i <- match(as.character(x), niveles)
  stopifnot(!anyNA(i))
  i
}
i_edad <- ix(post$edad, lv$edad)
i_edu <- ix(post$edu, lv$edu)
i_rec <- ix(post$rec, lv$rec)
i_ccaa <- ix(post$ccaa, lv$ccaa)
joven <- as.numeric(as.character(post$edad) %in% c("18-20", "21-24")) # para a_ccaa_joven
i_prov <- ix(post$prov, lv$prov)
# tramo x CCAA (variante semilla_mn_ct): índice como en mrp_voto_seg_ct.stan
tramo_de_edad <- c("18-20" = 1L, "21-24" = 1L, "25-34" = 1L, "35-44" = 2L, "45-54" = 2L,
                   "55-64" = 2L, "65+" = 3L)
i_ct <- (i_ccaa - 1L) * 3L + unname(tramo_de_edad[as.character(post$edad)])
stopifnot(!anyNA(i_ct))
escenarios <- sort(c(0.65, part_obj, 0.75, 0.80))
metodos <- c("seg", "celda")
ne <- length(escenarios)
i_base <- which(escenarios == part_obj)

# ---- 2. Draws del voto, adelgazados a nd ----------------------------------------

vars_voto <- c("alpha", "b_mujer", "b_dud", "a_casa", "a_mes", "a_edad", "a_edu", "a_rec",
               "a_ccaa", "a_prov", "a_casa_rec", "a_dud_edad", "a_dud_rec")
if (fuente == "stan") {
  if (con_ct) vars_voto <- c(vars_voto, "a_ct")
  if (con_np && !con_gp) vars_voto <- c(vars_voto, "b_ctx")
  if (con_gp) vars_voto <- c(vars_voto, "b_np", "b_gp")
  if (con_np24) vars_voto <- c(vars_voto, "b_lp")
  dv <- as_draws_rvars(readRDS(file.path(dir_completo, paste0("fit_voto_seg", suf_fit, ".rds")))$fit$draws(vars_voto))
  g <- function(k) unname(draws_of(dv[[k]])) # draw x fila x partido, cadenas seguidas
  voto_lv <- as.character(x_voto$lv$voto)
} else {
  reticulate::use_virtualenv("~/.virtualenvs/r-mrp-numpyro", required = TRUE)
  np <- reticulate::import("numpy", convert = FALSE)
  z <- np$load(file.path(dir_completo, paste0("voto_seg_numpyro_draws_nuts", suf, ".npz")))
  g <- function(k) reticulate::py_to_r(z$`__getitem__`(k))
  voto_lv <- as.character(g("voto_lv"))
  stopifnot(identical(voto_lv, as.character(x_voto$lv$voto)))
  if ("a_ccaa_joven" %in% reticulate::py_to_r(z$files)) vars_voto <- c(vars_voto, "a_ccaa_joven")
  if (con_np && !con_gp) stop("semilla_mn_np no está portada a NumPyro")
  if (con_gp) vars_voto <- c(vars_voto, "b_np", "b_gp")
  if (con_np24) vars_voto <- c(vars_voto, "b_lp")
  stopifnot(all(vars_voto %in% reticulate::py_to_r(z$files)))
}
J <- length(voto_lv)
ctx_post <- NULL
if (con_np) { # predictor de grupo de los 18-20, el mismo que en el ajuste
  source(file.path(dir_proy, "completo", "contexto_18_20.R"))
  # filas con el predictor de los jóvenes: 18-20; en semilla_mn_lr_np24, 18-24 (como en 11)
  jov_post <- as.integer(as.character(post$edad) %in% if (corte24) c("18-20", "21-24") else "18-20")
  ctx_post <- contexto_18_20(as.character(post$prov), as.character(post$ccaa),
                             jov_post, voto_lv, dir_datos)
  if (con_gp) ctx21_post <- contexto_18_20(as.character(post$prov), as.character(post$ccaa),
                                           1L - jov_post, voto_lv, dir_datos)
}
lpj_post <- NULL
if (con_np24) { # lengua cooficial x 18-24, como en 11 (completo/lengua_joven.R)
  # solo `territorio`: 00_partidos.R define también rec_lv y otros nombres que no hay que pisar
  territorio <- local({ source(file.path(dir_proy, "00_partidos.R"), local = TRUE); territorio })
  source(file.path(dir_proy, "completo", "lengua_joven.R"))
  lpj_post <- lengua_joven(post$ccaa, post$edad)
  stopifnot(length(lpj_post) == nrow(post), sum(lpj_post) > 0)
}
n_tot <- dim(g("alpha"))[1]
sel <- round(seq(1, n_tot, length.out = nd))
V <- lapply(vars_voto, function(k) {
  a <- g(k)
  if (length(dim(a)) == 2) a[sel, , drop = FALSE] else a[sel, , , drop = FALSE]
})
names(V) <- vars_voto
stopifnot(dim(V$alpha)[2] == J)
n_casa <- dim(V$a_casa)[2]
n_rec <- length(lv$rec)
stopifnot(dim(V$a_casa_rec)[2] == n_casa * n_rec)

# máscara de territorio (log: 0 o -Inf), como el offset de 10_datos_voto_seg.R
territorio_mod <- territorio[names(territorio) != "AC"]
log_mask <- sapply(voto_lv, function(p) {
  if (p %in% names(territorio_mod)) {
    ifelse(post$ccaa %in% territorio_mod[[p]], 0, -Inf)
  } else {
    rep(0, P)
  }
})

softmax_filas <- function(e) {
  e <- e - apply(e, 1, max)
  p <- exp(e)
  p / rowSums(p)
}

# ---- 3. Draws de la participación (Stan, (II)), adelgazados a nd ---------------

ap <- readRDS(file.path(dir_datos, paste0("fit_separado_nuts_part", suf_mn, if (con_lr) "_lr", ".rds")))$fit
dp <- as_draws_matrix(ap$draws(c("alpha_t", "b_mujer_t", "a_mes_t", "a_edad_t",
                                 "a_edu_t", "a_rec_t", "a_ccaa_t", "a_prov_t", "delta")))
dp <- dp[round(seq(1, nrow(dp), length.out = nd)), ]
dp <- matrix(as.numeric(dp), nrow(dp), dimnames = list(NULL, colnames(dp))) # matriz simple
col_t <- function(v, i) unname(dp[, paste0(v, "[", i, "]"), drop = FALSE])

# ---- 4. Mapa de provincias (como 08_escanos.R) ---------------------------------

ref13 <- read_csv(here::here("2026/10", "ref_provincial_23J_13.csv"), show_col_types = FALSE)
prov_ref <- ref13 |>
  distinct(codigo_provincia, provincia, ccaa, diputados) |>
  arrange(codigo_provincia)
escanos_29n <- c("28" = 38, "11" = 8)
prov_ref <- prov_ref |>
  mutate(diputados = coalesce(unname(escanos_29n[as.character(codigo_provincia)]), diputados))
stopifnot(sum(prov_ref$diputados) == 350)
prov_i <- match(as.integer(as.character(post$prov)), as.integer(prov_ref$codigo_provincia))
stopifnot(!anyNA(prov_i))
A <- matrix(0, P, nrow(prov_ref))
A[cbind(seq_len(P), prov_i)] <- 1

# ---- 5. Votos por método, escenario y draw -------------------------------------

votos <- array(0, c(length(metodos), ne, nd, nrow(prov_ref), J),
               list(metodo = metodos, escenario = NULL, draw = NULL, provincia = NULL,
                    partido = voto_lv))
entrantes <- array(0, c(length(metodos), nd, J), list(metodo = metodos, draw = NULL, partido = voto_lv))
seguros_pct <- numeric(nd)
dif_delta <- numeric(nd)
t0 <- Sys.time()
for (d in seq_len(nd)) {
  # voto: casa media = media de (a_casa + a_casa_rec) sobre las casas
  casa_media <- Reduce(`+`, lapply(seq_len(n_casa), function(h) {
    matrix(V$a_casa[d, h, ], n_rec, J, byrow = TRUE) +
      V$a_casa_rec[d, (h - 1) * n_rec + seq_len(n_rec), ]
  })) / n_casa
  fila <- function(a, i) a[d, i, , drop = TRUE]
  eta <- matrix(V$alpha[d, ], P, J, byrow = TRUE) +
    outer(mujer, V$b_mujer[d, ]) +
    matrix(V$a_mes[d, mes_post_voto, ], P, J, byrow = TRUE) +
    fila(V$a_edad, i_edad) + fila(V$a_edu, i_edu) + fila(V$a_rec, i_rec) +
    fila(V$a_ccaa, i_ccaa) + fila(V$a_prov, i_prov) + casa_media[i_rec, ] + log_mask
  if (!is.null(V$a_ccaa_joven)) eta <- eta + joven * fila(V$a_ccaa_joven, i_ccaa)
  if (con_ct) eta <- eta + fila(V$a_ct, i_ct)
  if (con_np && !con_gp) eta <- eta + V$b_ctx[d, 1] * ctx_post
  if (con_gp) eta <- eta + sweep(ctx_post, 2, V$b_np[d, ], `*`)
  if (con_gp) eta <- eta + sweep(ctx21_post, 2, V$b_gp[d, ], `*`)
  if (con_np24) eta <- eta + outer(lpj_post, V$b_lp[d, ])
  dd <- matrix(V$b_dud[d, ], P, J, byrow = TRUE) + fila(V$a_dud_edad, i_edad) +
    fila(V$a_dud_rec, i_rec)
  p_s <- softmax_filas(eta)
  p_d <- softmax_filas(eta + dd)

  # participación: casa media (a_casa_t suma 0), sin calibrar
  eta_t <- dp[d, "alpha_t"] + mujer * dp[d, "b_mujer_t"] +
    dp[d, paste0("a_mes_t[", mes_post, "]")] +
    col_t("a_edad_t", i_edad)[d, ] + col_t("a_edu_t", i_edu)[d, ] +
    col_t("a_rec_t", i_rec)[d, ] + col_t("a_ccaa_t", i_ccaa)[d, ] +
    col_t("a_prov_t", i_prov)[d, ]
  eta_t <- as.numeric(eta_t)
  pi <- plogis(eta_t)
  seguros_pct[d] <- sum(N * pi) / sum(N)
  m <- plogis(eta_t + c_mezcla)
  p_mix <- m * p_s + (1 - m) * p_d

  w_d_e <- matrix(0, P, ne)
  pcal_e <- matrix(0, P, ne)
  for (e in seq_len(ne)) {
    dl <- uniroot(function(x) sum(N * plogis(eta_t + x)) / sum(N) - escenarios[e],
                  c(-10, 10), tol = 1e-10)$root
    if (e == i_base) dif_delta[d] <- dl - dp[d, "delta"]
    pcal <- plogis(eta_t + dl)
    w_s <- N * pmin(pi, pcal)
    w_d <- N * pmax(pcal - pi, 0)
    w_d_e[, e] <- w_d
    pcal_e[, e] <- pcal
    votos["seg", e, d, , ] <- crossprod(A, w_s * p_s + w_d * p_d)
    votos["celda", e, d, , ] <- crossprod(A, N * pcal * p_mix)
  }
  ent_s <- colSums((w_d_e[, ne] - w_d_e[, i_base]) * p_d)
  ent_c <- colSums(N * (pcal_e[, ne] - pcal_e[, i_base]) * p_mix)
  entrantes["seg", d, ] <- ent_s / sum(ent_s)
  entrantes["celda", d, ] <- ent_c / sum(ent_c)
  if (d %% 100 == 0) cat("draw", d, "de", nd, "-", format(Sys.time(), "%H:%M:%S"), "\n")
}
cat("minutos en votos:", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "\n")
cat("% seguros en la población (mediana):", round(100 * median(seguros_pct), 1), "\n")
# comprobación: el delta del escenario base es el de mrp_part.stan
cat("|delta base - delta de Stan| máx:", signif(max(abs(dif_delta)), 3), "\n")
# Era < 1e-4. Desde el 14 nov 2026 las N vienen de la tabla con la semilla
# de la comunidad (02_poblacion_raking.R), y el delta de Stan se
# calibró con la tabla anterior: difieren en ~1,4e-3 (logit; ~0,03 puntos de
# participación). Volver a 1e-4 cuando se reajuste el modelo con la tabla
# nueva (fase 2).
# Con semilla_mn la participación se ajustó con su tabla: vuelve a 1e-4.
# Con IMPUTA_1820 la participación de los 18-20 es la de 21-24: el delta cambia a propósito
# Con DONANTE_1820 distinto de 21-24 la tabla de los 18-20 cambia y el delta también, a propósito
if (!imputa_1820 && !(con_lr && donante_1820 != "2124")) stopifnot(max(abs(dif_delta)) < if (es_mn) 1e-4 else 5e-3)

# ---- 6. D'Hondt -----------------------------------------------------------------

dhondt <- function(v, escanos) {
  r <- setNames(numeric(length(v)), names(v))
  for (i in seq_len(escanos)) {
    k <- which.max(v / (r + 1))
    r[k] <- r[k] + 1
  }
  r
}
umbral <- 0.03
partidos_dh <- setdiff(voto_lv, c("OTROS", "BLANCO"))
# 29-N (16 nov 2026): en Navarra, UPN y PP van juntos. Con VARIANTE=semilla_mn_np
# sus votos se suman (en PP) antes del D'Hondt y la coalición cuenta en la derecha.
# Lo publicado (sin variante) sigue con los dos por separado hasta revisarlo.
navarra_junta <- variante %in% c("semilla_mn_np", "semilla_mn_gp", "semilla_mn_lr", "semilla_mn_lr_np24", "semilla_mn_lr_c24")
i_nav <- which(as.integer(prov_ref$codigo_provincia) == 31)
stopifnot(length(i_nav) == 1, "UPN" %in% partidos_dh)
totales <- array(0L, c(length(metodos), ne, nd, length(partidos_dh)),
                 list(metodo = metodos, escenario = NULL, draw = NULL, partido = partidos_dh))
for (k in seq_along(metodos)) {
  for (e in seq_len(ne)) {
    for (d in seq_len(nd)) {
      for (i in seq_len(nrow(prov_ref))) {
        v <- votos[k, e, d, i, ]
        if (navarra_junta && i == i_nav) {
          v["PP"] <- v["PP"] + v["UPN"]
          v["UPN"] <- 0
        }
        v <- v / sum(v) # voto válido con blancos
        v[v < umbral] <- 0
        v[c("OTROS", "BLANCO")] <- 0
        totales[k, e, d, ] <- totales[k, e, d, ] + dhondt(v, prov_ref$diputados[i])[partidos_dh]
      }
    }
  }
}
stopifnot(all(apply(totales, 1:3, sum) == 350))
if (navarra_junta) stopifnot(all(totales[, , , "UPN"] == 0))
cat("UPN y PP juntos en Navarra:", navarra_junta, "\n")

# ---- 7. Resúmenes ---------------------------------------------------------------

etq_esc <- paste0(format(round(100 * escenarios, 1), decimal.mark = ","), " %")
izq <- intersect(c("PSOE", "SUMAR", "PODEMOS", "ERC", "JUNTS", "BILDU", "PNV", "BNG",
                   "CCA", "AA"), partidos_dh)
res_voto <- res_esc <- res_may <- list()
for (k in seq_along(metodos)) {
  for (e in seq_len(ne)) {
    nac <- apply(votos[k, e, , , ], c(1, 3), sum)
    nac <- 100 * nac / rowSums(nac)
    res_voto[[length(res_voto) + 1]] <- tibble(
      metodo = metodos[k], participacion = etq_esc[e], partido = voto_lv,
      mediana = apply(nac, 2, median), q05 = apply(nac, 2, quantile, 0.05),
      q95 = apply(nac, 2, quantile, 0.95)
    )
    tt <- totales[k, e, , ]
    res_esc[[length(res_esc) + 1]] <- tibble(
      metodo = metodos[k], participacion = etq_esc[e], partido = partidos_dh,
      media = colMeans(tt), mediana = apply(tt, 2, median),
      q05 = apply(tt, 2, quantile, 0.05), q95 = apply(tt, 2, quantile, 0.95)
    )
    der <- tt[, "PP"] + tt[, "VOX"] + if (navarra_junta) tt[, "UPN"] else 0 # con la coalición, UPN = 0
    res_may[[length(res_may) + 1]] <- tibble(
      metodo = metodos[k], participacion = etq_esc[e], part = escenarios[e],
      pp_vox_media = mean(der), pp_vox_q05 = quantile(der, 0.05),
      pp_vox_q95 = quantile(der, 0.95), p_pp_vox_176 = mean(der >= 176),
      p_investidura_176 = mean(rowSums(tt[, izq, drop = FALSE]) >= 176)
    )
  }
}
res_voto <- bind_rows(res_voto)
res_esc <- bind_rows(res_esc)
res_may <- bind_rows(res_may)
res_ent <- bind_rows(lapply(metodos, function(k) {
  tibble(metodo = k, partido = voto_lv,
         mediana = 100 * apply(entrantes[k, , ], 2, median),
         q05 = 100 * apply(entrantes[k, , ], 2, quantile, 0.05),
         q95 = 100 * apply(entrantes[k, , ], 2, quantile, 0.95))
}))

cat("\n== % voto válido nacional (con blancos), mediana ==\n")
print(res_voto |>
  filter(partido %in% c("PP", "PSOE", "VOX", "SUMAR", "PODEMOS", "BLANCO")) |>
  select(metodo, participacion, partido, mediana) |>
  mutate(mediana = round(mediana, 1)) |>
  pivot_wider(names_from = partido, values_from = mediana) |>
  as.data.frame(), row.names = FALSE)
cat("\n== escaños de PP + VOX y mayorías ==\n")
print(res_may |> mutate(across(where(is.numeric), \(x) round(x, 3))) |> as.data.frame(),
      row.names = FALSE)
cat("\n== a quién votan los que entran entre", etq_esc[i_base], "y", etq_esc[ne],
    "(%, mediana) ==\n")
print(res_ent |> select(metodo, partido, mediana) |> mutate(mediana = round(mediana, 1)) |>
  pivot_wider(names_from = metodo, values_from = mediana) |> as.data.frame(), row.names = FALSE)

write_csv(res_voto, file.path(dir_salida, "escenarios_voto.csv"))
write_csv(res_esc, file.path(dir_salida, "escenarios_escanos.csv"))
write_csv(res_may, file.path(dir_salida, "escenarios_mayorias.csv"))
write_csv(res_ent, file.path(dir_salida, "escenarios_entrantes.csv"))
saveRDS(list(votos = votos, totales = totales, entrantes = entrantes,
             escenarios = escenarios, prov_ref = prov_ref),
        file.path(dir_salida, "escenarios.rds"))

gg <- ggplot(res_may, aes(100 * part, pp_vox_media, ymin = pp_vox_q05, ymax = pp_vox_q95,
                          colour = metodo)) +
  geom_hline(yintercept = 176, linetype = 2, colour = "grey50") +
  geom_pointrange(position = position_dodge(width = 0.8)) +
  geom_line(position = position_dodge(width = 0.8)) +
  scale_colour_manual(
    values = c(celda = "#7f7f7f", seg = "#1f77b4"),
    labels = c(celda = "los que entran votan como la media de su celda",
               seg = "los que entran votan como los dudosos de su celda")
  ) +
  labs(x = "Participación (% de residentes)", y = "Escaños de PP + VOX (media e IC90)",
       colour = NULL) +
  theme_minimal() +
  theme(legend.position = "bottom", legend.direction = "vertical")
ggsave(file.path(dir_salida, "escenarios_part.png"), gg, width = 7, height = 5, dpi = 150)
cat("\nSalidas en", dir_salida, "\n")
