# La posterior por celda, en formato ordenado, para enseñar a usarla.
#
# Guarda dos tablas que se unen por `celda`:
#   tabla_post.rds:        la tabla de postestratificación. Una fila por celda
#                          (provincia x sexo x edad x estudios x recuerdo del
#                          23-J) con N, las personas de 18 y más de la celda.
#   posterior_celdas_80.rds: la posterior. Una fila por draw y celda con
#                          part:  probabilidad de votar (calibrada al 80 %);
#                          PP, PSOE, ..., BLANCO: reparto del voto entre los
#                          que votan en esa celda (suman 1).
#
# Con eso, los votos de una celda a un partido son N * part * p_partido, y
# cualquier pregunta es sumar celdas.
#
# Mismo cálculo que 12_escenarios_voto_seg.R y 17_votos_grupos.R (método seg,
# escenario de participación del 80 %, casa media, octubre de 2026). Los mismos
# 1.000 draws que 12_escenarios_voto_seg.R (el draw d de aquí es el d de
# escenarios.rds).
# Aquí el reparto del voto de la celda ya mezcla seguros y dudosos:
#   p = (min(pi, pi_cal) * p_seg + max(pi_cal - pi, 0) * p_dud) / pi_cal
#
# Entradas: las de 12. Salidas en completo/datos/ (~1 min).
#
#   Rscript 2026/11/mrp-multiencuesta/completo/21_posterior_celdas.R

suppressPackageStartupMessages({
  library(dplyr)
  library(posterior)
})

dir_proy <- here::here("2026/11/mrp-multiencuesta")
dir_datos <- file.path(dir_proy, "datos")
dir_completo <- file.path(dir_proy, "completo", "datos")
source(file.path(dir_proy, "00_partidos.R")) # territorio
# VARIANTE=semilla_mn (16 nov 2026): entradas, fits y escenarios de la tabla con
# semilla multinivel; escribe tabla_post_semilla_mn.rds y posterior_celdas_XX_semilla_mn.rds
variante <- Sys.getenv("VARIANTE", "")
# VARIANTE=semilla_mn_ct: tabla y participación de semilla_mn, voto del modelo con
# tramo x CCAA; escribe posterior_celdas_XX_semilla_mn_ct.rds (tabla_post_semilla_mn_ct.rds)
# VARIANTE=semilla_mn_lr (17 nov 2026): recuerdo latente de los 18-20 (ver 12)
# VARIANTE=semilla_mn_lr_np24 (17 nov 2026): predictor de los jóvenes para 18-24 y lengua x 18-24 (ver 12)
stopifnot(variante %in% c("", "semilla_mn", "semilla_mn_ct", "semilla_mn_np", "semilla_mn_gp", "semilla_mn_lr",
                          "semilla_mn_lr_np24", "semilla_mn_lr_c24"))
# VARIANTE=semilla_mn_lr_c24 (18 nov 2026): como np24 sin lengua (solo el corte en 24)
con_np24 <- variante == "semilla_mn_lr_np24" # lengua x 18-24
corte24 <- variante %in% c("semilla_mn_lr_np24", "semilla_mn_lr_c24")
# FUENTE=numpyro (18 nov 2026): draws del voto de numpyro/mrp_voto_seg_np.py
# (voto_seg_numpyro_draws_nuts_<variante>.npz) y escenarios de 12 con FUENTE=numpyro;
# salidas con el sufijo _numpyro al final
fuente <- Sys.getenv("FUENTE", "stan")
stopifnot(fuente %in% c("stan", "numpyro"), fuente == "stan" || !variante %in% c("", "semilla_mn_ct"))
con_lr <- variante %in% c("semilla_mn_lr", "semilla_mn_lr_np24", "semilla_mn_lr_c24")
con_ct <- variante == "semilla_mn_ct"
con_gp <- variante %in% c("semilla_mn_gp", "semilla_mn_lr", "semilla_mn_lr_np24", "semilla_mn_lr_c24")
con_np <- variante %in% c("semilla_mn_np", "semilla_mn_gp", "semilla_mn_lr", "semilla_mn_lr_np24", "semilla_mn_lr_c24")
suf <- if (variante == "") "" else paste0("_", variante)
suf_mn <- if (variante == "") "" else "_semilla_mn" # entradas, datos y participación

# ---- 1. Celdas y niveles (como 12 y 17) ---------------------------------------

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
# ABST_PESO=<lambda> (18 nov 2026): sensibilidad al peso de los abstencionistas del 23-J
# en la tabla. Su % entre los de 21 y más pasa a s_muestra + lambda * (s_pob - s_muestra)
# (lambda = 1: lo de siempre; 0,5: la mitad del camino entre muestra y población). Se
# escalan por igual todas las filas con recuerdo ABST (también los 18-20 con recuerdo
# latente ABST) y el resto de recuerdos de cada grupo provincia x sexo x edad x estudios
# se reescala para que el grupo conserve su población. Salida ligera, como con CASA.
abst_peso <- as.numeric(Sys.getenv("ABST_PESO", "1"))
stopifnot(is.finite(abst_peso), abst_peso >= 0, abst_peso <= 1)
if (abst_peso != 1) {
  enc_m <- readRDS(file.path(dir_completo, "encuestas_completo.rds"))
  s_mue <- with(enc_m, mean(rec[!is.na(rec) & rec != "NO_PODIA" & !is.na(voto_sim)] == "ABST"))
  adulto <- if ("rec_real" %in% names(post)) as.character(post$rec_real) != "NO_PODIA" else as.character(post$rec) != "NO_PODIA"
  es_abst <- as.character(post$rec) == "ABST"
  s_pob <- sum(post$N[adulto & es_abst]) / sum(post$N[adulto])
  s_obj <- s_mue + abst_peso * (s_pob - s_mue)
  k <- s_obj / s_pob
  grupo <- interaction(post$prov, post$sexo, post$edad, post$edu, drop = TRUE)
  tot_g <- tapply(post$N, grupo, sum)
  abs_g <- tapply(post$N * es_abst, grupo, sum)
  k_resto <- (tot_g - k * abs_g) / (tot_g - abs_g) # factor para los no ABST de cada grupo
  stopifnot(all(k_resto[is.finite(k_resto)] > 0))
  N_viejo <- post$N
  post$N <- ifelse(es_abst, k * post$N, post$N * ifelse(is.finite(k_resto[grupo]), k_resto[grupo], 1))
  stopifnot(abs(sum(post$N) - sum(N_viejo)) < 1e-6 * sum(N_viejo),
            max(abs(tapply(post$N, grupo, sum) - tot_g)) < 1e-6 * max(tot_g))
  cat(sprintf("ABST_PESO = %.2f: %% ABST (21 y más) muestra %.1f, población %.1f, nuevo %.1f (k = %.3f)\n",
              abst_peso, 100 * s_mue, 100 * s_pob, 100 * sum(post$N[adulto & es_abst]) / sum(post$N[adulto]), k))
}
# DESCARTADA (18 nov 2026): no usar. Mueve el recuerdo de la población fuera del resultado
# real del 23-J (p. ej. VOX 21-24 del 10,4 % al 15,4 %), y el aumento del recuerdo de un
# partido desde 2023 es justo el mal recuerdo que tira hacia el voto actual: la
# sensibilidad lo mete dentro en vez de dejarlo fuera. El mal recuerdo solo se trata en el
# modelo (recuerdo verdadero latente con error de clasificación), con reajuste.
# Se para salvo RECUERDO_3420_FORZAR=1. Descripción original:
# RECUERDO_3420=1 (18 nov 2026): sensibilidad al mal recuerdo. La tabla corrige toda la
# desviación del recuerdo de las encuestas como si fuera selección de quién contesta. Aquí
# solo se corrige la parte que ya había en septiembre de 2023 (postelectoral del CIS 3420,
# completo/59_recuerdo_jovenes_3420.R); lo que la desviación ha crecido desde entonces se
# trata como mal recuerdo y no se corrige. Para cada tramo de edad a y recuerdo r:
#   objetivo[a, r] ∝ encuestas_2026[a, r] / cociente_2023[a, r],
#   cociente_2023[a, r] = 3420[a, r] / tabla[a, r]
# (recuerdos: PSOE, PP, VOX, SUMAR, ABST y RESTO). Las filas de cada recuerdo se escalan
# por objetivo / tabla y cada grupo provincia x sexo x edad x estudios conserva su
# población. Los 18-20 (recuerdo latente, prestado de los 21-24) usan los factores de 21-24.
# Rompe a propósito el cuadre con el 23-J. Salida ligera, como con CASA.
rec_3420 <- Sys.getenv("RECUERDO_3420", "0") == "1"
if (rec_3420 && Sys.getenv("RECUERDO_3420_FORZAR", "0") != "1") stop("RECUERDO_3420 está descartada: ver el comentario en 21_posterior_celdas.R")
if (rec_3420) {
  rj <- readRDS(file.path(dir_completo, "recuerdo_jovenes_3420.rds"))$reparto
  ed_a <- c("21-24", "25-34", "35-44", "45-54", "55-64", "65+")
  ob <- rj |> filter(edad %in% ed_a) |> select(edad, rec, fuente, pct) |>
    tidyr::pivot_wider(names_from = fuente, values_from = pct) |>
    mutate(obj = `encuestas 2026` * `tabla (población)` / `3420 (2023)`) |>
    mutate(obj = 100 * obj / sum(obj), factor = obj / `tabla (población)`, .by = edad)
  stopifnot(nrow(ob) == 6 * 6, !anyNA(ob$factor), all(ob$factor > 0))
  cat("RECUERDO_3420: % de la tabla -> objetivo (21-24 y 65+):\n")
  print(as.data.frame(ob |> filter(edad %in% c("21-24", "65+")) |>
    transmute(edad, rec, tabla = round(`tabla (población)`, 1), objetivo = round(obj, 1), factor = round(factor, 2))), row.names = FALSE)
  rec_g <- ifelse(as.character(post$rec) %in% c("PSOE", "PP", "VOX", "SUMAR", "ABST"), as.character(post$rec), "RESTO")
  ed_g <- ifelse(as.character(post$edad) == "18-20", "21-24", as.character(post$edad))
  fac <- ob$factor[match(paste(ed_g, rec_g), paste(ob$edad, ob$rec))]
  no_podia <- as.character(post$rec) == "NO_PODIA"
  stopifnot(!anyNA(fac[!no_podia]))
  fac[no_podia] <- 1
  grupo <- interaction(post$prov, post$sexo, post$edad, post$edu, drop = TRUE)
  tot_g <- tapply(post$N, grupo, sum)
  n_esc <- post$N * fac
  post$N <- n_esc * (tot_g / tapply(n_esc, grupo, sum))[grupo] # cada grupo conserva su población
  stopifnot(max(abs(tapply(post$N, grupo, sum) - tot_g)) < 1e-6 * max(tot_g))
}
suf_out <- paste0(suf, suf_1820) # escenarios y salidas
suf_fuente <- if (fuente == "numpyro") "_numpyro" else "" # solo en las salidas de este script
lv <- entradas$lv
mes_post <- entradas$mes_post
# uno de los escenarios de 12: 0.65, 0.704 (base), 0.75, 0.80. PART=0.704 para el del 23-J
participacion <- as.numeric(Sys.getenv("PART", "0.80"))
x_voto <- readRDS(file.path(dir_completo, paste0("datos_voto_seg", suf_mn, ".rds")))
for (k in names(lv)) stopifnot(identical(as.character(lv[[k]]), as.character(x_voto$lv[[k]])))
voto_lv <- as.character(x_voto$lv$voto)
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
i_prov <- ix(post$prov, lv$prov)
tramo_de_edad <- c("18-20" = 1L, "21-24" = 1L, "25-34" = 1L, "35-44" = 2L, "45-54" = 2L,
                   "55-64" = 2L, "65+" = 3L)
i_ct <- (i_ccaa - 1L) * 3L + unname(tramo_de_edad[as.character(post$edad)])
stopifnot(!anyNA(i_ct))

# ---- 2. Draws: 1.000 -----------------------------------------------------------

sel_draws <- function(n_tot) round(seq(1, n_tot, length.out = 1000L))
nd <- 1000L

vars_voto <- c("alpha", "b_mujer", "b_dud", "a_casa", "a_mes", "a_edad", "a_edu", "a_rec",
               "a_ccaa", "a_prov", "a_casa_rec", "a_dud_edad", "a_dud_rec")
if (con_ct) vars_voto <- c(vars_voto, "a_ct")
if (con_np && !con_gp) vars_voto <- c(vars_voto, "b_ctx")
if (con_gp) vars_voto <- c(vars_voto, "b_np", "b_gp")
if (con_np24) vars_voto <- c(vars_voto, "b_lp")
if (fuente == "stan") {
  dv <- as_draws_rvars(readRDS(file.path(dir_completo, paste0("fit_voto_seg", suf, ".rds")))$fit$draws(vars_voto))
  g <- function(k) unname(draws_of(dv[[k]]))
} else {
  reticulate::use_virtualenv("~/.virtualenvs/r-mrp-numpyro", required = TRUE)
  np <- reticulate::import("numpy", convert = FALSE)
  z <- np$load(file.path(dir_completo, paste0("voto_seg_numpyro_draws_nuts", suf, ".npz")))
  stopifnot(all(vars_voto %in% reticulate::py_to_r(z$files)))
  stopifnot(identical(as.character(reticulate::py_to_r(z$`__getitem__`("voto_lv"))), voto_lv))
  g <- function(k) reticulate::py_to_r(z$`__getitem__`(k))
}
sel <- sel_draws(dim(g("alpha"))[1])
V <- lapply(vars_voto, function(k) {
  a <- g(k)
  if (length(dim(a)) == 2) a[sel, , drop = FALSE] else a[sel, , , drop = FALSE]
})
names(V) <- vars_voto
n_casa <- dim(V$a_casa)[2]
n_rec <- length(lv$rec)

territorio_mod <- territorio[names(territorio) != "AC"]
log_mask <- sapply(voto_lv, function(p) {
  if (p %in% names(territorio_mod)) ifelse(post$ccaa %in% territorio_mod[[p]], 0, -Inf) else rep(0, P)
})
softmax_filas <- function(e) {
  e <- e - apply(e, 1, max)
  p <- exp(e)
  p / rowSums(p)
}

ap <- readRDS(file.path(dir_datos, paste0("fit_separado_nuts_part", suf_mn, if (con_lr) "_lr", ".rds")))$fit
dp <- as_draws_matrix(ap$draws(c("alpha_t", "b_mujer_t", "a_mes_t", "a_edad_t",
                                 "a_edu_t", "a_rec_t", "a_ccaa_t", "a_prov_t")))
dp <- dp[sel_draws(nrow(dp)), ]
dp <- matrix(as.numeric(dp), nrow(dp), dimnames = list(NULL, colnames(dp)))
col_t <- function(v, i) unname(dp[, paste0(v, "[", i, "]"), drop = FALSE])

# ---- 3. Participación y reparto del voto por celda y draw ----------------------
# Bucle sobre draws como en 17: la calibración de la participación (uniroot)
# es una ecuación distinta en cada draw.

part <- matrix(0, nd, P)
reparto <- array(0, c(nd, P, J), list(NULL, NULL, voto_lv))

# CASA=<nombre> (18 nov 2026): en vez de la casa media, el efecto de esa casa (a_casa +
# a_casa_rec). Para comparar el MRP de cada casa con lo que publica. Con CASA no se guarda
# la posterior por celda (865 MB): solo el voto nacional por draw en
# completo/datos/voto_nacional_casa_<casa><sufijos>.rds
# Varias casas separadas por comas = media de esas casas (p. ej. sin 40dB).
# CASA_COMPLETO=1: guarda la posterior por celda entera (sufijo _casa_<etiqueta>), para mapas.
casa_sel <- Sys.getenv("CASA", "")
casa_completo <- Sys.getenv("CASA_COMPLETO", "0") == "1"
casas_v <- if (casa_sel == "") character(0) else trimws(strsplit(casa_sel, ",")[[1]])
casas_h <- if (casa_sel == "") seq_len(n_casa) else match(casas_v, lv$casa)
stopifnot(!anyNA(casas_h), length(lv$casa) == n_casa)
casa_tag <- if (casa_sel == "") "" else if (setequal(casas_v, setdiff(lv$casa, "40dB"))) "sin40dB" else gsub(" ", "_", paste(casas_v, collapse = "+"))
if (casa_sel != "") cat("casa:", casa_sel, "(índice", casas_h, ")\n")
for (d in seq_len(nd)) {
  casa_media <- Reduce(`+`, lapply(casas_h, function(h) {
    matrix(V$a_casa[d, h, ], n_rec, J, byrow = TRUE) +
      V$a_casa_rec[d, (h - 1) * n_rec + seq_len(n_rec), ]
  })) / length(casas_h)
  fila <- function(a, i) a[d, i, , drop = TRUE]
  eta <- matrix(V$alpha[d, ], P, J, byrow = TRUE) +
    outer(mujer, V$b_mujer[d, ]) +
    matrix(V$a_mes[d, mes_post, ], P, J, byrow = TRUE) +
    fila(V$a_edad, i_edad) + fila(V$a_edu, i_edu) + fila(V$a_rec, i_rec) +
    fila(V$a_ccaa, i_ccaa) + fila(V$a_prov, i_prov) + casa_media[i_rec, ] + log_mask
  if (con_ct) eta <- eta + fila(V$a_ct, i_ct)
  if (con_np && !con_gp) eta <- eta + V$b_ctx[d, 1] * ctx_post
  if (con_gp) eta <- eta + sweep(ctx_post, 2, V$b_np[d, ], `*`)
  if (con_gp) eta <- eta + sweep(ctx21_post, 2, V$b_gp[d, ], `*`)
  if (con_np24) eta <- eta + outer(lpj_post, V$b_lp[d, ])
  dd <- matrix(V$b_dud[d, ], P, J, byrow = TRUE) + fila(V$a_dud_edad, i_edad) +
    fila(V$a_dud_rec, i_rec)
  p_s <- softmax_filas(eta)
  p_d <- softmax_filas(eta + dd)

  eta_t <- as.numeric(dp[d, "alpha_t"] + mujer * dp[d, "b_mujer_t"] +
    dp[d, paste0("a_mes_t[", mes_post, "]")] +
    col_t("a_edad_t", i_edad)[d, ] + col_t("a_edu_t", i_edu)[d, ] +
    col_t("a_rec_t", i_rec)[d, ] + col_t("a_ccaa_t", i_ccaa)[d, ] +
    col_t("a_prov_t", i_prov)[d, ])
  pi <- plogis(eta_t)
  dl <- uniroot(function(x) sum(N * plogis(eta_t + x)) / sum(N) - participacion,
                c(-10, 10), tol = 1e-10)$root
  pcal <- plogis(eta_t + dl)

  part[d, ] <- pcal
  reparto[d, , ] <- (pmin(pi, pcal) * p_s + pmax(pcal - pi, 0) * p_d) / pcal
}

# ---- 4. Tablas ordenadas -------------------------------------------------------

prov_ref <- readRDS(file.path(dir_completo, "votos_grupos.rds"))$prov_ref

tabla_post <- post |>
  as_tibble() |>
  mutate(celda = row_number(), cod = as.integer(as.character(prov))) |>
  left_join(prov_ref |> transmute(cod = as.integer(codigo_provincia), provincia,
                                  escanos = diputados), by = "cod") |>
  transmute(
    celda, cod, provincia, ccaa = as.character(ccaa), escanos,
    sexo = factor(sexo, c("H", "M"), c("Hombres", "Mujeres")),
    edad = factor(edad, c("18-20", "21-24", "25-34", "35-44", "45-54", "55-64", "65+")),
    edu = factor(edu, c("baja", "media", "alta")),
    rec = factor(rec, lv$rec),
    N
  )
if (imputa_1820 || con_lr) { # en la tabla, la edad y el recuerdo reales; el del modelo, aparte
  tabla_post <- tabla_post |>
    mutate(rec_modelo = rec,
           edad = factor(as.character(post$edad_real), levels(edad)),
           rec = factor(as.character(post$rec_real), lv$rec),
           edu = factor(as.character(post$edu_real), levels(edu)))
}
stopifnot(!anyNA(tabla_post))

posterior_celdas <- tibble(
  draw = rep(seq_len(nd), times = P), # draw varía más rápido, como en part y reparto
  celda = rep(seq_len(P), each = nd),
  part = as.vector(part)
) |>
  bind_cols(as_tibble(matrix(reparto, nd * P, J, dimnames = list(NULL, voto_lv))))

# comprobación 1: el reparto suma 1 en cada celda
stopifnot(max(abs(rowSums(posterior_celdas[voto_lv]) - 1)) < 1e-10)

if ((casa_sel != "" && !casa_completo) || abst_peso != 1 || rec_3420) { # solo el voto nacional y provincial por draw (voto válido con blancos)
  nacional <- posterior_celdas |>
    left_join(tabla_post |> select(celda, N), by = "celda") |>
    summarise(across(all_of(voto_lv), \(p) sum(N * part * p)), .by = draw) |>
    mutate(across(all_of(voto_lv), \(v) 100 * v / rowSums(pick(all_of(voto_lv)))))
  stopifnot(nrow(nacional) == nd, max(abs(rowSums(nacional[voto_lv]) - 100)) < 1e-9)
  f_cas <- paste0("voto_nacional", if (casa_sel != "") paste0("_casa_", casa_tag),
                  if (abst_peso != 1) paste0("_abst", abst_peso), if (rec_3420) "_rec3420", sprintf("_%02d", round(100 * participacion)),
                  suf_out, suf_fuente, ".rds")
  # votos por provincia y draw (para el D'Hondt de cada casa)
  provincial <- posterior_celdas |>
    left_join(tabla_post |> select(celda, cod, N), by = "celda") |>
    summarise(across(all_of(voto_lv), \(p) sum(N * part * p)), .by = c(draw, cod))
  stopifnot(nrow(provincial) == nd * 52)
  # voto por edad en España (para ver el efecto en los jóvenes)
  por_edad <- posterior_celdas |>
    left_join(tabla_post |> select(celda, edad, N), by = "celda") |>
    summarise(across(all_of(voto_lv), \(p) sum(N * part * p)), votantes = sum(N * part), N = sum(N), .by = c(draw, edad))
  saveRDS(list(nacional = nacional, provincial = provincial, por_edad = por_edad), file.path(dir_completo, f_cas))
  cat("guardado:", f_cas, "\n")
  print(round(colMeans(nacional[c("PP", "PSOE", "VOX", "SUMAR")]), 1))
  quit(save = "no")
}
if (casa_completo) { # posterior completa con esas casas; no se compara con escenarios.rds (es casa media)
  suf_fuente <- paste0(suf_fuente, "_casa_", casa_tag)
  f_tabla <- paste0("tabla_post", suf_out, suf_fuente, ".rds")
  saveRDS(tabla_post, file.path(dir_completo, f_tabla))
  fichero <- sprintf("posterior_celdas_%02d%s%s.rds", round(100 * participacion), suf_out, suf_fuente)
  saveRDS(posterior_celdas, file.path(dir_completo, fichero))
  cat("guardado:", f_tabla, "y", fichero, "\n")
  quit(save = "no")
}
# comprobación 2: los votos por provincia y partido son los de escenarios.rds
# (método seg, mismo escenario) en los 1.000 draws
esc <- readRDS(file.path(dir_completo, paste0(if (fuente == "numpyro") "escenarios_seg_numpyro" else "escenarios_seg", suf_out),
                         "escenarios.rds"))
i_esc <- which(abs(esc$escenarios - participacion) < 1e-9)
stopifnot(length(i_esc) == 1)
mio <- posterior_celdas |>
  left_join(tabla_post |> select(celda, cod, N), by = "celda") |>
  summarise(across(all_of(voto_lv), \(p) sum(N * part * p)), .by = c(draw, cod)) |>
  arrange(cod, draw)
ref <- esc$votos["seg", i_esc, , , ] # draw x provincia x partido
stopifnot(identical(as.integer(esc$prov_ref$codigo_provincia), sort(unique(mio$cod))))
ref <- matrix(ref, ncol = J) # filas: draw rápido, luego provincia
dif <- max(abs(as.matrix(mio[voto_lv]) - ref) / pmax(ref, 1)) # ref = 0 fuera de territorio
cat("diferencia relativa máx con escenarios.rds:", signif(dif, 3), "\n")
stopifnot(dif < 1e-8)

f_tabla <- paste0("tabla_post", suf_out, suf_fuente, ".rds")
saveRDS(tabla_post, file.path(dir_completo, f_tabla))
fichero <- sprintf("posterior_celdas_%02d%s%s.rds", round(100 * participacion), suf_out, suf_fuente)
saveRDS(posterior_celdas, file.path(dir_completo, fichero))
cat("guardado:", f_tabla, "(", nrow(tabla_post), "celdas ) y", fichero, "(",
    nrow(posterior_celdas), "filas )\n")
