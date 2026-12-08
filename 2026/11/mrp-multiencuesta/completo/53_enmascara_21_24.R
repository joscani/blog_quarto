# Enmascaramiento aproximado de los 21-24 con el ajuste semilla_mn_lr (17 nov 2026).
#
# Pregunta: si a los entrevistados de 21-24 les quitásemos el recuerdo y lo
# sustituyésemos por la mezcla que se usa con los 18-20 (pi de su provincia y
# sexo, reponderado por theta), ¿cuánto empeora la predicción de lo que dicen?
#   - "real":   p = softmax(eta con su recuerdo)
#   - "mezcla": p = sum_r pi[prov, sexo, r] * softmax(eta con el recuerdo r)
# Ambas con el mismo ajuste (sin reajustar: es aproximado, los 21-24 sí
# informaron a_rec con su recuerdo real). El resto de eta es el del modelo:
# edad 21-24, b_gp * ctx21, provincia, casa, mes, seguro / dudoso.
# Filas: 21-24 con provincia y seg conocidos (fila1). Las encuestas sin AA:
# AA fuera y se renormaliza, como multinomial_cond.
# Media de la posterior predictiva sobre 200 draws.
#
#   Rscript 2026/11/mrp-multiencuesta/completo/53_enmascara_21_24.R

pdf(NULL)
suppressPackageStartupMessages({
  library(posterior)
  library(dplyr)
})
options(width = 150)
dir_proy <- here::here("2026/11/mrp-multiencuesta")
dir_completo <- file.path(dir_proy, "completo", "datos")
source(file.path(dir_proy, "completo", "contexto_18_20.R"))
source(file.path(dir_proy, "completo", "imputa_rec_18_20.R"))

# ---- 1. Datos, como en 11 con VARIANTE=semilla_mn_lr ---------------------------
x <- readRDS(file.path(dir_completo, "datos_voto_seg_semilla_mn.rds"))
dat <- x$datos
lv <- x$lv
J <- dat$J
n_rec <- dat$n_rec
voto_lv <- as.character(lv$voto)
rec_lv <- as.character(lv$rec)
prov_lv <- as.character(lv$prov)
stopifnot(length(voto_lv) == J, length(rec_lv) == n_rec)

prov_i <- rep(NA_integer_, dat$N)
prov_i[dat$fila1] <- dat$prov1
seg_i <- rep(NA_integer_, dat$N)
seg_i[dat$fila1] <- dat$seg1
edad_i <- as.character(lv$edad)[dat$edad]
np_i <- as.integer(edad_i == "18-20")
ctx21 <- contexto_18_20(prov_lv[prov_i], as.character(lv$ccaa)[dat$ccaa], 1L - np_i, voto_lv,
                        file.path(dir_proy, "datos"))

post_mn <- readRDS(file.path(dir_completo, "entradas_escenarios_semilla_mn.rds"))$post
pi_pob <- pi_rec_21_24(post_mn, prov_lv, rec_lv)
enc <- readRDS(file.path(dir_completo, "encuestas_completo.rds"))
rec_m <- enc$rec[enc$edad == "21-24" & !is.na(enc$rec) & !is.na(enc$voto_sim)]
theta <- theta_muestra(rec_m, post_mn, rec_lv)
pi_rec <- pi_ajuste(pi_pob, theta) # fila (prov - 1) * 2 + sexo

S <- which(edad_i == "21-24" & !is.na(prov_i))
stopifnot(length(S) > 0, !anyNA(seg_i[S]))
y <- dat$y[S, , drop = FALSE]
n_S <- rowSums(y)
cat("filas de 21-24 con provincia y seg:", length(S), " entrevistas:", sum(n_S),
    " (de", sum(dat$y[edad_i == "21-24", ]), "de 21-24 en total)\n")

# ---- 2. Draws ----------------------------------------------------------------
fit <- readRDS(file.path(dir_completo, "fit_voto_seg_semilla_mn_lr.rds"))$fit
vars <- c("alpha", "b_mujer", "a_casa", "a_mes", "a_edad", "a_edu", "a_rec", "a_ccaa", "a_prov",
          "a_casa_rec", "b_gp", "b_dud", "a_dud_edad", "a_dud_rec")
dv <- as_draws_rvars(fit$draws(vars))
set.seed(2026)
nd_tot <- ndraws(dv)
id <- sort(sample(nd_tot, 200))
A <- lapply(dv, \(v) { # vectores: [draw, J]; matrices: [draw, filas, J]
  a <- draws_of(v)
  if (length(dim(a)) == 2) a[id, , drop = FALSE] else a[id, , , drop = FALSE]
})
nd <- length(id)
fila <- function(nombre, idx) A[[nombre]][, idx, , drop = FALSE] # [draw, filas S, J]
vec <- function(nombre) array(A[[nombre]], c(nd, 1, J))[, rep(1, length(S)), , drop = FALSE]
stopifnot(identical(dim(A$a_rec), c(nd, n_rec, J)), identical(dim(A$alpha), c(nd, J)))

# ---- 3. eta sin recuerdo y la parte del recuerdo ------------------------------
rep_d <- function(m) aperm(array(m, c(length(S), J, nd)), c(3, 1, 2)) # matriz S x J -> [draw, S, J]
dud <- as.numeric(seg_i[S] == 1) # 1 = dudoso
mu <- dat$mujer[S]
eta0 <- vec("alpha") + sweep(vec("b_mujer"), 2, mu, "*") +
  fila("a_casa", dat$casa[S]) + fila("a_mes", dat$mes[S]) + fila("a_edad", dat$edad[S]) +
  fila("a_edu", dat$edu[S]) + fila("a_ccaa", dat$ccaa[S]) + fila("a_prov", prov_i[S]) +
  rep_d(dat$off[S, ]) + rep_d(ctx21[S, ]) * vec("b_gp") +
  sweep(vec("b_dud") + fila("a_dud_edad", dat$edad[S]), 2, dud, "*")
sin_aa <- dat$sin_aa[S] == 1
softmax_d <- function(e) { # e: [draw, S, (r,) J]; AA fuera donde la encuesta no la ofrecía
  k <- seq_len(length(dim(e)) - 1) # todas menos la de partido
  e <- e - array(apply(e, k, max), dim(e))
  p <- exp(e)
  if (length(dim(e)) == 3) p[, sin_aa, dat$j_aa] <- 0 else p[, sin_aa, , dat$j_aa] <- 0
  p / array(apply(p, k, sum), dim(p))
}

# real: su recuerdo
p_real <- softmax_d(eta0 + fila("a_rec", dat$rec[S]) + fila("a_casa_rec", (dat$casa[S] - 1) * n_rec + dat$rec[S]) +
                      sweep(fila("a_dud_rec", dat$rec[S]), 2, dud, "*"))
# mezcla: pesos pi de su provincia y sexo
w <- pi_rec[(prov_i[S] - 1) * 2 + ifelse(mu > 0.5, 2, 1), , drop = FALSE] # S x n_rec
stopifnot(max(abs(rowSums(w) - 1)) < 1e-12)
# sin bucles: array [draw, S, r, J] con todos los recuerdos a la vez
nS <- length(S)
i_r <- rep(seq_len(n_rec), each = nS) # orden (S rápido, luego r)
i_s <- rep(seq_len(nS), times = n_rec)
a4 <- function(m) array(m, c(nd, nS, n_rec, J)) # [draw, S*r, J] -> [draw, S, r, J]
parte4 <- a4(A$a_rec[, i_r, , drop = FALSE]) +
  a4(A$a_casa_rec[, (dat$casa[S][i_s] - 1) * n_rec + i_r, , drop = FALSE]) +
  sweep(a4(A$a_dud_rec[, i_r, , drop = FALSE]), 2, dud, "*")
eta4 <- aperm(array(aperm(eta0, c(1, 2, 3)), c(nd, nS, J, n_rec)), c(1, 2, 4, 3)) + parte4
w4 <- aperm(array(w, c(nS, n_rec, nd, J)), c(3, 1, 2, 4)) # pesos [draw, S, r, J]
p_mez <- apply(softmax_d(eta4) * w4, c(1, 2, 4), sum)
rm(eta4, parte4, w4)
stopifnot(max(abs(apply(p_real, 1:2, sum) - 1)) < 1e-10, max(abs(apply(p_mez, 1:2, sum) - 1)) < 1e-10)

pb_real <- apply(p_real, 2:3, mean) # S x J, media de la posterior predictiva
pb_mez <- apply(p_mez, 2:3, mean)

# ---- 4. Resultados -----------------------------------------------------------
# 4.1 log score por entrevista (sum y log p / entrevistas)
# solo celdas con y > 0 (con AA fuera, p = 0 y y = 0: 0 * log 0 daría NaN)
lsc <- function(p) sum(y[y > 0] * log(p[y > 0])) / sum(n_S)
ls <- c(real = lsc(pb_real), mezcla = lsc(pb_mez))
stopifnot(all(is.finite(ls)))
cat("\n== log score medio por entrevista (nats), 21-24 ==\n"); print(round(ls, 3))
cat("pérdida por entrevista al quitar el recuerdo (real - mezcla):", round(ls[["real"]] - ls[["mezcla"]], 3), "nats\n")

# 4.2 % por grupo de comunidades: bruto (lo que dicen) frente a real y mezcla
ccaa_S <- as.character(lv$ccaa)[dat$ccaa[S]]
grupo <- case_when(ccaa_S %in% c("País Vasco", "Navarra") ~ "PV + Navarra",
                   ccaa_S == "Cataluña" ~ "Cataluña", ccaa_S == "Galicia" ~ "Galicia",
                   ccaa_S == "Andalucía" ~ "Andalucía", ccaa_S == "Madrid" ~ "Madrid",
                   TRUE ~ "Resto")
stopifnot(all(c("País Vasco", "Navarra", "Cataluña", "Galicia", "Andalucía", "Madrid") %in% lv$ccaa))
resumen <- function(g) {
  k <- if (g == "España") rep(TRUE, length(S)) else grupo == g
  tibble(grupo = g, partido = voto_lv, n = sum(n_S[k]),
         bruto = 100 * colSums(y[k, , drop = FALSE]) / sum(n_S[k]),
         real = 100 * colSums(pb_real[k, , drop = FALSE] * n_S[k]) / sum(n_S[k]),
         mezcla = 100 * colSums(pb_mez[k, , drop = FALSE] * n_S[k]) / sum(n_S[k]))
}
tab <- bind_rows(lapply(c("España", "PV + Navarra", "Cataluña", "Galicia", "Andalucía", "Madrid", "Resto"), resumen))
stopifnot(all(abs(summarise(tab, s = sum(bruto), .by = grupo)$s - 100) < 1e-8),
          all(abs(summarise(tab, s = sum(mezcla), .by = grupo)$s - 100) < 1e-8))
mostrar <- c("PP", "PSOE", "VOX", "SUMAR", "PODEMOS", "ERC", "JUNTS", "BILDU", "PNV", "BNG")
stopifnot(all(mostrar %in% voto_lv))
cat("\n== % de voto + simpatía de los 21-24 entrevistados: bruto, con su recuerdo y con la mezcla ==\n")
tab |> filter(partido %in% mostrar, bruto + real > 1) |>
  mutate(across(bruto:mezcla, \(v) round(v, 1))) |> as.data.frame() |> print(row.names = FALSE)

# 4.3 error medio absoluto frente al bruto, por grupo (puntos, partidos de la tabla)
cat("\n== |modelo - bruto| medio (puntos), partidos mostrados ==\n")
tab |> filter(partido %in% mostrar) |>
  summarise(n = first(n), real = mean(abs(real - bruto)), mezcla = mean(abs(mezcla - bruto)), .by = grupo) |>
  mutate(across(real:mezcla, \(v) round(v, 2))) |> as.data.frame() |> print(row.names = FALSE)

saveRDS(list(log_score = ls, tabla = tab, theta = theta),
        file.path(dir_completo, "enmascara_21_24_semilla_mn_lr.rds"))
cat("\nguardado: completo/datos/enmascara_21_24_semilla_mn_lr.rds\n")
