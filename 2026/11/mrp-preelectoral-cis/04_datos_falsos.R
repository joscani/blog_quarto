# Datos falsos con el tamaño y el diseño del 3584, para medir el tiempo de
# ajuste y comprobar que la cadena completa recupera lo que se le ha metido.
#
# Cadena verdadera (valores realistas, sacados de los ajustes con el 3582):
#   1. tramo t ~ P(t | q): medias de draws_ideologia_3582_prueba.npz
#      (09_ideologia.R); da la tabla ampliada verdadera N(q, t).
#   2. P2 = 10 ~ Bernoulli(pi(q, t)): participacion_3582_ideol.rds
#      (10_participacion.R). Para todos los entrevistados.
#   3. da candidatura ~ Bernoulli(0,855), al azar (parte del 3582). Así, entre
#      quienes dan candidatura, P(seguro | q, t) = pi(q, t).
#   4. voto ~ categórica(p_seguro o p_dudoso de su celda y tramo): medias de
#      draws_3582_ideol_prueba.npz, con el intercepto recalibrado para que el
#      voto + simpatía nacional de la población sea la P5a del avance (con el
#      3582, FA, Compromís, UPC, etc. salen a 0 por las etiquetas antiguas).
#
# Muestra: entrevistas por provincia = muestra realizada del 3584 (Tabla
# ponderaciones, 45.074); dentro de la provincia, celdas (q, t) de Poisson
# proporcionales a N(q, t).
#
# Verdad por provincia (método "celda" del post III, participación 70,4 %):
#   votos = N(q, t) * pi_cal(q, t) * [pi * p_seguro + (1 - pi) * p_dudoso],
#   pi_cal = plogis(logit(pi) + delta), delta tal que la participación sea 70,4 %.
#
# Salidas:
#   datos/falsos_3584.rds   una fila por entrevista (formato de lee_3584)
#   datos/falsos_verdad.rds parámetros y voto verdadero por provincia
#
#   Rscript 2026/11/mrp-preelectoral-cis/04_datos_falsos.R

library(dplyr)
library(readxl)
source("2026/11/mrp-preelectoral-cis/00_partidos.R")
source("2026/11/mrp-preelectoral-cis/funciones_mrp.R")
reticulate::use_virtualenv("~/.virtualenvs/r-mrp-numpyro", required = TRUE)

dir_datos <- "2026/11/mrp-preelectoral-cis/datos"
set.seed(2029)
p_partido <- 0.855
participacion <- 0.704
ideol_lv <- c("izq", "centro", "der")

lv <- readRDS(file.path(dir_datos, "celdas_3582_ideol.rds"))$lv
par <- medias_draws(lee_draws(file.path(dir_datos, "draws_3582_ideol_prueba.npz")))
par_ideol <- medias_draws(lee_draws(file.path(dir_datos, "draws_ideologia_3582_prueba.npz")))
part <- readRDS(file.path(dir_datos, "participacion_3582_ideol.rds")) # celdas (q, t) y pi

# ---------------------------------------------------------------------------
# 1. Población verdadera: tabla x tramo
# ---------------------------------------------------------------------------
tabla <- readRDS("2026/11/mrp-multiencuesta/datos/tabla_post_prov.rds")
pob0 <- as.data.frame.table(tabla, responseName = "N", stringsAsFactors = FALSE) |>
  filter(N > 1e-6) |>
  mutate(prov = as.integer(prov))
lv_ideol <- lv
lv_ideol$voto <- ideol_lv
p_t <- prob_celdas(par_ideol, indices_celdas(pob0, lv_ideol), matrix(0, nrow(pob0), 3))$seguro
pob <- pob0[rep(seq_len(nrow(pob0)), times = 3), ] |>
  mutate(ideol3 = factor(rep(ideol_lv, each = nrow(pob0)), levels = ideol_lv), N = N * as.vector(p_t)) |>
  left_join(part |> select(prov, sexo, edad, edu, rec, ideol3, pi), by = c("prov", "sexo", "edad", "edu", "rec", "ideol3"))
stopifnot(!anyNA(pob$pi))
cat("celdas (q, t):", nrow(pob), sprintf("  ideología: %s\n",
    paste(round(100 * tapply(pob$N, pob$ideol3, sum) / sum(pob$N), 1), collapse = " / ")))

i <- indices_celdas(pob, lv)
m <- mascara_29n()
off <- ifelse(m[pob$prov, ] == 1, 0, -20)

# ---------------------------------------------------------------------------
# 2. Recalibrar alpha al voto + simpatía del avance (P5a nacional, población)
# ---------------------------------------------------------------------------
avance <- readRDS(file.path(dir_datos, "avance_3584.rds"))
objetivo <- avance |>
  filter(hoja == "Nacional", pregunta == "5a") |>
  mutate(partido = recod_3584(categoria)) |>
  filter(!is.na(partido)) |>
  group_by(partido) |>
  summarise(pct = sum(pct)) |>
  mutate(p = pct / sum(pct))
objetivo <- setNames(objetivo$p, objetivo$partido)[partidos_29n]
stopifnot(!anyNA(objetivo))

voto_pob <- function(par) {
  pr <- prob_celdas(par, i, off)
  colSums(pob$N * (pob$pi * pr$seguro + (1 - pob$pi) * pr$dudoso)) / sum(pob$N)
}
for (k in 1:30) {
  par$alpha <- par$alpha + log(objetivo / voto_pob(par))
  par$alpha <- par$alpha - mean(par$alpha)
}
stopifnot(max(abs(voto_pob(par) - objetivo)) < 1e-4)
cat("alpha recalibrado: voto + simpatía de la población = P5a del avance\n")

# ---------------------------------------------------------------------------
# 3. Muestra
# ---------------------------------------------------------------------------
hoja <- as.data.frame(read_excel("descargas/preelectoral_cis/3584-multi_A.xlsx",
  sheet = "Tabla ponderaciones", col_names = FALSE, col_types = "text", .name_repair = "minimal"
))
fin_cuadro1 <- grep("^Cuadro 2", hoja[[2]])[1] - 1
muestra_prov <- hoja[seq_len(fin_cuadro1), c(1, 4)] |>
  setNames(c("codigo", "realizada")) |>
  filter(grepl("^[0-9]{2}$", codigo)) |>
  transmute(prov = as.integer(codigo), realizada = as.integer(realizada))
stopifnot(nrow(muestra_prov) == 52, sum(muestra_prov$realizada) == 45074)

pob <- pob |>
  left_join(muestra_prov, by = "prov") |>
  group_by(prov) |>
  mutate(lambda = realizada * N / sum(N)) |>
  ungroup()
pob$n <- rpois(nrow(pob), pob$lambda)
cat("entrevistas simuladas:", sum(pob$n), "\n")

fila <- rep(seq_len(nrow(pob)), pob$n)
seguro <- runif(length(fila)) < pob$pi[fila]
da_partido <- runif(length(fila)) < p_partido
pr <- prob_celdas(par, lapply(i, function(v) v[fila]), off[fila, , drop = FALSE])
P <- ifelse(seguro, 1, 0) * pr$seguro + ifelse(seguro, 0, 1) * pr$dudoso
cum <- P %*% upper.tri(diag(ncol(P)), diag = TRUE)
voto <- partidos_29n[pmin(rowSums(runif(nrow(P)) > cum) + 1, ncol(P))]
voto[!da_partido] <- NA

falsos <- pob[fila, ] |>
  transmute(
    sexo = factor(sexo, levels = c("H", "M")),
    edad = factor(edad, levels = lv$edad),
    edu = factor(edu, levels = lv$edu),
    ccaa = factor(prov_tab$ccaa[match(prov, prov_tab$prov)]),
    prov,
    rec = factor(rec, levels = lv$rec),
    seg = factor(ifelse(seguro, "seguro", "dudoso"), levels = c("seguro", "dudoso")),
    ideol3 = ideol3,
    voto_sim = factor(voto, levels = partidos_29n)
  )
cat(sprintf("P2 = 10: %.1f%%  dan candidatura: %.1f%%\n",
            100 * mean(falsos$seg == "seguro"), 100 * mean(!is.na(falsos$voto_sim))))

# ---------------------------------------------------------------------------
# 4. Verdad por provincia con la participación calibrada
# ---------------------------------------------------------------------------
calibra <- function(pi, N, objetivo) {
  delta <- uniroot(function(x) sum(N * plogis(qlogis(pi) + x)) / sum(N) - objetivo, c(-10, 10), tol = 1e-10)$root
  plogis(qlogis(pi) + delta)
}
pi_cal <- calibra(pob$pi, pob$N, participacion)
pr_pob <- prob_celdas(par, i, off)
votos <- pob$N * pi_cal * (pob$pi * pr_pob$seguro + (1 - pob$pi) * pr_pob$dudoso)
verdad_prov <- rowsum(votos, pob$prov)
verdad_prov <- verdad_prov / rowSums(verdad_prov)
colnames(verdad_prov) <- partidos_29n
verdad_nac <- colSums(votos) / sum(votos)
cat("\nvoto verdadero nacional con participación del 70,4 % (%):\n")
print(round(100 * verdad_nac, 2))

saveRDS(falsos, file.path(dir_datos, "falsos_3584.rds"))
saveRDS(list(par = par, par_ideol = par_ideol, voto_prov = verdad_prov, voto_nac = verdad_nac,
             participacion = participacion),
        file.path(dir_datos, "falsos_verdad.rds"))
cat("\nguardados falsos_3584.rds (", nrow(falsos), "entrevistas ) y falsos_verdad.rds en", dir_datos, "\n")
