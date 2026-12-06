# Ajuste de los dos MRP al resultado real del 29-N y voto por sexo, edad y estudios.
#
# Para cada draw s y provincia p, con P[c, k] = P(vota a k | celda c) del modelo:
#   Q[c, k] = P[c, k] exp(delta_spk) / sum_j P[c, j] exp(delta_spj)
# con delta tal que sum_c n_c Q[c, k] = V_pk (votos reales del partido k en p).
# Es el IPF de la tabla celdas x partidos con márgenes n_c (filas) y V_pk (columnas):
# un desplazamiento logit por provincia y partido. Conserva los odds ratios entre
# celdas de la semilla: mueve el nivel, no la forma.
#
# Supuestos:
#   - Participación, en dos versiones (columna `participacion` de la salida):
#       homogenea: todas las celdas de la provincia votan igual: n_c ∝ N_c.
#       modelo:    n_c ∝ N_c * part_c, con part_c la participación de la celda en
#                  el modelo (pi del CIS, part del multiencuesta) desplazada en
#                  logit, igual en toda la provincia, hasta la participación real
#                  de la provincia (votantes / censo), como 08_postestrat.R.
#     En las dos, n se reescala a los votos válidos de la provincia.
#     "Antes" usa los mismos pesos, así la diferencia es solo el ajuste.
#   - N de la tabla de postestratificación (españoles de 18 años o más, INE 66600)
#     y votos reales sin CERA (recuento provisional).
#   - Partidos con 0 votos reales en la provincia: probabilidad 0 antes de ajustar
#     (mascara_real, 00_categorias.R).
#   - Los draws ajustados son una proyección, no un posterior condicionado al
#     resultado: los intervalos solo recogen la incertidumbre de la forma.
#
# Modelos:
#   cis    MRP del preelectoral del CIS 3584, voto base sin ideología
#          (draws_3584_nuts.npz; mezcla seguros/dudosos con pi, como 08_postestrat.R)
#   multi  MRP multiencuesta del post V
#          (posterior_celdas_70_semilla_mn_lr_c24_numpyro.rds; mapa 29-N con a_29n_multi)
#
# Variables de entorno: DRAWS (draws por modelo, 200), MODELOS ("cis,multi").
#
# Salidas (en datos/):
#   ajuste_grupos.rds / .csv   media, p05 y p95 por modelo, momento (antes/despues),
#                              variable (total, sexo, edad, edu), nivel y partido
#   ajuste_delta_<modelo>_<participacion>.rds  delta medio por provincia y partido
#   ajuste_participacion.rds   participación por edad implícita en cada versión
#
#   Rscript 2026/12/ajuste-voto-real/02_ajuste.R

library(dplyr)
library(tidyr)
library(readr)

dir_post <- here::here("2026/12/ajuste-voto-real")
dir_datos <- file.path(dir_post, "datos")
source(file.path(dir_post, "00_categorias.R"))

n_draws <- as.integer(Sys.getenv("DRAWS", "200"))
modelos <- strsplit(Sys.getenv("MODELOS", "cis,multi"), ",")[[1]]
votos <- readRDS(file.path(dir_datos, "votos_29n_prov.rds"))
resumen <- readRDS(file.path(dir_datos, "resumen_29n_prov.rds"))

# ---- IPF vectorizado ---------------------------------------------------------------
# P: R x K (filas = draw x celda); n: votantes de cada fila; g: grupo (draw x provincia)
# de cada fila, 1..G; V: G x K votos objetivo. Devuelve Q (R x K) y delta (G x K).
ipf_logit <- function(P, n, g, V, tol = 1e-8, max_iter = 2000) {
  stopifnot(nrow(P) == length(n), length(g) == length(n), ncol(P) == ncol(V), all((rowsum(P * n, g) > 0) == (V > 0)))
  delta <- matrix(0, nrow(V), ncol(V))
  hay <- V > 0
  for (it in seq_len(max_iter)) {
    Q <- P * exp(delta)[g, ]
    Q <- Q / rowSums(Q)
    m <- rowsum(Q * n, g)
    err <- max(abs(m[hay] / V[hay] - 1))
    if (err < tol) break
    delta[hay] <- delta[hay] + log(V[hay] / m[hay])
  }
  stopifnot(err < tol)
  cat(sprintf("  IPF: %d iteraciones, error relativo máximo %.1e\n", it, err))
  list(Q = Q, delta = delta)
}

# Votos objetivo por fila de grupo (draw x provincia)
objetivo <- function(cats, cods) {
  v <- votos |>
    mutate(categoria = if_else(categoria %in% cats, categoria, "OTROS")) |>
    summarise(votos = sum(votos), .by = c(cod, categoria)) |>
    pivot_wider(id_cols = cod, names_from = categoria, values_from = votos)
  as.matrix(v[match(cods, v$cod), cats])
}

# Resumen por grupo demográfico: proporción de cada partido en el grupo, draw a draw
por_grupo <- function(M, n, draw, celdas, modelo, partic, momento) {
  vars <- c("total", "sexo", "edad", "edu")
  bind_rows(lapply(vars, function(v) {
    nivel <- if (v == "total") rep("Total", nrow(M)) else as.character(celdas[[v]])
    s <- rowsum(M * n, paste(draw, nivel, sep = "|"))
    s <- s / rowSums(s)
    k <- do.call(rbind, strsplit(rownames(s), "|", fixed = TRUE))
    as_tibble(s) |>
      mutate(draw = k[, 1], nivel = k[, 2]) |>
      pivot_longer(-c(draw, nivel), names_to = "partido", values_to = "p") |>
      summarise(media = mean(p), p05 = quantile(p, 0.05), p95 = quantile(p, 0.95), .by = c(nivel, partido)) |>
      mutate(modelo = modelo, participacion = partic, momento = momento, variable = v, .before = 1)
  }))
}

# Desplaza en logit la participación de las celdas (pi) para que cada grupo g
# (draw x provincia) tenga la participación objetivo `obj` (vector G). Newton
# vectorizado sobre todos los grupos a la vez.
calibra_part <- function(pi, N, g, obj, tol = 1e-10) {
  eta <- qlogis(pmin(pmax(pi, 1e-9), 1 - 1e-9))
  tau <- rep(0, length(obj))
  NG <- as.vector(rowsum(N, g))
  for (it in 1:100) {
    p <- plogis(eta + tau[g])
    f <- as.vector(rowsum(N * p, g)) / NG - obj
    if (max(abs(f)) < tol) break
    tau <- tau - f / (as.vector(rowsum(N * p * (1 - p), g)) / NG)
  }
  stopifnot(max(abs(f)) < tol)
  plogis(eta + tau[g])
}

ajusta_modelo <- function(P, celdas, draw, modelo, part = NULL) {
  partic <- if (is.null(part)) "homogenea" else "modelo"
  # celdas: una fila por fila de P, con cod, N, sexo, edad, edu
  cats <- colnames(P)
  P <- mascara_real(P, celdas$cod, votos |> mutate(categoria = if_else(categoria %in% cats, categoria, "OTROS")) |>
                      summarise(votos = sum(votos), .by = c(cod, categoria)))
  g_id <- paste(draw, celdas$cod)
  g <- match(g_id, unique(g_id))
  cod_g <- celdas$cod[!duplicated(g_id)]
  # votantes válidos de la celda: N * w reescalado a los válidos de la provincia
  r <- resumen[match(cod_g, resumen$cod), ]
  w <- if (is.null(part)) r$participacion[g] else calibra_part(part, celdas$N, g, r$participacion)
  n_tot <- as.vector(rowsum(celdas$N * w, g))
  n <- as.vector(celdas$N * w * r$validos[g] / n_tot[g])
  part_edad <- tibble(modelo, participacion = partic, edad = celdas$edad, x = celdas$N * w, N = celdas$N) |>
    summarise(part = sum(x) / sum(N), .by = c(modelo, participacion, edad))
  V <- objetivo(cats, cod_g)
  stopifnot(!anyNA(P), all(abs(rowSums(P) - 1) < 1e-9), !anyNA(V))
  cat(modelo, partic, ":", nrow(P), "filas,", max(g), "grupos draw x provincia\n")
  aj <- ipf_logit(P, n, g, V)

  # Comprobaciones: totales provinciales = reales en cada draw; nacional = real
  m <- rowsum(aj$Q * n, g)
  stopifnot(max(abs(m - V)) < 1e-6 * max(V), all(abs(rowSums(aj$Q) - 1) < 1e-9))
  nac <- colSums(m[cod_g %in% resumen$cod & !duplicated(cod_g), ])
  stopifnot(isTRUE(all.equal(unname(nac / sum(nac)), unname(colSums(V[!duplicated(cod_g), ]) / sum(V[!duplicated(cod_g), ])))))

  delta <- as_tibble(aj$delta, .name_repair = ~cats) |>
    mutate(cod = cod_g) |>
    pivot_longer(-cod, names_to = "partido", values_to = "delta") |>
    summarise(delta = mean(delta), .by = c(cod, partido))
  saveRDS(delta, file.path(dir_datos, paste0("ajuste_delta_", modelo, "_", partic, ".rds")))

  list(
    grupos = bind_rows(
      por_grupo(P, n, draw, celdas, modelo, partic, "antes"),
      por_grupo(aj$Q, n, draw, celdas, modelo, partic, "despues")
    ),
    part_edad = part_edad
  )
}

res <- list()

# ---- MRP del CIS 3584 ----------------------------------------------------------------
if ("cis" %in% modelos) {
  t0 <- Sys.time()
  source(here::here("2026/11/mrp-preelectoral-cis/00_partidos.R"))
  source(here::here("2026/11/mrp-preelectoral-cis/funciones_mrp.R"))
  reticulate::use_virtualenv("~/.virtualenvs/r-mrp-numpyro", required = TRUE)
  dc <- here::here("2026/11/mrp-preelectoral-cis/datos")
  dr <- lee_draws(file.path(dc, "draws_3584_nuts.npz"))
  lv <- readRDS(file.path(dc, "celdas_3584.rds"))$lv
  pob <- readRDS(file.path(dc, "participacion_3584.rds")) |>
    mutate(across(any_of(c("sexo", "edad", "edu", "rec")), as.character))
  i <- indices_celdas(pob, lv)
  off <- ifelse(mascara_29n()[pob$prov, ] == 1, 0, -20)
  d_sel <- round(seq(1, dim(dr$alpha)[1], length.out = n_draws))
  pr <- prob_celdas_draws(dr, i, off, d_sel) # arrays D x C x J
  D <- length(d_sel)
  C <- nrow(pob)
  mez <- rep(pob$pi, each = D) * pr$seguro + rep(1 - pob$pi, each = D) * pr$dudoso
  dim(mez) <- c(D * C, length(partidos_29n)) # filas: draw rápido, celda lento
  colnames(mez) <- partidos_29n
  A <- outer(partidos_29n, cats_ajuste, function(a, b) as.numeric(cis_a_cat[a] == b)) # J x K
  P <- mez %*% A
  colnames(P) <- cats_ajuste
  fila_c <- rep(seq_len(C), each = D)
  celdas <- pob[fila_c, ] |>
    transmute(cod = prov, N, sexo = if_else(sexo == "H", "Hombres", "Mujeres"), edad, edu)
  draw_c <- rep(seq_len(D), times = C)
  res$cis_h <- ajusta_modelo(P, celdas, draw_c, "cis")
  res$cis_m <- ajusta_modelo(P, celdas, draw_c, "cis", part = pob$pi[fila_c])
  rm(dr, pr, mez, P, celdas)
  cat("  cis en", round(as.numeric(difftime(Sys.time(), t0, units = "secs"))), "s\n")
}

# ---- MRP multiencuesta (post V) --------------------------------------------------------
if ("multi" %in% modelos) {
  t0 <- Sys.time()
  dm <- here::here("2026/11/mrp-multiencuesta/completo/datos")
  tab <- readRDS(file.path(dm, "tabla_post_semilla_mn_lr_c24_numpyro.rds"))
  post <- readRDS(file.path(dm, "posterior_celdas_70_semilla_mn_lr_c24_numpyro.rds"))
  d_sel <- round(seq(1, max(post$draw), length.out = n_draws))
  post <- post |>
    filter(draw %in% d_sel) |>
    inner_join(tab |> select(celda, cod, provincia, ccaa, N, sexo, edad, edu), by = "celda")
  stopifnot(nrow(post) == length(d_sel) * nrow(tab))
  post <- a_29n_multi(post)
  P <- as.matrix(post[, cats_multi])
  celdas <- post |> transmute(cod, N, sexo = as.character(sexo), edad = as.character(edad), edu = as.character(edu))
  res$multi_h <- ajusta_modelo(P, celdas, post$draw, "multi")
  res$multi_m <- ajusta_modelo(P, celdas, post$draw, "multi", part = post$part)
  rm(post, P, celdas)
  cat("  multi en", round(as.numeric(difftime(Sys.time(), t0, units = "secs"))), "s\n")
}

out <- bind_rows(lapply(res, `[[`, "grupos"))
part_edad <- bind_rows(lapply(res, `[[`, "part_edad"))
saveRDS(part_edad, file.path(dir_datos, "ajuste_participacion.rds"))

# ---- comprobaciones de la salida -------------------------------------------------------
sumas <- out |> summarise(s = sum(media), .by = c(modelo, participacion, momento, variable, nivel))
stopifnot(!anyNA(out), all(abs(sumas$s - 1) < 1e-9))
real_nac <- votos |>
  summarise(v = sum(votos), .by = categoria) |>
  mutate(p = v / sum(v))
for (mo in unique(out$modelo)) for (pa in unique(out$participacion)) { # despues, total = real
  t <- out |> filter(modelo == mo, participacion == pa, momento == "despues", variable == "total")
  r <- real_nac |>
    mutate(categoria = if_else(categoria %in% t$partido, categoria, "OTROS")) |>
    summarise(p = sum(p), .by = categoria)
  stopifnot(max(abs(t$media - r$p[match(t$partido, r$categoria)])) < 1e-6, max(t$p95 - t$p05) < 1e-6)
}

saveRDS(out, file.path(dir_datos, "ajuste_grupos.rds"))
write_csv(out, file.path(dir_datos, "ajuste_grupos.csv"))

cat("\n== Participación por edad implícita (%) ==\n")
print(as.data.frame(part_edad |> mutate(part = round(100 * part, 1)) |>
  pivot_wider(names_from = c(modelo, participacion), values_from = part) |> arrange(edad)))
cat("\n== Voto por edad después del ajuste (%): homogénea / con participación del modelo ==\n")
print(as.data.frame(out |>
  filter(momento == "despues", variable == "edad", partido %in% c("PP", "PSOE", "VOX")) |>
  mutate(media = round(100 * media, 1), participacion = substr(participacion, 1, 3)) |>
  pivot_wider(id_cols = c(modelo, nivel), names_from = c(partido, participacion), values_from = media) |>
  arrange(modelo, nivel)))
