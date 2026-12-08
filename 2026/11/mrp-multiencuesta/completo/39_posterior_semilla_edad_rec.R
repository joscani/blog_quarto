# Experimento del 15 nov 2026: la misma posterior postestratificada con la tabla
# actual (semilla "ccaa") y con la experimental ("ccaa_edad_rec").
# No reajusta nada: mismos 1.000 draws del voto y de la participación que
# 21_posterior_celdas.R (escenario del 80 %, casa media, método seg).
#
# Tres variantes de N, con los mismos draws:
#   actual:         N de datos/tabla_post_prov.rds, delta calibrado con esa N (= 21)
#   nueva:          N de la tabla experimental, delta recalibrado al 80 % con esa N
#   nueva_sin_cal:  N experimental con el delta de la actual (aísla la recalibración)
#
# Entradas: las de 21 + datos/tabla_post_prov_semilla_ccaa_edad_rec.rds
# Salida:   completo/datos/posterior_semilla_edad_rec.rds
#
#   Rscript 2026/11/mrp-multiencuesta/completo/39_posterior_semilla_edad_rec.R   (~3 min)

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(posterior)
})

dir_proy <- here::here("2026/11/mrp-multiencuesta")
dir_datos <- file.path(dir_proy, "datos")
dir_completo <- file.path(dir_proy, "completo", "datos")
source(file.path(dir_proy, "00_partidos.R")) # territorio

# ---- 1. Celdas y las dos N (como 21 y 11b) --------------------------------------

entradas <- readRDS(file.path(dir_completo, "entradas_escenarios.rds"))
post <- entradas$post
lv <- entradas$lv
mes_post <- entradas$mes_post
participacion <- 0.80
x_voto <- readRDS(file.path(dir_completo, "datos_voto_seg.rds"))
for (k in names(lv)) stopifnot(identical(as.character(lv[[k]]), as.character(x_voto$lv[[k]])))
voto_lv <- as.character(x_voto$lv$voto)
J <- length(voto_lv)
P <- nrow(post)

n_de <- function(f) {
  t <- as.data.frame.table(readRDS(file.path(dir_datos, f)), responseName = "N", stringsAsFactors = FALSE)
  clave <- function(d) paste(d$prov, d$sexo, d$edad, d$edu, d$rec)
  t$N[match(clave(post), clave(t))]
}
N_act <- n_de("tabla_post_prov.rds")
# ALPHA_NUEVA=0.25 usa la tabla de 02 con ALPHA=0.25 (por defecto, 0,5)
# SEMILLA_NUEVA=mn_completo (o mn_aditivo) usa la tabla con semilla multinivel
alpha_nueva <- Sys.getenv("ALPHA_NUEVA", "0.5")
semilla_nueva <- Sys.getenv("SEMILLA_NUEVA", "ccaa_edad_rec")
suf <- if (alpha_nueva == "0.5") "" else paste0("_alpha", alpha_nueva)
if (semilla_nueva != "ccaa_edad_rec") suf <- paste0("_", semilla_nueva)
f_nueva <- if (semilla_nueva == "ccaa_edad_rec") {
  paste0("tabla_post_prov_semilla_ccaa_edad_rec", suf, ".rds")
} else paste0("tabla_post_prov_semilla_", semilla_nueva, ".rds")
cat("tabla nueva:", f_nueva, "\n")
N_nue <- n_de(f_nueva)
stopifnot(!anyNA(N_act), !anyNA(N_nue), all(N_nue > 0),
          max(abs(N_act - post$N)) < 1e-6, # entradas_escenarios.rds ya lleva la tabla actual
          abs(sum(N_act) - sum(N_nue)) < 1)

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

# grupo de agregación: provincia x edad (todo lo demás sale de sumar estos)
edad_lv <- c("18-20", "21-24", "25-34", "35-44", "45-54", "55-64", "65+")
grupos <- post |>
  distinct(prov = as.character(prov), ccaa = as.character(ccaa), edad = as.character(edad)) |>
  arrange(as.integer(prov), match(edad, edad_lv)) |>
  mutate(g = row_number())
g_celda <- match(paste(post$prov, post$edad), paste(grupos$prov, grupos$edad))
stopifnot(!anyNA(g_celda))
G <- nrow(grupos)

# ---- 2. Draws (como 21) --------------------------------------------------------------

sel_draws <- function(n_tot) round(seq(1, n_tot, length.out = 1000L))
nd <- 1000L
vars_voto <- c("alpha", "b_mujer", "b_dud", "a_casa", "a_mes", "a_edad", "a_edu", "a_rec",
               "a_ccaa", "a_prov", "a_casa_rec", "a_dud_edad", "a_dud_rec")
dv <- as_draws_rvars(readRDS(file.path(dir_completo, "fit_voto_seg.rds"))$fit$draws(vars_voto))
g <- function(k) unname(draws_of(dv[[k]]))
sel <- sel_draws(dim(g("alpha"))[1])
V <- lapply(vars_voto, function(k) {
  a <- g(k)
  if (length(dim(a)) == 2) a[sel, , drop = FALSE] else a[sel, , , drop = FALSE]
})
names(V) <- vars_voto
rm(dv)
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

ap <- readRDS(file.path(dir_datos, "fit_separado_nuts_part.rds"))$fit
dp <- as_draws_matrix(ap$draws(c("alpha_t", "b_mujer_t", "a_mes_t", "a_edad_t",
                                 "a_edu_t", "a_rec_t", "a_ccaa_t", "a_prov_t")))
dp <- dp[sel_draws(nrow(dp)), ]
dp <- matrix(as.numeric(dp), nrow(dp), dimnames = list(NULL, colnames(dp)))
col_t <- function(v, i) unname(dp[, paste0(v, "[", i, "]"), drop = FALSE])

# ---- 3. Votos por draw, variante, provincia x edad y partido ---------------------------
# votos de la celda = N * (min(pi, pcal) * p_seg + max(pcal - pi, 0) * p_dud)   (= N * part * p de 21)

variantes <- c("actual", "nueva", "nueva_sin_cal")
votos <- array(0, c(length(variantes), nd, G, J), list(variantes, NULL, NULL, voto_lv))
delta <- matrix(0, nd, 2, dimnames = list(NULL, c("actual", "nueva")))
calibra <- function(eta_t, N) {
  uniroot(function(x) sum(N * plogis(eta_t + x)) / sum(N) - participacion,
          c(-10, 10), tol = 1e-10)$root
}
t0 <- Sys.time()
for (d in seq_len(nd)) {
  casa_media <- Reduce(`+`, lapply(seq_len(n_casa), function(h) {
    matrix(V$a_casa[d, h, ], n_rec, J, byrow = TRUE) +
      V$a_casa_rec[d, (h - 1) * n_rec + seq_len(n_rec), ]
  })) / n_casa
  fila <- function(a, i) a[d, i, , drop = TRUE]
  eta <- matrix(V$alpha[d, ], P, J, byrow = TRUE) +
    outer(mujer, V$b_mujer[d, ]) +
    matrix(V$a_mes[d, mes_post, ], P, J, byrow = TRUE) +
    fila(V$a_edad, i_edad) + fila(V$a_edu, i_edu) + fila(V$a_rec, i_rec) +
    fila(V$a_ccaa, i_ccaa) + fila(V$a_prov, i_prov) + casa_media[i_rec, ] + log_mask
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
  delta[d, ] <- c(calibra(eta_t, N_act), calibra(eta_t, N_nue))
  pc_a <- plogis(eta_t + delta[d, "actual"])
  pc_n <- plogis(eta_t + delta[d, "nueva"])
  v_celda <- function(pcal) pmin(pi, pcal) * p_s + pmax(pcal - pi, 0) * p_d # P x J, por persona
  va <- v_celda(pc_a)
  votos["actual", d, , ] <- rowsum(N_act * va, g_celda, reorder = TRUE)
  votos["nueva", d, , ] <- rowsum(N_nue * v_celda(pc_n), g_celda, reorder = TRUE)
  votos["nueva_sin_cal", d, , ] <- rowsum(N_nue * va, g_celda, reorder = TRUE)
  if (d %% 200 == 0) cat("draw", d, "de", nd, "-", format(Sys.time(), "%H:%M:%S"), "\n")
}
cat("minutos:", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "\n")

# comprobación 1: con la tabla actual, los votos por provincia son los de escenarios.rds
esc <- readRDS(file.path(dir_completo, "escenarios_seg", "escenarios.rds"))
i_esc <- which(abs(esc$escenarios - participacion) < 1e-9)
prov_ord <- as.integer(esc$prov_ref$codigo_provincia)
v_prov <- function(v) { # draw x provincia x partido
  arr <- votos[v, , , ]
  out <- array(0, c(nd, length(prov_ord), J))
  for (j in seq_len(J)) out[, , j] <- t(rowsum(t(arr[, , j]), as.integer(grupos$prov), reorder = TRUE))
  out
}
stopifnot(identical(sort(unique(as.integer(grupos$prov))), prov_ord))
ref <- esc$votos["seg", i_esc, , , ]
dif <- max(abs(v_prov("actual") - ref) / pmax(ref, 1))
cat("diferencia relativa máx con escenarios.rds (tabla actual):", signif(dif, 3), "\n")
stopifnot(dif < 1e-8)
# comprobación 2: participación del 80 % con cada tabla, en cada draw
part_var <- sweep(sapply(variantes, function(v) apply(votos[v, , , ], 1, sum)), 2,
                  c(sum(N_act), sum(N_nue), sum(N_nue)), "/")
cat("participación (rango en los draws):\n"); print(apply(part_var, 2, range))
stopifnot(max(abs(part_var[, 1:2] - participacion)) < 1e-6)

cat("\n== delta: nueva - actual (logit) ==\n")
print(summary(delta[, "nueva"] - delta[, "actual"]))

# ---- 4. % de voto y P(primero) por agregado -----------------------------------------

prov_ref <- esc$prov_ref |> transmute(prov = as.character(as.integer(codigo_provincia)), provincia)
grupos <- grupos |>
  left_join(prov_ref, by = "prov") |>
  mutate(tramo = case_when(edad %in% c("18-20", "21-24", "25-34") ~ "18-34",
                           edad == "65+" ~ "65+", .default = "35-64"))
stopifnot(!anyNA(grupos$provincia))

resume <- function(agregado, clave) {
  k <- clave(grupos)
  bind_rows(lapply(variantes, function(v) {
    arr <- votos[v, , , ] # draw x G x J
    agg <- array(0, c(nd, length(unique(k)), J), list(NULL, sort(unique(k)), voto_lv))
    for (j in seq_len(J)) agg[, , j] <- t(rowsum(t(arr[, , j]), k, reorder = TRUE))
    pct_a <- 100 * agg / as.vector(apply(agg, 1:2, sum))
    primero <- apply(pct_a, 1:2, which.max) # draw x grupo
    p_prim <- sapply(seq_len(J), \(j) colMeans(primero == j))
    tibble(variante = v, agregado = agregado,
           grupo = rep(dimnames(agg)[[2]], J), partido = rep(voto_lv, each = dim(agg)[2]),
           pct = as.vector(apply(pct_a, 2:3, mean)),
           q05 = as.vector(apply(pct_a, 2:3, quantile, 0.05)),
           q95 = as.vector(apply(pct_a, 2:3, quantile, 0.95)),
           p_primero = as.vector(p_prim))
  }))
}
res <- bind_rows(
  resume("España", \(d) rep("España", nrow(d))),
  resume("CCAA", \(d) d$ccaa),
  resume("Provincia", \(d) d$provincia),
  resume("Provincia x tramo", \(d) paste(d$provincia, d$tramo)),
  resume("Provincia x edad", \(d) paste(d$provincia, d$edad))
)
stopifnot(all(abs(summarise(res, s = sum(pct), .by = c(variante, agregado, grupo))$s - 100) < 1e-6),
          all(abs(summarise(res, s = sum(p_primero), .by = c(variante, agregado, grupo))$s - 1) < 1e-9))

ancho <- res |>
  select(variante, agregado, grupo, partido, pct, p_primero) |>
  pivot_wider(names_from = variante, values_from = c(pct, p_primero)) |>
  mutate(dif = pct_nueva - pct_actual, dif_sin_cal = pct_nueva_sin_cal - pct_actual)

# ---- 5. Resúmenes ------------------------------------------------------------------

ganador <- ancho |>
  summarise(primero_actual = partido[which.max(pct_actual)],
            primero_nueva = partido[which.max(pct_nueva)],
            p_actual = max(p_primero_actual), .by = c(agregado, grupo))
resumen <- ancho |>
  summarise(grupos = n_distinct(grupo),
            dif_mediana = median(abs(dif)), dif_p95 = quantile(abs(dif), 0.95),
            dif_max = max(abs(dif)), dif_max_sin_cal = max(abs(dif_sin_cal)),
            dpp_max = max(abs(p_primero_nueva - p_primero_actual)), .by = agregado) |>
  left_join(ganador |> summarise(cambia_primero = sum(primero_actual != primero_nueva), .by = agregado),
            by = "agregado")
cat("\n== resumen (puntos de %; dpp = cambio de P(primero)) ==\n")
print(resumen |> mutate(across(where(is.double), \(x) round(x, 2))), width = Inf)
cat("\n== grupos donde cambia el primero ==\n")
print(ganador |> filter(primero_actual != primero_nueva), n = Inf)

muestra <- function(ag, g, partidos = c("PP", "PSOE", "VOX", "SUMAR")) {
  ancho |> filter(agregado == ag, grupo %in% g, partido %in% partidos) |>
    transmute(grupo, partido, actual = round(pct_actual, 1), nueva = round(pct_nueva, 1),
              dif = round(dif, 2), p1_act = round(p_primero_actual, 2), p1_nue = round(p_primero_nueva, 2))
}
cat("\n== España ==\n"); print(muestra("España", "España", voto_lv), n = Inf)
cat("\n== Ourense y Madrid ==\n"); print(muestra("Provincia", c("Ourense", "Madrid")), n = Inf)
cat("\n== Ourense y Madrid por tramo ==\n")
print(muestra("Provincia x tramo", paste(rep(c("Ourense", "Madrid"), each = 3), c("18-34", "35-64", "65+"))), n = Inf)
jov <- paste(rep(c("Navarra", "Araba/Álava", "Gipuzkoa", "Bizkaia"), each = 3), c("18-20", "21-24", "25-34"))
cat("\n== jóvenes de Navarra y País Vasco ==\n")
print(muestra("Provincia x edad", jov, c("PP", "PSOE", "VOX", "SUMAR", "BILDU", "PNV", "UPN")), n = Inf)
cat("\n== mayores cambios en provincia x tramo ==\n")
print(ancho |> filter(agregado == "Provincia x tramo") |> slice_max(abs(dif), n = 12) |>
        transmute(grupo, partido, actual = round(pct_actual, 1), nueva = round(pct_nueva, 1),
                  dif = round(dif, 2)), n = Inf)

saveRDS(list(res = res, ancho = ancho, resumen = resumen, ganador = ganador,
             delta = delta, grupos = grupos),
        file.path(dir_completo, paste0("posterior_semilla_edad_rec", suf, ".rds")))
cat("guardado completo/datos/posterior_semilla_edad_rec", suf, ".rds\n", sep = "")
