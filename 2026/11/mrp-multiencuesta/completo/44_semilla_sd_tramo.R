# Semilla multinivel con la sd de rec:ccaa:tramo fijada (16 nov 2026).
#
# glmmTMB estima sd(rec:ccaa:tramo) = 0 y la tabla borra el patrón de edad propio
# de cada comunidad (43_gradiente_edad_ccaa.R: Galicia, etc.). Aquí se fija esa sd
# en una rejilla y se elige con criterios que no miran el MRP:
#   1. fuera de muestra: tabla sin un estudio del CIS, log P(recuerdo) de sus
#      entrevistas (como 38, sección 8). Más alto es mejor.
#   2. ruido: bootstrap de las entrevistas del CIS (B = 20), sum sd(N) / sum media(N)
#      en provincia x edad x recuerdo.
#   3. cuánto recoge del patrón regional de las encuestas: pendiente de d_tabla
#      sobre d_encuestas en los 56 pares de 43 (0 = lo borra, 1 = lo copia).
#   4. Galicia: cociente PP/PSOE del recuerdo, 65+ frente a 21-34.
# Referencias: la tabla publicada (semilla ccaa, alpha 0,5) y la mn estimada.
# Solo escribe completo/datos/semilla_sd_tramo.rds (no toca tablas).
#
#   Rscript 2026/11/mrp-multiencuesta/completo/44_semilla_sd_tramo.R   (~5 min)

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(mipfp)
  library(parallel)
})
n_nucleos <- 10
dir_proy <- here::here("2026/11/mrp-multiencuesta")
dir_datos <- file.path(dir_proy, "datos")
source(file.path(dir_proy, "00_partidos.R"))
source(file.path(dir_proy, "semilla_multinivel.R"))

actual <- readRDS(file.path(dir_datos, "tabla_post_prov.rds"))
mn_completo <- readRDS(file.path(dir_datos, "tabla_post_prov_semilla_mn_completo.rds"))
tg <- readRDS(file.path(dir_datos, "targets_prov.rds"))
prov_ccaa <- readRDS(file.path(dir_datos, "prov_ccaa.rds"))
dn <- dimnames(actual)
ccaa_fila <- as.character(prov_ccaa$ccaa[match(dn$prov, prov_ccaa$prov)])
ccaa_lv <- sort(unique(ccaa_fila))
t1 <- xtabs(N ~ prov + sexo + edad + edu, tg$pob_prov)
t2 <- xtabs(N ~ prov + rec, tg$rec_prov)
sem_cis <- readRDS(file.path(dir_datos, "encuestas.rds")) |>
  filter(casa == "CIS", !is.na(prov), !is.na(sexo), !is.na(edad), !is.na(edu), !is.na(rec)) |>
  mutate(prov = factor(prov, levels = dn$prov), id = row_number())
stopifnot(nrow(sem_cis) == 15540)

# ---- construcción (como 02 / 38 con nivel mn_completo; ccaa con alpha 0,5) -------
construye <- function(sd, sd_tramo) {
  dims <- dim(actual)
  if (identical(sd_tramo, "ccaa")) {
    se <- xtabs(~ prov + sexo + edad + edu + rec, sd)
    m_prov <- matrix(se, nrow = dims[1])
    m_ccaa <- rowsum(m_prov, ccaa_fila)[ccaa_fila, ]
    se[] <- m_ccaa / rowSums(m_ccaa) * rowSums(m_prov)
    semilla <- 0.5 * array(1, dims, dn) / length(se) + 0.5 * se / sum(se)
  } else {
    fija <- if (sd_tramo == 0) NULL else c("rec:ccaa:tramo" = sd_tramo) # 0 = estimada
    p_mn <- p_rec_multinivel(sd, ccaa_lv, dn$sexo, dn$edad, dn$edu, dn$rec, territorio,
                             modelo = "completo", sd_fija = fija)
    semilla <- array(as.vector(t1), dims, dn) * array(p_mn[ccaa_fila, , , , ], dims, dn)
  }
  i18 <- which(dn$edad == "18-20")
  inp <- which(dn$rec == "NO_PODIA")
  semilla[, , i18, , -inp] <- 0
  semilla[, , -i18, , inp] <- 0
  for (p in intersect(names(territorio), dn$rec)) semilla[!ccaa_fila %in% territorio[[p]], , , , p] <- 0
  fit <- Ipfp(seed = semilla / sum(semilla), target.list = list(c(1, 2, 3, 4), c(1, 5)),
              target.data = list(t1 / sum(t1), t2 / sum(t2)), iter = 1000, tol = 1e-10, print = FALSE)
  fit$x.hat * sum(t1)
}
sin_errores <- function(x) {
  malos <- vapply(x, inherits, logical(1), "try-error")
  if (any(malos)) stop("falló en paralelo: ", conditionMessage(attr(x[[which(malos)[1]]], "condition")))
  x
}

rejilla <- list("publicada (ccaa)" = "ccaa", "mn estimada (0)" = 0, "0,05" = 0.05, "0,10" = 0.1,
                "0,15" = 0.15, "0,20" = 0.2, "0,30" = 0.3)
nombres <- names(rejilla)

# ---- 0. tablas completas; comprobación de que reproduce las guardadas -----------
t0 <- Sys.time()
completas <- sin_errores(mclapply(rejilla, mc.cores = n_nucleos, function(v) construye(sem_cis, v)))
names(completas) <- nombres
cat("reproduce publicada:", signif(max(abs(completas[[1]] - actual)), 3),
    " mn estimada:", signif(max(abs(completas[[2]] - mn_completo)), 3), "\n")
stopifnot(max(abs(completas[[1]] - actual)) < 1e-3, max(abs(completas[[2]] - mn_completo)) < 1e-3)
for (k in nombres) { # targets
  stopifnot(max(abs(apply(completas[[k]], 1:4, sum) - t1)) < 1e-3,
            max(abs(apply(completas[[k]], c(1, 5), sum) - t2)) < 1e-3)
}

# ---- 1. fuera de muestra: dejar fuera un estudio --------------------------------
puntua <- function(tab, test) {
  p_celda <- tab / as.vector(apply(tab, 1:4, sum))
  ix <- cbind(match(test$prov, dn$prov), match(test$sexo, dn$sexo), match(test$edad, dn$edad),
              match(test$edu, dn$edu), match(test$rec, dn$rec))
  p1 <- p_celda[ix]
  tibble(id = test$id, ccaa = ccaa_fila[ix[, 1]], log_p = ifelse(p1 > 0, log(p1), NA))
}
estudios <- sort(unique(sem_cis$estudio))
trabajos <- expand.grid(h = estudios, k = seq_along(rejilla), stringsAsFactors = FALSE)
fuera <- bind_rows(sin_errores(mclapply(seq_len(nrow(trabajos)), mc.cores = n_nucleos, function(i) {
  h <- trabajos$h[i]
  k <- trabajos$k[i]
  test <- sem_cis |> filter(estudio == h, edad != "18-20") |>
    mutate(across(c(prov, sexo, edad, edu, rec), as.character))
  puntua(construye(filter(sem_cis, estudio != h), rejilla[[k]]), test) |>
    mutate(estudio = h, variante = nombres[k])
})))
validas <- fuera |> summarise(ok = !anyNA(log_p), .by = id) |> filter(ok) |> pull(id)
w <- fuera |> filter(id %in% validas) |>
  pivot_wider(id_cols = c(id, ccaa, estudio), names_from = variante, values_from = log_p)
stopifnot(!anyNA(w[nombres]))
ref <- w[["mn estimada (0)"]]
oos <- tibble(variante = nombres,
              log_p = sapply(nombres, \(v) mean(w[[v]])),
              dif_vs_mn = sapply(nombres, \(v) mean(w[[v]] - ref)),
              ee_dif = sapply(nombres, \(v) sd(w[[v]] - ref) / sqrt(nrow(w))),
              dif_galicia = sapply(nombres, \(v) mean((w[[v]] - ref)[w$ccaa == "Galicia"])))
oos_estudio <- w |> summarise(across(all_of(nombres), \(x) mean(x - `mn estimada (0)`)), .by = estudio)

# ---- 2. ruido: bootstrap ---------------------------------------------------------
set.seed(20261116)
B <- 20
muestras <- lapply(seq_len(B), function(b) sem_cis |> slice_sample(prop = 1, replace = TRUE, by = estudio))
trab_b <- expand.grid(b = seq_len(B), k = seq_along(rejilla))
boot <- sin_errores(mclapply(seq_len(nrow(trab_b)), mc.cores = n_nucleos, function(i) {
  apply(construye(muestras[[trab_b$b[i]]], rejilla[[trab_b$k[i]]]), c(1, 3, 5), sum) # prov x edad x rec
}))
ruido <- tibble(variante = nombres, ruido_pxe = sapply(seq_along(rejilla), function(k) {
  a <- simplify2array(boot[trab_b$k == k])
  sum(apply(a, 1:3, sd)) / sum(apply(a, 1:3, mean))
}))

# ---- 3 y 4. patrón regional de edad --------------------------------------------
g43 <- readRDS(here::here("2026/11/mrp-multiencuesta/completo/datos/gradiente_edad_ccaa.rds"))
tramo <- c("18-20" = NA, "21-24" = "joven", "25-34" = "joven", "35-44" = NA, "45-54" = NA,
           "55-64" = NA, "65+" = "mayor")
desv_tabla <- function(tab) {
  m <- apply(tab, c(1, 3, 5), sum)
  d <- as.data.frame.table(m, responseName = "N") |>
    mutate(ccaa = ccaa_fila[match(prov, dn$prov)], tramo = tramo[as.character(edad)],
           rec = as.character(rec)) |>
    filter(!is.na(tramo), !rec %in% c("ABST", "NO_PODIA"))
  cu <- bind_rows(d, mutate(d, ccaa = "ESPAÑA")) |>
    summarise(N = sum(N), .by = c(ccaa, tramo, rec)) |>
    mutate(p = N / sum(N), .by = c(ccaa, tramo)) |>
    select(-N) |> pivot_wider(names_from = tramo, values_from = p) |>
    mutate(g = qlogis(mayor) - qlogis(joven))
  cu |> filter(ccaa != "ESPAÑA") |>
    left_join(cu |> filter(ccaa == "ESPAÑA") |> select(rec, g_nac = g), by = "rec") |>
    transmute(ccaa, rec, d = g - g_nac, joven, mayor)
}
regional <- bind_rows(lapply(nombres, function(k) {
  dt <- desv_tabla(completas[[k]])
  par <- inner_join(g43 |> select(ccaa, rec, d_enc), dt, by = c("ccaa", "rec"))
  stopifnot(nrow(par) == nrow(g43))
  gal <- dt |> filter(ccaa == "Galicia", rec %in% c("PP", "PSOE"))
  tibble(variante = k,
         recoge = unname(coef(lm(d ~ 0 + d_enc, par))[1]),
         galicia_pp_psoe_joven = with(gal, joven[rec == "PP"] / joven[rec == "PSOE"]),
         galicia_pp_psoe_65 = with(gal, mayor[rec == "PP"] / mayor[rec == "PSOE"]))
}))
cat("minutos:", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "\n")

res <- oos |> left_join(ruido, by = "variante") |> left_join(regional, by = "variante")
cat("\n== semilla con sd(rec:ccaa:tramo) fijada ==\n")
cat("log_p: media por entrevista fuera de muestra (nats); dif_vs_mn y su ee: pareada con la mn estimada\n")
cat("ruido_pxe: bootstrap, provincia x edad x recuerdo; recoge: pendiente sobre el patrón de las encuestas\n\n")
print(as.data.frame(res |> mutate(across(c(log_p), \(x) round(x, 4)),
                                  across(c(dif_vs_mn, ee_dif, dif_galicia), \(x) round(x, 4)),
                                  across(c(ruido_pxe, recoge, starts_with("galicia")), \(x) round(x, 3)))),
      row.names = FALSE)
cat("\nencuestas, Galicia, cociente PP/PSOE (todas las casas, sin ponderar): 21-34",
    round(with(filter(g43, ccaa == "Galicia"), pct_joven[rec == "PP"] / pct_joven[rec == "PSOE"]), 2),
    " 65+", round(with(filter(g43, ccaa == "Galicia"), pct_mayor[rec == "PP"] / pct_mayor[rec == "PSOE"]), 2), "\n")
cat("\ndif con la mn estimada por estudio dejado fuera:\n")
print(as.data.frame(oos_estudio |> mutate(across(-estudio, \(x) round(x, 4)))), row.names = FALSE)
saveRDS(list(res = res, oos_estudio = oos_estudio),
        here::here("2026/11/mrp-multiencuesta/completo/datos/semilla_sd_tramo.rds"))
