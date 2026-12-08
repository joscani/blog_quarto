# Problema 5 del post V (18 nov 2026): ¿cada territorio con su propia curva de edad?
# Pruebas con binomiales de VOX frente al resto (voto + simpatía, sin ponderar, glmmTMB)
# y comprobación dentro de muestra con el ajuste np24 (NumPyro). Junta en un script lo
# que se probó el 17-18 nov en scripts temporales.
#   1. Pendiente del predictor de grupo (ctx = log % VOX provincia 23-J - log % nacional)
#      por edad, y AIC de cortes: común, en 20 (como el post IV), en 24 (como este post).
#   2. Lengua cooficial x 18-24 y % de voto nacionalista x 18-24, con ctx x 18-24 dentro;
#      también quitando a los votantes de partidos regionales.
#   3. Dentro de muestra (np24): VOX observado frente a predicho, con y sin b_lp.
# Salida: completo/datos/problema5_binomiales.rds
#
#   Rscript 2026/11/mrp-multiencuesta/completo/61_problema5_binomiales.R   (~3 min)

pdf(NULL)
suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
})
options(width = 150)
out <- list()
dd <- here::here("2026/11/mrp-multiencuesta/datos")
lengua <- c("Cataluña", "País Vasco", "Galicia", "Navarra", "Comunitat Valenciana", "Baleares")
regionales <- c("ERC", "JUNTS", "BILDU", "PNV", "BNG", "CCA", "AA", "UPN")
pc <- readRDS(file.path(dd, "prov_ccaa.rds")) |> mutate(prov = as.character(prov), ccaa = as.character(ccaa))
rp <- readRDS(file.path(dd, "targets_prov.rds"))$rec_prov |> mutate(prov = as.character(prov), rec = as.character(rec)) |>
  filter(!rec %in% c("ABST", "NO_PODIA")) |> left_join(pc, by = "prov")
sp <- rp |> summarise(v = sum(N[rec == "VOX"]) / sum(N), .by = prov)
sc <- rp |> summarise(v_cc = sum(N[rec == "VOX"]) / sum(N), .by = ccaa)
vn <- sum(rp$N[rp$rec == "VOX"]) / sum(rp$N)
d0 <- readRDS(here::here("2026/11/mrp-multiencuesta/completo/datos/encuestas_completo.rds")) |>
  filter(!is.na(voto_sim), !is.na(edad), !is.na(ccaa), !is.na(sexo), !is.na(edu), !is.na(rec)) |>
  mutate(ccaa = as.character(ccaa), prov_c = as.character(prov)) |>
  left_join(sp, by = c("prov_c" = "prov")) |> left_join(sc, by = "ccaa") |>
  mutate(v = ifelse(is.na(v) | v == 0, v_cc, v), ctx = log(v) - log(vn),
         prov = ifelse(is.na(prov_c), "sin_prov", prov_c), y = as.integer(voto_sim == "VOX"),
         j24 = as.integer(edad %in% c("18-20", "21-24")), jctx = ctx * j24,
         jlp = as.integer(ccaa %in% lengua) * j24,
         across(c(casa, mes, sexo, edad, edu, rec), ~ factor(as.character(.x))))
nac <- rp |> summarise(nac = sum(N[rec %in% c("ERC", "JUNTS", "BILDU", "PNV", "BNG", "CCA")]) / sum(N), .by = prov)
nac_cc <- rp |> summarise(nac_cc = sum(N[rec %in% c("ERC", "JUNTS", "BILDU", "PNV", "BNG", "CCA")]) / sum(N), .by = ccaa)
d0 <- d0 |> left_join(nac, by = c("prov_c" = "prov")) |> left_join(nac_cc, by = "ccaa") |>
  mutate(nac10 = 10 * coalesce(nac, nac_cc), jnac = nac10 * j24)
stopifnot(!anyNA(d0$ctx), !anyNA(d0$nac10))
ajusta <- \(f, d = d0) glmmTMB::glmmTMB(f, data = d, family = binomial)
coef_de <- \(m, t) summary(m)$coefficients$cond[t, 1:2, drop = FALSE]

# ---- 1. pendiente de ctx por edad y cortes ----
base <- y ~ casa + mes + sexo + edad + edu + rec + (1 | ccaa) + (1 | ccaa:prov)
d0 <- d0 |> mutate(np = as.integer(edad == "18-20"))
ms <- list(comun = ajusta(update(base, . ~ . + ctx)),
           corte_20 = ajusta(update(base, . ~ . + ctx + ctx:np)),
           corte_24 = ajusta(update(base, . ~ . + ctx + ctx:j24)),
           por_edad = ajusta(update(base, . ~ . + ctx:edad)))
out$aic_cortes <- tibble(modelo = names(ms), dAIC = sapply(ms, AIC) - AIC(ms$comun))
cf <- summary(ms$por_edad)$coefficients$cond
rn <- rownames(cf)[grepl("ctx", rownames(cf))]
out$pendiente_edad <- tibble(edad = sub(".*edad", "", sub(":ctx", "", rn)), b = cf[rn, 1], ee = cf[rn, 2])
print(out$aic_cortes); print(out$pendiente_edad)

# ---- 2. lengua y % nacionalista con ctx x 18-24 ----
f_ctx <- update(base, . ~ . + ctx + jctx)
m0 <- ajusta(f_ctx)
ml <- ajusta(update(f_ctx, . ~ . + jlp))
mn <- ajusta(update(f_ctx, . ~ . + jnac))
regionales <- c("ERC", "JUNTS", "BILDU", "PNV", "BNG", "CCA", "AA", "UPN")
d_sr <- filter(d0, !as.character(voto_sim) %in% regionales)
ml_sr <- ajusta(update(f_ctx, . ~ . + jlp), d_sr)
out$lengua <- bind_rows(
  tibble(prueba = "lengua x 18-24", muestra = "todos", b = coef_de(ml, "jlp")[1], ee = coef_de(ml, "jlp")[2], dAIC = AIC(ml) - AIC(m0)),
  tibble(prueba = "% nacionalista x 18-24 (por 10 pts)", muestra = "todos", b = coef_de(mn, "jnac")[1], ee = coef_de(mn, "jnac")[2], dAIC = AIC(mn) - AIC(m0)),
  tibble(prueba = "lengua x 18-24", muestra = "sin votantes de regionales", b = coef_de(ml_sr, "jlp")[1], ee = coef_de(ml_sr, "jlp")[2], dAIC = NA_real_))
out$cor_ctx_nac <- cor(d0$ctx, d0$nac10)
print(out$lengua); cat("cor(ctx, % nacionalista):", round(out$cor_ctx_nac, 2), "\n")

# ---- 3. dentro de muestra con np24 ----
d <- here::here("2026/11/mrp-multiencuesta/completo/datos")
x <- readRDS(file.path(d, "standata_voto_seg_semilla_mn_lr_np24.rds")); dat <- x$datos; lv <- x$lv
voto_lv <- as.character(lv$voto); J <- length(voto_lv)
lengua <- c("Cataluña", "País Vasco", "Galicia", "Navarra", "Comunitat Valenciana", "Baleares")
ccaa_i <- as.character(lv$ccaa)[dat$ccaa]; edad_i <- as.character(lv$edad)[dat$edad]
# comprobaciones: lpj recalculado de forma independiente
lpj2 <- as.numeric(ccaa_i %in% lengua & edad_i %in% c("18-20", "21-24"))
cat("1. lpj igual al recalculado:", identical(as.numeric(dat$lpj), lpj2), "  filas:", sum(dat$lpj),
    "  entrevistas:", sum(dat$y[dat$lpj == 1, ]), "\n")
print(table(ccaa = ccaa_i[dat$lpj == 1], edad = edad_i[dat$lpj == 1]))
# 2. idx_lp
cat("\n2. idx_lp (1-based):", dat$idx_lp, "->", voto_lv[dat$idx_lp], "\n")
# 3. npz
reticulate::use_virtualenv("~/.virtualenvs/r-mrp-numpyro", required = TRUE)
np <- reticulate::import("numpy", convert = FALSE)
zi <- np$load(file.path(d, "voto_seg_numpyro_semilla_mn_lr_np24.npz"))
gi <- function(k) reticulate::py_to_r(zi$`__getitem__`(k))
cat("   npz: lpj igual:", identical(as.numeric(gi("lpj")), as.numeric(dat$lpj)), "  idx_lp igual:", identical(as.integer(gi("idx_lp")), as.integer(dat$idx_lp)),
    "  ctx igual:", isTRUE(all.equal(unname(gi("ctx")), unname(dat$ctx))), "\n")
z <- np$load(file.path(d, "voto_seg_numpyro_draws_nuts_semilla_mn_lr_np24.npz"))
g <- function(k) reticulate::py_to_r(z$`__getitem__`(k))
bl <- g("b_lp")
cat("   b_lp: dim", dim(bl), "  medianas:", paste(voto_lv, round(apply(bl, 2, median), 3), collapse = " "), "\n")
stopifnot(all(bl[, -dat$idx_lp] == 0), max(abs(rowSums(bl))) < 1e-8)

# 4. ajuste dentro de muestra: filas de 21-24 y 25-34 con provincia y seg conocidos (sin mezcla ni latentes)
fila1 <- dat$fila1; prov1 <- dat$prov1; seg1 <- dat$seg1
S <- fila1[edad_i[fila1] %in% c("21-24", "25-34")]
pS <- prov1[edad_i[fila1] %in% c("21-24", "25-34")]; dS <- as.numeric(seg1[edad_i[fila1] %in% c("21-24", "25-34")] == 1)
set.seed(1); id <- sort(sample(dim(bl)[1], 200)); nd <- length(id)
A <- function(k) { a <- g(k); if (length(dim(a)) == 2) a[id, , drop = FALSE] else a[id, , , drop = FALSE] }
fila <- function(k, idx) A(k)[, idx, , drop = FALSE]
vecd <- function(k) array(A(k), c(nd, 1, J))[, rep(1, length(S)), , drop = FALSE]
rep_d <- function(m) aperm(array(m, c(length(S), J, nd)), c(3, 1, 2))
n_rec <- dat$n_rec
eta_sin_lp <- vecd("alpha") + sweep(vecd("b_mujer"), 2, dat$mujer[S], "*") + fila("a_casa", dat$casa[S]) +
  fila("a_mes", dat$mes[S]) + fila("a_edad", dat$edad[S]) + fila("a_edu", dat$edu[S]) + fila("a_ccaa", dat$ccaa[S]) +
  fila("a_prov", pS) + fila("a_rec", dat$rec[S]) + fila("a_casa_rec", (dat$casa[S] - 1) * n_rec + dat$rec[S]) +
  rep_d(dat$off[S, ]) + rep_d(dat$ctx[S, ]) * vecd("b_np") + rep_d(dat$ctx21[S, ]) * vecd("b_gp") +
  sweep(vecd("b_dud") + fila("a_dud_edad", dat$edad[S]) + fila("a_dud_rec", dat$rec[S]), 2, dS, "*")
lp_term <- sweep(vecd("b_lp"), 2, dat$lpj[S], "*")
sm <- function(e) { e <- e - array(apply(e, 1:2, max), dim(e)); p <- exp(e)
  p[, dat$sin_aa[S] == 1, dat$j_aa] <- 0; p / array(apply(p, 1:2, sum), dim(p)) }
p_con <- apply(sm(eta_sin_lp + lp_term), 2:3, mean); p_sin <- apply(sm(eta_sin_lp), 2:3, mean)
y <- dat$y[S, , drop = FALSE]; n <- rowSums(y); jv <- which(voto_lv == "VOX")
grupo <- paste(ifelse(ccaa_i[S] %in% lengua, "lengua", "sin lengua"), edad_i[S])
cat("\n4. VOX dentro de muestra (%): observado frente a predicho por el ajuste np24 (filas con provincia y seg)\n")
dentro <- (tibble(grupo, n, obs = y[, jv], con = p_con[, jv] * n, sin = p_sin[, jv] * n) |>
  summarise(entrevistas = sum(n), observado = 100 * sum(obs) / sum(n), predicho = 100 * sum(con) / sum(n),
            predicho_sin_b_lp = 100 * sum(sin) / sum(n), .by = grupo) |>
  arrange(grupo))
print(as.data.frame(mutate(dentro, across(where(is.double), \(v) round(v, 1)))), row.names = FALSE)
out$dentro_muestra <- dentro
out$b_lp_mediana <- setNames(apply(bl, 2, median), voto_lv)
saveRDS(out, file.path(d, "problema5_binomiales.rds"))
cat("guardado: completo/datos/problema5_binomiales.rds\n")
