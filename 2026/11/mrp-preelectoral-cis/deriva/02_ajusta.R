# Modelo de la deriva del recuerdo (deriva.stan) con la serie de 01_serie.R (2 dic 2026).
# Ajusta con todos los estudios menos el 3584 y predice la deriva en la fecha del 3584.
# Comprobación: la cuota declarada que predice para el 3584 frente a la observada.
#
# Opciones (variables de entorno):
#   SIN_3420=1  quita el postelectoral (sensibilidad: su diseño no es el de un barómetro).
#   OBJETIVO=3582 (3 dic 2026): estudio que se quiere corregir. Sale del ajuste (junto con
#               el 3584) y la deriva se predice en su fecha. Por defecto, 3584.
# Salidas (sufijo _sin3420 con SIN_3420=1; _obj<estudio> si OBJETIVO no es 3584), en deriva/datos/:
#   deriva_fit.rds    draws de s, sigma, tau, d (rejilla), d_pred, p_decl_pred, p_sel
#   deriva_prior.rds  resumen por bloque para usar como prior en el MRP
# Figura: deriva/deriva_bloques[_sin3420].png
#
#   Rscript 2026/11/mrp-preelectoral-cis/deriva/02_ajusta.R

library(dplyr)
library(cmdstanr)
library(ggplot2)

dir_r <- here::here("2026/11/mrp-preelectoral-cis/deriva")
sin3420 <- Sys.getenv("SIN_3420", "0") == "1"
objetivo <- Sys.getenv("OBJETIVO", "3584")
suf <- paste0(if (sin3420) "_sin3420" else "", if (objetivo != "3584") paste0("_obj", objetivo) else "")

serie <- readRDS(file.path(dir_r, "datos/serie_bloques.rds"))
# 23-J nacional, población con recuerdo (targets del multiencuesta): 0,720 y 0,273
rp <- readRDS(here::here("2026/11/mrp-multiencuesta/datos/targets_prov.rds"))$rec_prov
t23 <- tapply(rp$N, as.character(rp$rec), sum)
p23 <- c(izq = t23[["PSOE"]] / (t23[["PSOE"]] + t23[["SUMAR"]]),
         der = t23[["VOX"]] / (t23[["PP"]] + t23[["VOX"]]))
stopifnot(abs(p23[["izq"]] - 0.720) < 0.002, abs(p23[["der"]] - 0.273) < 0.002)

bloques <- c("izq", "der")
stopifnot(objetivo %in% serie$estudio)
aj <- serie |> filter(tipo != "preelectoral", estudio != objetivo, !(sin3420 & estudio == "3420"))
cat("objetivo:", objetivo, " estudios en el ajuste:", n_distinct(aj$estudio), "\n")
ancho <- function(v) {
  aj |> select(estudio, meses, bloque, all_of(v)) |>
    tidyr::pivot_wider(names_from = bloque, values_from = all_of(v)) |>
    arrange(meses)
}
Y <- ancho("lg"); SE <- ancho("se")
stopifnot(identical(Y$estudio, SE$estudio), !anyNA(Y), !anyNA(SE))

pre <- serie |> filter(estudio == objetivo)
stopifnot(nrow(pre) == 2)
t_pred <- unique(pre$meses)
M <- ceiling(max(c(Y$meses, t_pred))) + 1 # meses 0..M-1
rej <- function(t) list(m0 = floor(t) + 1L, w = t - floor(t))
rk <- rej(Y$meses); rp_ <- rej(t_pred)

datos <- list(
  K = nrow(Y), M = M, m0 = rk$m0, m1 = rk$m0 + 1L, w = rk$w,
  y = as.matrix(Y[, bloques]), se = as.matrix(SE[, bloques]),
  L = qlogis(unname(p23[bloques])),
  sd_s = 0.5, sd_sigma = 0.1, sd_tau = 0.1,
  m0_pred = rp_$m0, w_pred = rp_$w
)
stopifnot(all(datos$m1 <= M), datos$m0_pred + 1 <= M)

mod <- cmdstan_model(file.path(dir_r, "deriva.stan"))
fit <- mod$sample(data = datos, chains = 4, parallel_chains = 4, iter_warmup = 1000,
                  iter_sampling = 1000, adapt_delta = 0.95, seed = 20261202, refresh = 0)
diag <- fit$diagnostic_summary()
cat("divergencias:", sum(diag$num_divergent), " max treedepth:", sum(diag$num_max_treedepth), "\n")
res <- fit$summary(c("s", "sigma", "tau", "d_pred", "p_decl_pred", "p_sel"))
cat("Rhat max:", round(max(res$rhat), 3), " ESS bulk min:", round(min(res$ess_bulk)), "\n")
stopifnot(max(res$rhat) < 1.01)

dr <- posterior::as_draws_df(fit$draws(c("s", "sigma", "tau", "d", "d_pred", "p_decl_pred", "p_sel")))
q <- function(x) c(media = mean(x), q05 = unname(quantile(x, 0.05)), q95 = unname(quantile(x, 0.95)))

# resumen por bloque
prior <- lapply(seq_along(bloques), function(b) {
  dp <- dr[[sprintf("d_pred[%d]", b)]]
  obs <- pre |> filter(bloque == bloques[b])
  tibble(
    bloque = bloques[b],
    p_23j = p23[[bloques[b]]],
    p_sel = mean(dr[[sprintf("p_sel[%d]", b)]]),          # sin mal recuerdo
    p_decl_pred = mean(dr[[sprintf("p_decl_pred[%d]", b)]]),
    p_decl_q05 = q(dr[[sprintf("p_decl_pred[%d]", b)]])[["q05"]],
    p_decl_q95 = q(dr[[sprintf("p_decl_pred[%d]", b)]])[["q95"]],
    p_obs = obs$p, # cuota declarada en el estudio objetivo (antes p_3584)
    s_sd = sd(dr[[sprintf("s[%d]", b)]]),
    s = mean(dr[[sprintf("s[%d]", b)]]),
    d = mean(dp), sd_d = sd(dp),
    sigma = mean(dr[[sprintf("sigma[%d]", b)]]),
    tau = mean(dr[[sprintf("tau[%d]", b)]])
  )
}) |> bind_rows()
stopifnot(nrow(prior) == 2, !anyNA(prior))

cat("\n== resumen (cuotas en %, s y d en logit) ==\n")
print(prior |> mutate(across(starts_with("p_"), \(x) round(100 * x, 1)),
                      across(c(s, d, sd_d, sigma, tau), \(x) round(x, 3))) |> as.data.frame(),
      row.names = FALSE)

# curva: cuota declarada esperada por mes (sin ruido entre estudios)
curva <- lapply(seq_along(bloques), function(b) {
  sb <- dr[[sprintf("s[%d]", b)]]
  lapply(seq_len(M), function(m) {
    v <- plogis(qlogis(p23[[bloques[b]]]) + sb + dr[[sprintf("d[%d,%d]", m, b)]])
    tibble(bloque = bloques[b], meses = m - 1, media = mean(v),
           q05 = quantile(v, 0.05), q95 = quantile(v, 0.95))
  }) |> bind_rows()
}) |> bind_rows()

etq <- c(izq = "PSOE / (PSOE + Sumar)", der = "VOX / (PP + VOX)")
g <- ggplot(curva, aes(meses)) +
  geom_ribbon(aes(ymin = 100 * q05, ymax = 100 * q95), fill = "grey80") +
  geom_line(aes(y = 100 * media)) +
  geom_hline(data = tibble(bloque = bloques, v = 100 * unname(p23[bloques])),
             aes(yintercept = v), linetype = 2) +
  geom_pointrange(data = serie |> filter(!(sin3420 & estudio == "3420")),
                  aes(y = 100 * p, ymin = 100 * plogis(lg - 2 * se), ymax = 100 * plogis(lg + 2 * se),
                      colour = tipo), size = 0.25) +
  facet_wrap(~bloque, scales = "free_y", labeller = as_labeller(etq)) +
  labs(x = "Meses desde el 23-J", y = "Cuota declarada en el bloque (%)", colour = NULL,
       title = "Recuerdo del 23-J en los estudios del CIS",
       subtitle = "Línea discontinua: resultado del 23-J. Banda: 90 % de la curva del modelo") +
  theme_minimal() + theme(legend.position = "bottom")
ggsave(file.path(dir_r, sprintf("deriva_bloques%s.png", suf)), g, width = 8.88, height = 5, dpi = 150)

saveRDS(dr, file.path(dir_r, sprintf("datos/deriva_fit%s.rds", suf)))
saveRDS(prior, file.path(dir_r, sprintf("datos/deriva_prior%s.rds", suf)))
cat(sprintf("guardado deriva/datos/deriva_fit%s.rds, deriva_prior%s.rds y deriva_bloques%s.png\n", suf, suf, suf))
