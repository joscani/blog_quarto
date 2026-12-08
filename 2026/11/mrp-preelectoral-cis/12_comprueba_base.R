# Comprobación independiente de 08_postestrat.R (modelo base, 3584), sin el modelo
# de voto: proporciones brutas por recuerdo [x tramo] x población de la tabla.
#   Rscript 2026/11/mrp-preelectoral-cis/12_comprueba_base.R
suppressMessages({library(dplyr); library(tidyr)})
dir_datos <- "2026/11/mrp-preelectoral-cis/datos"
source("2026/11/mrp-preelectoral-cis/00_partidos.R")
d <- readRDS(file.path(dir_datos, "micro_3584.rds"))
post <- readRDS(file.path(dir_datos, "postestrat_3584_ideol_nuts.rds"))
res <- readr::read_csv(file.path(dir_datos, "escanos_3584_ideol_nuts.csv"), show_col_types = FALSE)
pob <- readRDS(file.path(dir_datos, "participacion_3584_ideol.rds"))
lv <- partidos_29n

# 1. El voto por provincia suma 1 en cada draw; escaños 350
v <- post$voto[[format(0.704)]]
if (is.null(v)) v <- post$voto[[2]]
stopifnot(max(abs(apply(v, 1:2, sum) - 1)) < 1e-8)
base <- res |> filter(participacion == 0.704)
stopifnot(abs(sum(base$voto_media) - 100) < 1e-6)

# 2. Participación calibrada
del <- uniroot(function(x) sum(pob$N * plogis(qlogis(pob$pi) + x)) / sum(pob$N) - 0.704, c(-10, 10), tol = 1e-10)$root
pob$w <- pob$N * plogis(qlogis(pob$pi) + del)
stopifnot(abs(sum(pob$w) / sum(pob$N) - 0.704) < 1e-6)

x <- d |> filter(!is.na(voto_sim), !is.na(rec), !is.na(ideol3))
pct <- function(t) 100 * t / sum(t)
muestra <- pct(table(x$voto_sim)[lv])
W <- function(col, w) { t <- xtabs(reformulate(col, w), pob); t / sum(t) }
# solo recuerdo, toda la población; solo recuerdo, votantes; recuerdo x tramo, votantes
p_rec <- prop.table(table(x$rec, x$voto_sim), 1)[, lv]
n_rec <- W("rec", "N")[rownames(p_rec)]; w_rec <- W("rec", "w")[rownames(p_rec)]
a <- 100 * colSums(p_rec * as.vector(n_rec)); b <- 100 * colSums(p_rec * as.vector(w_rec))
p_rt <- prop.table(table(paste(x$rec, x$ideol3), x$voto_sim), 1)[, lv]
pob$rt <- paste(pob$rec, pob$ideol3)
w_rt <- W("rt", "w")
falta <- setdiff(names(w_rt), rownames(p_rt)); if (length(falta)) cat("grupos sin muestra:", falta, "\n")
w_rt <- w_rt[intersect(names(w_rt), rownames(p_rt))]
cc <- 100 * colSums(p_rt[names(w_rt), ] * as.vector(w_rt / sum(w_rt)))
cis <- readr::read_csv(file.path(dir_datos, "cis_publicado_nacional.csv"), show_col_types = FALSE)
out <- tibble(partido = lv, muestra = as.vector(muestra), rec_todos = a, rec_votantes = b,
              rec_tramo_vot = cc, mrp = base$voto_media[match(lv, base$partido)],
              cis = cis$estimacion[match(lv, cis$candidatura)])
print(out |> mutate(across(-partido, ~ round(.x, 1))) |> filter(partido %in% c("PSOE","PP","VOX","FA","PODEMOS","ERC","OTROS","SALF")), n = 20)
stopifnot(max(abs(out$mrp - out$rec_tramo_vot)) < 1.5)
cat("OK: el MRP difiere menos de 1,5 puntos del cálculo bruto por recuerdo x tramo\n")

cat("\ntransferencia bruta por recuerdo (% fila; n sin ponderar)\n")
k <- c("PP", "PSOE", "VOX", "SUMAR", "ABST", "NO_PODIA", "OTROS")
print(cbind(round(100 * p_rec[k, c("PSOE", "PP", "VOX", "FA", "SALF", "OTROS", "BLANCO")], 1), n = as.vector(table(x$rec)[k])))
cat("\nvotantes por recuerdo (%):\n"); print(round(100 * w_rec[k], 1))
cat("% de cada recuerdo en la población / en votantes / en la muestra\n")
print(round(rbind(pob = 100 * n_rec[k], vot = 100 * w_rec[k], muestra = pct(table(x$rec))[k]), 1))

esc <- post$escanos[[2]]; dimnames(esc)[[3]] <- lv
if (length(dim(esc)) == 3) {
  ppvox <- apply(esc[, , c("PP", "VOX")], 2, sum)
  cat("\nPP+VOX escaños: p05/p50/p95", quantile(ppvox, c(.05, .5, .95)), " mín", min(ppvox), "\n")
}

# Descomposición de la subida de VOX entre la muestra y los votantes (recuerdo solo).
# Los pesos suman 100 en los dos lados: lo que aporta cambiar el peso de un recuerdo
# es dif. de pesos x (transferencia - media de la muestra), no dif. x transferencia.
pm <- as.vector(prop.table(table(x$rec))[rownames(p_rec)])
dw <- as.vector(w_rec) - pm
pv <- p_rec[, "VOX"]
media_vox <- sum(pm * pv)
aporta <- 100 * dw * (pv - media_vox)
stopifnot(abs(sum(dw)) < 1e-9, abs(sum(aporta) - (b["VOX"] - 100 * media_vox)) < 1e-6)
cat("\nVOX: muestra", round(100 * media_vox, 2), " votantes por recuerdo", round(b["VOX"], 2), "\n")
print(tibble(rec = rownames(p_rec), muestra = round(100 * pm, 1), votantes = round(100 * as.vector(w_rec), 1),
             a_vox = round(100 * pv, 1), aporta = round(aporta, 2)) |> arrange(desc(abs(aporta))), n = 14)
