# Voto por provincia: MRP frente al reparto provincial del seguimiento (18 nov 2026, post V).
#
# MRP: posterior_celdas_70<suf>.rds (participación del 70,4 %), votos por provincia =
#   suma de N x participación x reparto de sus celdas; sin BLANCO y renormalizado,
#   porque el seguimiento reparte voto a candidaturas (metodologia/reparto-provincial.qmd:729).
# Seguimiento: prov_voto de 2026/10/full-bayesian/vivo/conjunto_sim.rds (draws x provincia
#   x partido, suma 1), pronóstico para el 29-N. SALF + RESTO = OTROS.
#
# No miden lo mismo (foto de las encuestas de junio-octubre frente a pronóstico con
# tendencia y error histórico). Por eso, además del nivel, se compara la FORMA:
#   forma = % del partido en la provincia / % del partido en España
# con el nacional de cada fuente calculado con los mismos pesos (votantes del MRP por
# provincia). Si las dos fuentes reparten igual entre provincias, las formas coinciden
# aunque el nivel nacional sea distinto.
#
#   MODELO=_semilla_mn_lr_c24_numpyro Rscript 2026/11/mrp-multiencuesta/completo/56_compara_seguimiento.R
# Salida: completo/datos/compara_seguimiento<suf>.rds

pdf(NULL)
suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
})
options(width = 150)
d <- here::here("2026/11/mrp-multiencuesta/completo/datos")
suf <- Sys.getenv("MODELO", "_semilla_mn_gp")
stopifnot(file.exists(file.path(d, paste0("posterior_celdas_70", suf, ".rds"))))
cat("modelo MRP:", suf, "\n")

mapa <- c(PP = "PP", PSOE = "PSOE", VOX = "VOX", SUMAR = "SUMAR", PODEMOS = "PODEMOS",
          ERC = "ERC", JUNTS = "JUNTS", BILDU = "BILDU", PNV = "PNV", BNG = "BNG", CCA = "CC",
          AA = "AA", UPN = "UPN", OTROS = "OTROS")

# ---- MRP ----
ce <- readRDS(file.path(d, paste0("tabla_post", suf, ".rds")))
po <- readRDS(file.path(d, paste0("posterior_celdas_70", suf, ".rds")))
pt <- setdiff(names(po), c("draw", "celda", "part"))
stopifnot(setequal(pt, c(names(mapa), "BLANCO")))
mrp_votos <- po |> inner_join(ce |> select(celda, N, provincia), by = "celda") |>
  summarise(across(all_of(pt), \(p) sum(N * part * p)), .by = c(draw, provincia)) |>
  select(-BLANCO) |>
  pivot_longer(-c(draw, provincia), names_to = "partido", values_to = "votos") |>
  mutate(partido = unname(mapa[partido]))
pesos <- mrp_votos |> summarise(votos = sum(votos), .by = c(draw, provincia)) |>
  summarise(peso = mean(votos), .by = provincia) |> mutate(peso = peso / sum(peso))
mrp <- mrp_votos |> mutate(share = votos / sum(votos), .by = c(draw, provincia)) |> select(-votos)

# ---- seguimiento ----
x <- readRDS(here::here("2026/10/full-bayesian/vivo/conjunto_sim.rds"))
pv <- x$prov_voto
stopifnot(max(abs(apply(pv, 1:2, sum) - 1)) < 1e-8)
dn <- dimnames(pv)
nom_seg <- c(PP = "PP", PSOE = "PSOE", VOX = "VOX", SUMAR = "SUMAR", PODEMOS = "PODEMOS", SALF = "OTROS",
             Junts = "JUNTS", ERC = "ERC", PNV = "PNV", "EH Bildu" = "BILDU", BNG = "BNG", CC = "CC",
             UPN = "UPN", RESTO = "OTROS", AA = "AA")
stopifnot(setequal(dn[[3]], names(nom_seg)), setequal(dn[[2]], unique(ce$provincia)))
set.seed(2026)
ids <- sort(sample(dim(pv)[1], 1000))
seg <- as.data.frame.table(pv[ids, , ], responseName = "share", stringsAsFactors = FALSE) |>
  setNames(c("draw", "provincia", "partido", "share")) |>
  mutate(partido = unname(nom_seg[partido])) |>
  summarise(share = sum(share), .by = c(draw, provincia, partido))

# ---- resumen por fuente: nivel y forma ----
resume <- function(df, fuente) {
  df |> left_join(pesos, by = "provincia") |>
    mutate(nac = sum(share * peso), .by = c(draw, partido)) |>
    mutate(forma = ifelse(nac > 0, share / nac, NA_real_)) |>
    summarise(pct = 100 * mean(share), q5 = 100 * quantile(share, .05), q95 = 100 * quantile(share, .95),
              nac = 100 * mean(nac), forma = mean(forma), .by = c(provincia, partido)) |>
    mutate(fuente = fuente)
}
r <- bind_rows(resume(mrp, "mrp"), resume(seg, "seguimiento"))
w <- r |> pivot_wider(id_cols = c(provincia, partido), names_from = fuente,
                      values_from = c(pct, q5, q95, nac, forma))
stopifnot(nrow(w) == 52 * length(unique(mapa)), !anyNA(w$pct_mrp), !anyNA(w$pct_seguimiento))

principales <- c("PP", "PSOE", "VOX", "SUMAR")
cat("\n== España (voto a candidaturas, %): nivel de cada fuente ==\n")
w |> distinct(partido, nac_mrp, nac_seguimiento) |> filter(nac_mrp > 1 | nac_seguimiento > 1) |>
  arrange(desc(nac_mrp)) |> mutate(across(where(is.double), \(v) round(v, 1))) |>
  as.data.frame() |> print(row.names = FALSE)

cat("\n== Forma provincial (provincia / España), partidos principales ==\n")
cat("cor = correlación entre las 52 formas; dif = |MRP - seguimiento| en puntos tras igualar el nivel nacional\n")
w |> filter(partido %in% principales) |>
  mutate(seg_igualado = pct_seguimiento * nac_mrp / nac_seguimiento) |>
  summarise(cor_forma = cor(forma_mrp, forma_seguimiento),
            dif_mediana = median(abs(pct_mrp - seg_igualado)),
            dif_max = max(abs(pct_mrp - seg_igualado)), .by = partido) |>
  mutate(across(where(is.double), \(v) round(v, 2))) |> as.data.frame() |> print(row.names = FALSE)

cat("\n== Las 12 mayores diferencias (partidos principales, tras igualar el nivel nacional) ==\n")
w |> filter(partido %in% principales) |>
  mutate(seg_igualado = pct_seguimiento * nac_mrp / nac_seguimiento, dif = pct_mrp - seg_igualado) |>
  arrange(desc(abs(dif))) |> head(12) |>
  transmute(provincia, partido, mrp = pct_mrp, seguimiento = pct_seguimiento, seg_igualado, dif,
            ancho_mrp = q95_mrp - q5_mrp) |>
  mutate(across(where(is.double), \(v) round(v, 1))) |> as.data.frame() |> print(row.names = FALSE)

cat("\n== Partidos regionales en su territorio (%, sin igualar) ==\n")
w |> filter(partido %in% c("ERC", "JUNTS", "BILDU", "PNV", "BNG", "CC", "UPN", "AA"), pct_mrp > 3 | pct_seguimiento > 3) |>
  transmute(provincia, partido, mrp = pct_mrp, seguimiento = pct_seguimiento, dif = pct_mrp - pct_seguimiento) |>
  arrange(partido, provincia) |> mutate(across(where(is.double), \(v) round(v, 1))) |>
  as.data.frame() |> print(row.names = FALSE)

gan <- w |> mutate(p = ifelse(provincia == "Navarra" & partido %in% c("PP", "UPN"), "UPN+PP", partido)) |>
  summarise(mrp = sum(pct_mrp), seg = sum(pct_seguimiento), .by = c(provincia, p)) |>
  summarise(g_mrp = p[which.max(mrp)], g_seg = p[which.max(seg)], .by = provincia)
cat("\nprovincias con el mismo ganador:", sum(gan$g_mrp == gan$g_seg), "de", nrow(gan), "\n")
print(as.data.frame(filter(gan, g_mrp != g_seg)), row.names = FALSE)

saveRDS(list(modelo = suf, comparacion = w, ganador = gan), file.path(d, paste0("compara_seguimiento", suf, ".rds")))
cat("\nguardado: completo/datos/compara_seguimiento", suf, ".rds\n", sep = "")
