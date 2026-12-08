# ¿Dónde borra la semilla multinivel un patrón de edad regional del recuerdo?
#
# Para cada CCAA y partido, gradiente de edad del recuerdo del 23-J:
#   g = logit(cuota en 65+) - logit(cuota en 21-34)
# cuota = % del partido entre quienes recuerdan voto a partido, OTROS o BLANCO
# (fuera ABST y NO_PODIA, y los 18-20, que no podían votar en 2023).
# Desviación regional: d = g_ccaa - g_nacional (en logit).
#
# Fuentes: encuestas (encuestas_completo.rds, recuerdo declarado, sin ponderar),
# tabla publicada (tabla_post.rds) y tabla con semilla multinivel
# (tabla_post_semilla_mn.rds). Error estándar de d en las encuestas por el
# método delta: sqrt(sum 1/(n p (1-p))) en los dos tramos de la CCAA (se ignora
# el error del nacional, mucho menor).
#
# Señal: |z| = |d_enc / ee| >= 2 y la tabla multinivel recoge menos de la mitad
# de esa desviación (d_mn / d_enc < 0,5).
#
#   Rscript 2026/11/mrp-multiencuesta/completo/43_gradiente_edad_ccaa.R

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
})
options(width = 170)
dir_completo <- here::here("2026/11/mrp-multiencuesta/completo/datos")

tramo_de <- function(edad) case_when(edad %in% c("21-24", "25-34") ~ "joven",
                                     edad == "65+" ~ "mayor", .default = NA_character_)
fuera <- c("ABST", "NO_PODIA")

enc <- readRDS(file.path(dir_completo, "encuestas_completo.rds")) |>
  filter(!is.na(rec), !is.na(edad), !is.na(ccaa), !(rec %in% fuera)) |>
  transmute(ccaa = as.character(ccaa), tramo = tramo_de(as.character(edad)),
            rec = as.character(rec), w = 1) |>
  filter(!is.na(tramo))
tabla <- function(f) readRDS(file.path(dir_completo, f)) |>
  filter(!(rec %in% fuera)) |>
  transmute(ccaa, tramo = tramo_de(as.character(edad)), rec = as.character(rec), w = N) |>
  filter(!is.na(tramo))

# cuotas por CCAA (y nacional) y tramo; n = entrevistas (solo cuenta en encuestas)
cuotas <- function(d) {
  por <- bind_rows(d, mutate(d, ccaa = "ESPAÑA")) |>
    summarise(w = sum(w), n = n(), .by = c(ccaa, tramo, rec)) |>
    complete(nesting(ccaa), tramo, rec, fill = list(w = 0, n = 0L)) |>
    mutate(p = w / sum(w), n_tramo = sum(n), .by = c(ccaa, tramo))
  stopifnot(all(abs(summarise(por, s = sum(p), .by = c(ccaa, tramo))$s - 1) < 1e-9))
  por
}
gradiente <- function(cu) {
  cu |>
    select(ccaa, rec, tramo, p, n_tramo) |>
    pivot_wider(names_from = tramo, values_from = c(p, n_tramo)) |>
    mutate(g = qlogis(p_mayor) - qlogis(p_joven),
           ee = sqrt(1 / (n_tramo_mayor * p_mayor * (1 - p_mayor)) +
                       1 / (n_tramo_joven * p_joven * (1 - p_joven)))) |>
    left_join(cu |> filter(ccaa == "ESPAÑA") |> select(rec, tramo, p) |>
                pivot_wider(names_from = tramo, values_from = p, names_prefix = "nac_") |>
                mutate(g_nac = qlogis(nac_mayor) - qlogis(nac_joven)) |> select(rec, g_nac),
              by = "rec") |>
    mutate(d = g - g_nac) |>
    filter(ccaa != "ESPAÑA")
}

g_enc <- gradiente(cuotas(enc))
g_pub <- gradiente(cuotas(tabla("tabla_post.rds"))) |> select(ccaa, rec, d_pub = d)
g_mn <- gradiente(cuotas(tabla("tabla_post_semilla_mn.rds"))) |> select(ccaa, rec, d_mn = d)

res <- g_enc |>
  # partidos con algo de peso en la CCAA (>= 3 % en algún tramo de las encuestas y
  # al menos 15 entrevistas en cada tramo), para que el logit no explote
  filter(pmax(p_mayor, p_joven) >= 0.03, p_mayor * n_tramo_mayor >= 15,
         p_joven * n_tramo_joven >= 15) |>
  inner_join(g_pub, by = c("ccaa", "rec")) |>
  inner_join(g_mn, by = c("ccaa", "rec")) |>
  transmute(ccaa, rec, n_joven = n_tramo_joven, n_mayor = n_tramo_mayor,
            pct_joven = 100 * p_joven, pct_mayor = 100 * p_mayor,
            d_enc = d, z = d / ee, d_pub, d_mn, recoge_mn = d_mn / d_enc)
stopifnot(!anyNA(res$z), all(is.finite(res$d_mn)))

cat("== desviaciones regionales del gradiente de edad con |z| >= 2 (encuestas) ==\n")
cat("d en logit (65+ frente a 21-34, menos el nacional); recoge_mn = d_mn / d_enc\n\n")
print(res |> filter(abs(z) >= 2) |> arrange(desc(abs(z))) |>
        mutate(across(where(is.double), ~ round(.x, 2))) |> as.data.frame(), row.names = FALSE)

cat("\n== resumen ==\n")
print(res |> summarise(pares = n(), con_z2 = sum(abs(z) >= 2),
                       mn_recoge_menos_mitad = sum(abs(z) >= 2 & recoge_mn < 0.5),
                       pub_recoge_menos_mitad = sum(abs(z) >= 2 & d_pub / d_enc < 0.5)))
cat("esperado por azar con |z| >= 2: ~", round(0.046 * nrow(res), 1), "de", nrow(res), "\n")
saveRDS(res, file.path(dir_completo, "gradiente_edad_ccaa.rds"))
