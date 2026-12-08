# El postelectoral del CIS de las generales de 2023 (estudio 3420, sep 2023,
# n = 10.101) como prueba externa (16 nov 2026). Ninguna tabla lo ha usado.
#
#   1. Validación de las tablas de postestratificación: log P_tabla(recuerdo |
#      provincia, sexo, edad, estudios) de cada entrevista del 3420 (como 38 y 44).
#      Tablas: publicada (semilla ccaa), multinivel estimada (mn_completo) y
#      multinivel con sd(rec:ccaa:tramo) fijada en 0,10 y 0,15.
#   2. Patrón de edad por comunidad del recuerdo (como 43) con el 3420, frente a
#      las encuestas de 2026 (43) y a los municipios (46).
#
# Recodificación como lee_cis() de 01_armoniza.R: RECUERDO1 (recuerdo del 23-J);
# "No votó" = ABST; blanco, nulo y "no recuerda" a OTROS (como en los barómetros);
# N.C. fuera. Partidos regionales fuera de su territorio a OTROS.
# Edad: las tablas son de 2026; a la edad del 3420 se le suman 3 años (quien tenía
# 18 en 2023 tiene 21 en 2026). No hay 18-20 en el 3420.
#
# Salida: completo/datos/cis3420.rds
#
#   Rscript 2026/11/mrp-multiencuesta/completo/47_cis3420.R   (~2 min)

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(haven)
  library(mipfp)
  library(parallel)
})
options(width = 160)
dir_proy <- here::here("2026/11/mrp-multiencuesta")
dir_datos <- file.path(dir_proy, "datos")
dir_completo <- file.path(dir_proy, "completo", "datos")
source(file.path(dir_proy, "00_partidos.R"))
source(file.path(dir_proy, "semilla_multinivel.R"))

# ---- 0. El 3420 armonizado ---------------------------------------------------------

actual <- readRDS(file.path(dir_datos, "tabla_post_prov.rds"))
dn <- dimnames(actual)
prov_ccaa <- readRDS(file.path(dir_datos, "prov_ccaa.rds"))
ccaa_fila <- as.character(prov_ccaa$ccaa[match(dn$prov, prov_ccaa$prov)])
edu_cis <- function(nivel) case_when(
  grepl("^Menos de 5|^Educación Primaria|^F.P. Básica|^FP Básica|^Educación secundaria", nivel) ~ "baja",
  grepl("^FP de Grado Medio|^Bachillerato", nivel) ~ "media",
  grepl("^FP de Grado Superior|^Arquitectura|^Diplomatura|^Grado|^Licenciatura|^Máster|^Doctorado|^Títulos propios", nivel) ~ "alta",
  .default = NA_character_)
tramo_edad <- function(edad) cut(edad, c(18, 21, 25, 35, 45, 55, 65, Inf), dn$edad, right = FALSE)

raw <- read_sav(here::here("descargas/MD3420/3420.sav"))
r1 <- as.character(as_factor(raw$RECUERDO1))
c3420 <- tibble(
  prov = as.character(as.integer(raw$PROV)),
  sexo = as.character(as_factor(raw$SEXO)),
  edad_2023 = as.numeric(raw$EDAD),
  edu = edu_cis(as.character(as_factor(raw$NIVELESTENTREV))),
  peso = as.numeric(raw$PESO),
  rec = case_when(r1 == "No votó" ~ "ABST",
                  r1 %in% c("N.C.", "No tenía edad", "No tenía derecho a voto") | is.na(r1) ~ NA_character_,
                  .default = recod_cis_partido(r1, no_validos = c("N.C.", "N.R.", "N.P."), aa = FALSE))
) |>
  mutate(ccaa = ccaa_fila[match(prov, dn$prov)],
         rec = ifelse(!is.na(rec) & !(rec %in% c("ABST", "OTROS")) & !se_presenta(rec, ccaa), "OTROS", rec),
         edad = as.character(tramo_edad(edad_2023 + 3)),
         sexo = ifelse(sexo == "Hombre", "H", ifelse(sexo == "Mujer", "M", NA)))
cat("3420: entrevistas", nrow(c3420), "\n")
print(table(c3420$rec, useNA = "ifany"))
stopifnot(all(na.omit(c3420$rec) %in% dn$rec), all(na.omit(c3420$prov) %in% dn$prov),
          all(na.omit(c3420$sexo) %in% dn$sexo), all(na.omit(c3420$edu) %in% dn$edu),
          !anyNA(c3420$ccaa))
test <- c3420 |> filter(!is.na(rec), !is.na(sexo), !is.na(edu), !is.na(edad)) |> mutate(id = row_number())
cat("con recuerdo, sexo, edad y estudios:", nrow(test), "\n")

# ---- 1. Tablas a comparar ----------------------------------------------------------

tg <- readRDS(file.path(dir_datos, "targets_prov.rds"))
t1 <- xtabs(N ~ prov + sexo + edad + edu, tg$pob_prov)
t2 <- xtabs(N ~ prov + rec, tg$rec_prov)
sem_cis <- readRDS(file.path(dir_datos, "encuestas.rds")) |>
  filter(casa == "CIS", !is.na(prov), !is.na(sexo), !is.na(edad), !is.na(edu), !is.na(rec)) |>
  mutate(prov = factor(prov, levels = dn$prov))
stopifnot(nrow(sem_cis) == 15540)
construye_mn <- function(sd_fija) { # como 02 / 44, semilla multinivel completa
  p_mn <- p_rec_multinivel(sem_cis, sort(unique(ccaa_fila)), dn$sexo, dn$edad, dn$edu, dn$rec,
                           territorio, modelo = "completo", sd_fija = sd_fija)
  semilla <- array(as.vector(t1), dim(actual), dn) * array(p_mn[ccaa_fila, , , , ], dim(actual), dn)
  i18 <- which(dn$edad == "18-20"); inp <- which(dn$rec == "NO_PODIA")
  semilla[, , i18, , -inp] <- 0
  semilla[, , -i18, , inp] <- 0
  for (p in intersect(names(territorio), dn$rec)) semilla[!ccaa_fila %in% territorio[[p]], , , , p] <- 0
  Ipfp(seed = semilla / sum(semilla), target.list = list(c(1, 2, 3, 4), c(1, 5)),
       target.data = list(t1 / sum(t1), t2 / sum(t2)), iter = 1000, tol = 1e-10, print = FALSE)$x.hat * sum(t1)
}
fijas <- mclapply(list(c("rec:ccaa:tramo" = 0.10), c("rec:ccaa:tramo" = 0.15)), construye_mn, mc.cores = 2)
stopifnot(!vapply(fijas, inherits, logical(1), "try-error"))
tablas <- list(
  "publicada (ccaa)" = actual,
  "mn estimada" = readRDS(file.path(dir_datos, "tabla_post_prov_semilla_mn_completo.rds")),
  "mn sd 0,10" = fijas[[1]],
  "mn sd 0,15" = fijas[[2]])
for (k in names(tablas)) stopifnot(identical(dimnames(tablas[[k]]), dn),
                                   max(abs(apply(tablas[[k]], c(1, 5), sum) - t2)) < 1e-3)

# ---- 2. Validación: log P(recuerdo | celda) -------------------------------------
puntua <- function(tab) {
  p_celda <- tab / as.vector(apply(tab, 1:4, sum))
  ix <- cbind(match(test$prov, dn$prov), match(test$sexo, dn$sexo), match(test$edad, dn$edad),
              match(test$edu, dn$edu), match(test$rec, dn$rec))
  p <- p_celda[ix]
  sin_abst <- tab[, , , , !dn$rec %in% c("ABST", "NO_PODIA")]
  pp <- (sin_abst / as.vector(apply(sin_abst, 1:4, sum)))[ix[test$rec != "ABST", , drop = FALSE]]
  list(log_p = log(p), log_p_part = log(pp))
}
pts <- lapply(tablas, puntua)
# VOX no se presentó en Santa Cruz de Tenerife el 23-J: quien lo recuerda allí tiene
# probabilidad 0 en todas las tablas. Se quitan esas entrevistas (las mismas en todas).
malo <- !is.finite(pts[[1]]$log_p)
stopifnot(all(sapply(pts, function(x) identical(!is.finite(x$log_p), malo))),
          all(test$prov[malo] == "38" & test$rec[malo] == "VOX"))
cat("excluidas: recuerdan VOX en Santa Cruz de Tenerife:", sum(malo), "\n")
malo_p <- malo[test$rec != "ABST"]
test <- test[!malo, ]
pts <- lapply(pts, function(x) list(log_p = x$log_p[!malo], log_p_part = x$log_p_part[!malo_p]))
stopifnot(all(sapply(pts, function(x) all(is.finite(x$log_p)) && all(is.finite(x$log_p_part)))))
ref <- pts[["mn estimada"]]
w_all <- test$peso
w_par <- test$peso[test$rec != "ABST"]
val <- bind_rows(lapply(names(pts), function(k) {
  d1 <- pts[[k]]$log_p - ref$log_p
  d2 <- pts[[k]]$log_p_part - ref$log_p_part
  tibble(tabla = k,
         dif_todo = mean(d1), ee_todo = sd(d1) / sqrt(length(d1)),
         dif_todo_peso = weighted.mean(d1, w_all),
         dif_partidos = mean(d2), ee_partidos = sd(d2) / sqrt(length(d2)),
         dif_galicia = mean(d1[test$ccaa == "Galicia"]))
}))
cat("\n== 1. validación con el 3420: log P(recuerdo | celda), diferencia pareada con la mn estimada (nats por entrevista; + es mejor) ==\n")
print(as.data.frame(val |> mutate(across(where(is.double), ~ round(.x, 4)))), row.names = FALSE)

# ---- 3. Patrón de edad por comunidad (como 43) ---------------------------------
tramo2 <- function(e) case_when(e %in% c("21-24", "25-34") ~ "joven", e == "65+" ~ "mayor")
g3420 <- c3420 |>
  filter(!is.na(rec), !rec %in% c("ABST", "NO_PODIA"), !is.na(edad)) |>
  mutate(tramo = tramo2(edad)) |>
  filter(!is.na(tramo))
cuotas <- bind_rows(g3420, mutate(g3420, ccaa = "ESPAÑA")) |>
  count(ccaa, tramo, rec) |>
  complete(nesting(ccaa), tramo, rec, fill = list(n = 0L)) |>
  mutate(p = n / sum(n), n_tramo = sum(n), .by = c(ccaa, tramo))
gr <- cuotas |>
  select(ccaa, rec, tramo, p, n_tramo) |>
  pivot_wider(names_from = tramo, values_from = c(p, n_tramo)) |>
  mutate(g = qlogis(p_mayor) - qlogis(p_joven),
         ee = sqrt(1 / (n_tramo_mayor * p_mayor * (1 - p_mayor)) + 1 / (n_tramo_joven * p_joven * (1 - p_joven))))
gr <- gr |> filter(ccaa != "ESPAÑA") |>
  left_join(gr |> filter(ccaa == "ESPAÑA") |> select(rec, g_nac = g), by = "rec") |>
  mutate(d_3420 = g - g_nac, z_3420 = d_3420 / ee)

g43 <- readRDS(file.path(dir_completo, "gradiente_edad_ccaa.rds")) |> select(ccaa, rec, d_enc)
g46 <- readRDS(file.path(dir_completo, "ecologico_edad_municipios.rds"))$res |>
  filter(ccaa != "ESPAÑA") |> select(ccaa, rec = partido, d_mun = desv)
cmp <- gr |> filter(is.finite(d_3420)) |> select(ccaa, rec, d_3420, z_3420) |>
  inner_join(g43, by = c("ccaa", "rec"))
cat("\n== 2. desviación regional del gradiente de edad: 3420 (2023) frente a encuestas de 2026 (43) ==\n")
cat("pares:", nrow(cmp), " correlación:", round(cor(cmp$d_3420, cmp$d_enc), 2),
    " mismo signo:", sum(sign(cmp$d_3420) == sign(cmp$d_enc)), "de", nrow(cmp), "\n")
c3 <- inner_join(cmp, g46, by = c("ccaa", "rec"))
cat("con municipios (46), PP/PSOE/VOX: pares", nrow(c3), " cor(3420, municipios):", round(cor(c3$d_3420, c3$d_mun), 2),
    " cor(2026, municipios):", round(cor(c3$d_enc, c3$d_mun), 2), "\n")
cat("\nGalicia:\n")
print(as.data.frame(c3 |> filter(ccaa == "Galicia") |> mutate(across(where(is.double), ~ round(.x, 2)))), row.names = FALSE)
gal <- g3420 |> filter(ccaa == "Galicia" | TRUE) |>
  mutate(zona = ifelse(ccaa == "Galicia", "Galicia", "Resto")) |>
  summarise(n = n(), pp = sum(rec == "PP"), psoe = sum(rec == "PSOE"), .by = c(zona, tramo)) |>
  mutate(cociente_pp_psoe = round(pp / psoe, 2)) |> arrange(zona, tramo)
cat("\ncociente PP/PSOE del recuerdo en el 3420 (sin ponderar):\n")
print(as.data.frame(gal), row.names = FALSE)

saveRDS(list(validacion = val, gradiente = gr, comparacion = c3, galicia = gal),
        file.path(dir_completo, "cis3420.rds"))
