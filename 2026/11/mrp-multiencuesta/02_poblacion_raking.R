# Población y raking: de la encuesta unida a la tabla de postestratificación.
#
#   1. Targets por provincia:
#      T1: provincia x sexo x edad x estudios (Censo anual de Población, INE)
#      T2: provincia x recuerdo del 23-J      (resultados por municipio, solo CER)
#      A diferencia del post de octubre, el Censo da la conjunta de sexo, edad
#      y estudios, así que no hace falta juntar ECP y EPA.
#   2. Semilla (solo CIS) con ceros estructurales e IPF a los dos targets.
#      Mismo esquema que 04_raking.R del post de octubre, pero con provincia.
#
# Salidas: datos/targets_prov.rds, datos/tabla_post_prov.rds y datos/prov_ccaa.rds.
#
# Para probar la sensibilidad a la semilla, cambia las constantes de abajo
# (excluye = "CIS 3567", alpha = 0.25) y guarda la tabla con otro nombre.

library(ineapir)
library(dplyr)
library(tidyr)
library(readr)
library(mipfp)

dir_datos <- "2026/11/mrp-multiencuesta/datos"
dir_pob <- "2026/10/mrp-raking/datos" # mun_23j.rds, ccaa_codigos.csv, targets.rds
source("2026/11/mrp-multiencuesta/00_partidos.R") # partidos_lv, rec_lv, territorio

edad_lv <- c("18-20", "21-24", "25-34", "35-44", "45-54", "55-64", "65+")
edu_lv <- c("baja", "media", "alta")

# sensibilidad de la semilla (por defecto, sin excluir nada y alpha = 0,5)
excluye <- Sys.getenv("EXCLUYE", "ninguno")
alpha <- as.numeric(Sys.getenv("ALPHA", "0.5"))
# de dónde sale la asociación entre variables en la semilla (sección 4):
# "ccaa" (desde el 14 nov 2026), "prov" (la semilla anterior) o
# "ccaa_edad_rec" (experimento del 15 nov 2026: solo P(recuerdo | edad, CCAA)),
# "mn_aditivo" o "mn_completo" (experimento del 15 nov 2026: P(recuerdo | celda)
# de un modelo multinivel, ver semilla_multinivel.R; no usan alpha).
#   NIVEL_SEMILLA=ccaa_edad_rec Rscript 2026/11/mrp-multiencuesta/02_poblacion_raking.R
nivel_semilla <- Sys.getenv("NIVEL_SEMILLA", "ccaa")
stopifnot(nivel_semilla %in% c("ccaa", "prov", "ccaa_edad_rec", "mn_aditivo", "mn_completo"))
# Solo la configuración por defecto escribe los ficheros que usan los posts.
# Las demás guardan la tabla como tabla_post_prov_semilla_<nivel>[...].rds y
# no reescriben targets_prov.rds ni prov_ccaa.rds.
por_defecto <- nivel_semilla == "ccaa" && excluye == "ninguno" && alpha == 0.5
sufijo <- if (por_defecto) "" else {
  paste0("_semilla_", nivel_semilla,
         if (excluye != "ninguno") paste0("_sin_", gsub(" ", "", excluye)) else "",
         if (alpha != 0.5 && !startsWith(nivel_semilla, "mn_")) paste0("_alpha", alpha) else "")
}

# ---------------------------------------------------------------------------
# 1. Censo: tabla 66600, provincia a provincia
# ---------------------------------------------------------------------------
# La API no devuelve la tabla entera ("restricciones de volumen"), así que se
# pide filtrada por provincia (variable 115). La 67573 es idéntica.
# Último periodo: 1 de enero de 2024.

f_censo <- file.path(dir_datos, "censo_66600.rds")
if (!file.exists(f_censo)) {
  vv <- get_metadata_table_varval(idTable = 66600)
  provs <- vv |> filter(Fk_Variable == 115)
  censo_raw <- bind_rows(lapply(provs$Id, function(id) {
    get_data_table(
      idTable = 66600,
      nlast = 1,
      unnest = TRUE,
      metanames = TRUE,
      metacodes = TRUE,
      tip = "AM",
      filter = list("115" = as.character(id))
    )
  }))
  saveRDS(censo_raw, f_censo)
}
censo_raw <- readRDS(f_censo)
cat("== Censo 66600 ==\n")
cat(
  "filas:",
  nrow(censo_raw),
  "  periodo:",
  unique(substr(censo_raw$Fecha, 1, 10)),
  "\n"
)
cat(
  "provincias:",
  length(unique(censo_raw$Comunidad.Autónoma.y.Provincia.Codigo)),
  "\n"
)
print(unique(censo_raw$Nivel.de.estudios))

# Estudios a los tres niveles del post. La FP de grado superior es "alta",
# como en la CNED-2014 (y como la EPA en el post de octubre).
recod_edu_censo <- function(x) {
  case_when(
    x %in%
      c(
        "Sin estudios",
        "Educación primaria",
        "Primera etapa de Educación Secundaria y similar"
      ) ~ "baja",
    grepl("^Segunda etapa", x) ~ "media",
    grepl(
      "^Enseñanzas de formación profesional|^Grados universitarios|^Másteres|^Doctorado",
      x
    ) ~ "alta",
    TRUE ~ NA_character_ # "Total"
  )
}

censo <- censo_raw |>
  transmute(
    prov = as.integer(Comunidad.Autónoma.y.Provincia.Codigo),
    sexo_txt = Sexo,
    edad_txt = Edad,
    nivel = Nivel.de.estudios,
    valor = Valor
  ) |>
  filter(
    sexo_txt %in% c("Hombres", "Mujeres"),
    grepl("^[0-9]+ años?$", edad_txt)
  ) |> # fuera "15 y más" y "90 y más"
  mutate(
    edad_n = as.integer(sub(" .*", "", edad_txt)),
    sexo = ifelse(sexo_txt == "Hombres", "H", "M"),
    edu = recod_edu_censo(nivel),
    fp_superior = grepl("^Enseñanzas de formación profesional", nivel)
  ) |>
  filter(edad_n >= 18, !is.na(edu))

# "90 y más años" es un tramo abierto: se añade aparte
censo_90 <- censo_raw |>
  transmute(
    prov = as.integer(Comunidad.Autónoma.y.Provincia.Codigo),
    sexo_txt = Sexo,
    edad_txt = Edad,
    nivel = Nivel.de.estudios,
    valor = Valor
  ) |>
  filter(sexo_txt %in% c("Hombres", "Mujeres"), edad_txt == "90 y más años") |>
  mutate(
    edad_n = 90L,
    sexo = ifelse(sexo_txt == "Hombres", "H", "M"),
    edu = recod_edu_censo(nivel),
    fp_superior = grepl("^Enseñanzas de formación profesional", nivel)
  ) |>
  filter(!is.na(edu))

# Comprobación: si las edades simples llegan hasta 89, "90 y más" no se solapa
cat("edad máxima en años simples:", max(censo$edad_n), "\n")
censo <- bind_rows(censo, censo_90) |>
  mutate(
    edad = cut(
      edad_n,
      breaks = c(18, 21, 25, 35, 45, 55, 65, Inf),
      labels = edad_lv,
      right = FALSE
    )
  )
stopifnot(!anyNA(censo$edad), !anyNA(censo$valor))

pob_prov <- censo |>
  group_by(prov, sexo, edad, edu) |>
  summarise(N = sum(valor), .groups = "drop")

cat(
  "\npoblación 18+ (Censo 2024):",
  format(sum(pob_prov$N), big.mark = " "),
  "\n"
)
cat(
  "celdas provincia x sexo x edad x estudios:",
  nrow(pob_prov),
  "  vacías:",
  sum(pob_prov$N == 0),
  "\n"
)

cat("\n== estudios en población (%) ==\n")
print(
  pob_prov |>
    group_by(edu) |>
    summarise(N = sum(N)) |>
    mutate(pct = round(100 * N / sum(N), 1))
)

# Para repartir después las categorías ambiguas de 40dB y More in Common:
# qué parte de "alta" es FP de grado superior en cada celda
fp_sup <- censo |>
  filter(edu == "alta") |>
  group_by(prov, sexo, edad) |>
  summarise(
    N_alta = sum(valor),
    N_fp_superior = sum(valor[fp_superior]),
    .groups = "drop"
  )

# ---------------------------------------------------------------------------
# 2. Resultados del 23-J por provincia (solo residentes en España)
# ---------------------------------------------------------------------------
# Igual que en el post de octubre: por municipio, que no incluye el voto CERA.

mun <- readRDS(file.path(dir_pob, "mun_23j.rds"))

agrupa_siglas <- function(siglas) {
  case_when(
    siglas == "PP" ~ "PP",
    grepl("^PSOE$|^PSC$|PSdeG|^PSE-EE|^PSIB|^PSN-PSOE|^PSOE-", siglas) ~ "PSOE",
    siglas == "VOX" ~ "VOX",
    grepl("SUMAR", siglas) ~ "SUMAR",
    siglas == "ERC" ~ "ERC",
    siglas == "JxCAT - JUNTS" ~ "JUNTS",
    siglas == "EH Bildu" ~ "BILDU",
    siglas == "EAJ-PNV" ~ "PNV",
    siglas == "B.N.G." ~ "BNG",
    siglas == "CCa" ~ "CCA",
    siglas == "U.P.N." ~ "UPN",
    TRUE ~ "OTROS"
  )
}

mun <- mun |> mutate(prov = as.integer(codigo_provincia))

votos_prov <- mun |>
  mutate(partido = agrupa_siglas(siglas)) |>
  group_by(prov, partido) |>
  summarise(votos = sum(votos), .groups = "drop")

censo_23j <- mun |>
  distinct(
    prov,
    codigo_municipio,
    codigo_distrito,
    censo_escrutinio,
    votos_candidaturas,
    votos_blancos,
    votos_nulos
  ) |>
  group_by(prov) |>
  summarise(
    across(
      c(censo_escrutinio, votos_candidaturas, votos_blancos, votos_nulos),
      sum
    ),
    .groups = "drop"
  ) |>
  mutate(
    ABST = censo_escrutinio - votos_candidaturas - votos_blancos - votos_nulos
  )

stopifnot(nrow(censo_23j) == 52)
cat("\n== 23-J (CER) ==\n")
cat(
  "censo:",
  format(sum(censo_23j$censo_escrutinio), big.mark = " "),
  "  abstención:",
  round(100 * sum(censo_23j$ABST) / sum(censo_23j$censo_escrutinio), 1),
  "%\n"
)

# Blancos y nulos a OTROS, como en las encuestas
recuerdo_prov <- votos_prov |>
  left_join(
    censo_23j |> select(prov, votos_blancos, votos_nulos),
    by = "prov"
  ) |>
  mutate(
    votos = ifelse(
      partido == "OTROS",
      votos + votos_blancos + votos_nulos,
      votos
    )
  ) |>
  select(prov, rec = partido, N = votos) |>
  bind_rows(censo_23j |> transmute(prov, rec = "ABST", N = ABST))

# ---------------------------------------------------------------------------
# 3. Universo y totales consistentes
# ---------------------------------------------------------------------------
# Universo: el electorado de hoy = censo del 23-J (CER) + quienes tienen
# 18-20 años, que no pudieron votar. El Censo de 2024 cuenta residentes, no
# electores, así que de él solo se toma la estructura dentro de cada provincia.

no_podia <- pob_prov |>
  filter(edad == "18-20") |>
  group_by(prov) |>
  summarise(NO_PODIA = sum(N), .groups = "drop")

total_prov <- censo_23j |>
  select(prov, censo_escrutinio) |>
  left_join(no_podia, by = "prov") |>
  mutate(total = censo_escrutinio + NO_PODIA)

cat(
  "\nelectorado actual:",
  format(round(sum(total_prov$total)), big.mark = " "),
  "\n"
)

# Se reescalan por separado los dos bloques de edad. Con los ceros
# estructurales (18-20 <-> NO_PODIA), el bloque de 18-20 de T1 tiene que
# sumar exactamente lo mismo que NO_PODIA en T2, y el de 21+ lo mismo que el
# censo del 23-J. Reescalando la pirámide entera no cuadran y el IPF no
# puede ajustar T1 (error de ~10.000 personas por celda).
t_pob_prov <- pob_prov |>
  mutate(bloque = ifelse(edad == "18-20", "NO_PODIA", "censo")) |>
  group_by(prov, bloque) |>
  mutate(N = N / sum(N)) |>
  ungroup() |>
  left_join(
    total_prov |> select(prov, censo_escrutinio, NO_PODIA),
    by = "prov"
  ) |>
  mutate(N = N * ifelse(bloque == "NO_PODIA", NO_PODIA, censo_escrutinio)) |>
  select(prov, sexo, edad, edu, N)

t_rec_prov <- recuerdo_prov |>
  bind_rows(no_podia |> transmute(prov, rec = "NO_PODIA", N = NO_PODIA))

cat("\n== los dos targets suman lo mismo por provincia? ==\n")
dif <- t_pob_prov |>
  group_by(prov) |>
  summarise(pob = sum(N)) |>
  left_join(
    t_rec_prov |> group_by(prov) |> summarise(rec = sum(N)),
    by = "prov"
  ) |>
  mutate(dif = pob - rec)
cat("diferencia máxima:", signif(max(abs(dif$dif)), 3), "\n")

# Comparación con los targets por CCAA del post de octubre
ccaa_cod <- read_csv(
  file.path(dir_pob, "ccaa_codigos.csv"),
  col_types = cols(.default = "c", cod_cis = "i")
)
tg_ccaa <- readRDS(file.path(dir_pob, "targets.rds"))
cat(
  "\nelectorado del post de octubre:",
  format(round(sum(tg_ccaa$total_ccaa$total)), big.mark = " "),
  "\n"
)

# Factores con el orden fijo: Ipfp empareja por posición, no por nombre
prov_lv <- sort(unique(t_pob_prov$prov))
como_factor <- function(d) {
  d |>
    mutate(
      prov = factor(prov, levels = prov_lv),
      across(any_of("sexo"), ~ factor(.x, levels = c("H", "M"))),
      across(any_of("edu"), ~ factor(.x, levels = edu_lv)),
      across(any_of("edad"), ~ factor(.x, levels = edad_lv)),
      across(any_of("rec"), ~ factor(.x, levels = rec_lv))
    )
}

tg <- list(
  pob_prov = como_factor(t_pob_prov),
  rec_prov = como_factor(t_rec_prov),
  total_prov = como_factor(total_prov),
  fp_superior = fp_sup
)
if (por_defecto) {
  saveRDS(tg, file.path(dir_datos, "targets_prov.rds"))
  cat("\nguardado targets_prov.rds\n")
} else {
  # los targets no dependen de la semilla: tienen que ser los guardados
  tg_guardados <- readRDS(file.path(dir_datos, "targets_prov.rds"))
  stopifnot(isTRUE(all.equal(tg, tg_guardados, tolerance = 1e-12)))
  cat("\ntargets idénticos a targets_prov.rds (no se reescribe)\n")
}

# ---------------------------------------------------------------------------
# 4. Semilla y raking
# ---------------------------------------------------------------------------
# Solo el CIS: tiene provincia en todas las entrevistas y estudios con la
# codificación exacta. La semilla solo aporta la asociación entre variables
# dentro de cada provincia; los totales los fijan los targets.

enc <- readRDS(file.path(dir_datos, "encuestas.rds"))
prov_lv <- levels(tg$pob_prov$prov)
edad_lv <- levels(tg$pob_prov$edad)
edu_lv <- levels(tg$pob_prov$edu)

# Provincia -> CCAA, para los ceros de los partidos regionales
prov_ccaa <- enc |>
  filter(casa == "CIS") |>
  distinct(prov, ccaa) |>
  mutate(prov = factor(prov, levels = prov_lv)) |>
  arrange(prov)
stopifnot(nrow(prov_ccaa) == 52, !anyDuplicated(prov_ccaa$prov))

sem_dat <- enc |>
  filter(
    casa == "CIS",
    estudio != excluye,
    !is.na(prov),
    !is.na(sexo),
    !is.na(edad),
    !is.na(edu),
    !is.na(rec)
  ) |>
  mutate(prov = factor(prov, levels = prov_lv))

cat("\n== semilla (sin:", excluye, ", alpha:", alpha, ") ==\n")
cat("entrevistas del CIS con todas las variables:", nrow(sem_dat), "\n")

semilla_encuesta <- xtabs(~ prov + sexo + edad + edu + rec, sem_dat)
dims <- dim(semilla_encuesta)
dn <- dimnames(semilla_encuesta)
cat(
  "celdas:",
  length(semilla_encuesta),
  "  vacías:",
  sum(semilla_encuesta == 0),
  sprintf("(%.0f%%)\n", 100 * mean(semilla_encuesta == 0))
)

# La asociación entre variables, de la comunidad (cambio del 14 nov 2026).
# Con la de la provincia, la relación edad x recuerdo salía de un puñado de
# personas: en Ourense, 16 jóvenes del CIS (8 recuerdan PSOE, 1 PP). Eso daba
# a los jóvenes de Ourense más recuerdo PSOE que PP y el PSOE primero en el
# mapa por edad. Ahora cada provincia lleva los recuentos de su comunidad,
# reescalados a su número de entrevistas:
#   recuentos_prov = n_prov * p_ccaa
# Lo propio de cada provincia lo ponen los targets (Censo y 23-J), no la
# semilla. En las uniprovinciales no cambia nada (p_prov = p_ccaa).
if (nivel_semilla == "ccaa") {
  ccaa_fila <- as.character(prov_ccaa$ccaa[match(dn$prov, prov_ccaa$prov)])
  m_prov <- matrix(semilla_encuesta, nrow = dims[1]) # provincia x resto de celdas
  m_ccaa <- rowsum(m_prov, ccaa_fila)[ccaa_fila, ] # recuentos de la comunidad
  semilla_encuesta[] <- m_ccaa / rowSums(m_ccaa) * rowSums(m_prov)
  stopifnot(abs(sum(semilla_encuesta) - nrow(sem_dat)) < 1e-6,
            !anyNA(semilla_encuesta))
}

# Con 28.000 celdas y 11.000 entrevistas casi todo está vacío: se suaviza
# mezclando con la independencia, como en el post de octubre
semilla <- alpha *
  array(1, dims, dn) /
  length(semilla_encuesta) +
  (1 - alpha) * semilla_encuesta / sum(semilla_encuesta)

# Experimento del 15 nov 2026: la semilla solo lleva P(recuerdo | edad, CCAA)
#   semilla[prov, sexo, edad, edu, rec] = T1[prov, sexo, edad, edu] * P*(rec | edad, CCAA)
# Sexo y estudios no se asocian con el recuerdo en la semilla.
# La regularización va dentro de la condicional, no en la conjunta:
#   P* = alpha * uniforme(recuerdos posibles) + (1 - alpha) * P_CIS(rec | edad, CCAA)
# Mezclar la conjunta con una uniforme, como arriba, daría más peso a la
# uniforme en las celdas con poca población (provincias pequeñas, celdas
# raras de estudios). Eso crearía una asociación sexo/estudios x recuerdo
# que no viene de ningún dato.
if (nivel_semilla == "ccaa_edad_rec") {
  ccaa_fila <- as.character(prov_ccaa$ccaa[match(dn$prov, prov_ccaa$prov)])
  ccaa_lv <- sort(unique(ccaa_fila))
  n_cer <- xtabs(~ ccaa + edad + rec,
                 mutate(sem_dat, ccaa = factor(as.character(ccaa), ccaa_lv)))
  stopifnot(identical(dimnames(n_cer)$edad, dn$edad), identical(dimnames(n_cer)$rec, dn$rec))
  # recuerdos posibles en cada CCAA y edad (mismos ceros estructurales que abajo)
  posible <- array(1, dim(n_cer), dimnames(n_cer))
  posible[, "18-20", setdiff(dn$rec, "NO_PODIA")] <- 0
  posible[, setdiff(dn$edad, "18-20"), "NO_PODIA"] <- 0
  for (p in intersect(names(territorio), dn$rec)) {
    posible[!ccaa_lv %in% territorio[[p]], , p] <- 0
  }
  n_cer <- n_cer * posible
  unif <- posible / as.vector(apply(posible, 1:2, sum))
  n_ce <- as.vector(apply(n_cer, 1:2, sum))
  p_emp <- n_cer / ifelse(n_ce > 0, n_ce, 1)
  p_emp[n_ce == 0] <- unif[n_ce == 0] # CCAA x edad sin entrevistas: uniforme
  cat("CCAA x edad sin entrevistas (edad 21+):",
      sum(apply(n_cer, 1:2, sum)[, -1] == 0), "\n")
  p_star <- alpha * unif + (1 - alpha) * p_emp
  stopifnot(all(abs(apply(p_star, 1:2, sum) - 1) < 1e-12))
  # a provincia y producto con T1 (dims: prov, sexo, edad, edu, rec)
  t1_sem <- xtabs(N ~ prov + sexo + edad + edu, tg$pob_prov)
  p_prov <- p_star[ccaa_fila, , , drop = FALSE] # prov x edad x rec
  p_exp <- aperm(array(p_prov, c(dims[1], dims[3], dims[5], dims[2], dims[4])),
                 c(1, 4, 2, 5, 3))
  semilla <- array(as.vector(t1_sem), dims, dn) * p_exp
  semilla <- semilla / sum(semilla)
  # comprobación: P(rec | celda) de la semilla es la de su CCAA y edad
  i_ch <- match("28", dn$prov)
  stopifnot(isTRUE(all.equal(
    as.vector(semilla[i_ch, "M", "35-44", "alta", ] / sum(semilla[i_ch, "M", "35-44", "alta", ])),
    as.vector(p_star[ccaa_fila[i_ch], "35-44", ]))))
}

# Ceros estructurales: 18-20 años <-> no podía votar
i18 <- which(dn$edad == "18-20")
inp <- which(dn$rec == "NO_PODIA")
semilla[,, i18, , -inp] <- 0
semilla[,, -i18, , inp] <- 0

# Partidos regionales fuera de su comunidad
ccaa_de_prov <- as.character(prov_ccaa$ccaa[match(dn$prov, prov_ccaa$prov)])
for (p in intersect(names(territorio), dn$rec)) {
  semilla[!ccaa_de_prov %in% territorio[[p]], , , , p] <- 0
}
cat("ceros estructurales:", sum(semilla == 0), "celdas\n")

# Targets: 1,2,3,4 -> provincia x sexo x edad x estudios; 1,5 -> provincia x recuerdo
t1 <- xtabs(N ~ prov + sexo + edad + edu, tg$pob_prov)
t2 <- xtabs(N ~ prov + rec, tg$rec_prov)

# Ipfp empareja por posición: los nombres tienen que coincidir en orden
stopifnot(
  identical(dimnames(t1)$prov, dn$prov),
  identical(dimnames(t1)$sexo, dn$sexo),
  identical(dimnames(t1)$edad, dn$edad),
  identical(dimnames(t1)$edu, dn$edu),
  identical(dimnames(t2)$prov, dn$prov),
  identical(dimnames(t2)$rec, dn$rec)
)

# Un target positivo donde la semilla es cero estructural no se puede ajustar
t2_cero <- apply(semilla, c(1, 5), sum) == 0 & t2 > 0
if (any(t2_cero)) {
  cat("\n== votos donde el partido no se presentaba (se pasan a OTROS) ==\n")
  print(which(t2_cero, arr.ind = TRUE))
}

# Experimento del 15 nov 2026: P(rec | CCAA, sexo, edad, estudios) de un
# modelo multinivel (semilla_multinivel.R). Semilla = T1 x P; sin alpha.
if (startsWith(nivel_semilla, "mn_")) {
  source("2026/11/mrp-multiencuesta/semilla_multinivel.R")
  ccaa_fila <- as.character(prov_ccaa$ccaa[match(dn$prov, prov_ccaa$prov)])
  p_mn <- p_rec_multinivel(sem_dat, sort(unique(ccaa_fila)), dn$sexo, dn$edad, dn$edu, dn$rec,
                           territorio, modelo = sub("^mn_", "", nivel_semilla), detalle = TRUE)
  cat("sd del modelo multinivel:\n"); print(round(attr(p_mn, "sd"), 3))
  t1_sem <- xtabs(N ~ prov + sexo + edad + edu, tg$pob_prov)
  semilla <- array(as.vector(t1_sem), dims, dn) * array(p_mn[ccaa_fila, , , , ], dims, dn)
  for (p in intersect(names(territorio), dn$rec)) {
    stopifnot(all(semilla[!ccaa_fila %in% territorio[[p]], , , , p] == 0))
  }
  semilla <- semilla / sum(semilla)
}

# ---------------------------------------------------------------------------
# 5. IPF
# ---------------------------------------------------------------------------
# En proporciones y reescalado al final: mipfp considera inconsistentes
# targets que difieren en 1e-08 por redondeo.

total <- sum(t1)
fit <- Ipfp(
  seed = semilla / sum(semilla),
  target.list = list(c(1, 2, 3, 4), c(1, 5)),
  target.data = list(t1 / sum(t1), t2 / sum(t2)),
  iter = 1000,
  tol = 1e-10,
  print = FALSE
)
tabla <- fit$x.hat * total

cat("\n== convergencia ==\n")
cat(
  "iteraciones:",
  length(fit$evol.stp.crit),
  "  criterio final:",
  signif(tail(fit$evol.stp.crit, 1), 3),
  "\n"
)

# ---------------------------------------------------------------------------
# 6. ¿Cuadra?
# ---------------------------------------------------------------------------

err1 <- max(abs(apply(tabla, 1:4, sum) - t1))
err2 <- max(abs(apply(tabla, c(1, 5), sum) - t2))
cat(
  "error máximo en T1:",
  signif(err1, 3),
  "  en T2:",
  signif(err2, 3),
  "personas\n"
)

cat("\n== recuerdo nacional: objetivo vs tabla (miles) ==\n")
print(
  data.frame(
    rec = rec_lv,
    objetivo = round(colSums(t2)[rec_lv] / 1000),
    tabla = round(apply(tabla, 5, sum)[rec_lv] / 1000)
  ),
  row.names = FALSE
)

# Diagnóstico, no entra en el post: comparación con la tabla por CCAA de octubre,
# agregando provincias
tabla_oct <- readRDS(here::here(
  "2026/10/mrp-raking/datos/tabla_postestratificacion.rds"
))
ccaa_prov <- apply(tabla, c(1, 5), sum) |>
  as.data.frame.table(responseName = "N") |>
  left_join(prov_ccaa, by = "prov") |>
  group_by(ccaa, rec) |>
  summarise(N = sum(N), .groups = "drop")
ccaa_oct <- apply(tabla_oct, c(1, 5), sum) |>
  as.data.frame.table(responseName = "N_oct")
comp <- ccaa_prov |>
  mutate(ccaa = as.character(ccaa), rec = as.character(rec)) |>
  left_join(
    ccaa_oct |> mutate(ccaa = as.character(ccaa), rec = as.character(rec)),
    by = c("ccaa", "rec")
  )
cat("\n== CCAA x recuerdo: esta tabla vs la del post de octubre ==\n")
cat(
  "correlación:",
  round(cor(comp$N, comp$N_oct), 5),
  "  diferencia relativa máxima en celdas > 10.000:",
  round(100 * max(abs(comp$N / comp$N_oct - 1)[comp$N_oct > 1e4]), 1),
  "%\n"
)

celdas <- as.data.frame.table(tabla, responseName = "N") |> filter(N > 1e-6)
cat("\nceldas con población:", nrow(celdas), "de", length(tabla), "\n")
cat("total de la tabla:", format(round(sum(tabla)), big.mark = " "), "\n")

f_tabla <- file.path(dir_datos, paste0("tabla_post_prov", sufijo, ".rds"))
saveRDS(tabla, f_tabla)
cat("guardada", f_tabla, "\n")
if (por_defecto) {
  saveRDS(prov_ccaa, file.path(dir_datos, "prov_ccaa.rds"))
  cat("guardada prov_ccaa.rds\n")
}
