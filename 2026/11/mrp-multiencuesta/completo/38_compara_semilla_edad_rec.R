# Experimento del 15 nov 2026: semilla del IPF con solo P(recuerdo | edad, CCAA)
# ("ccaa_edad_rec") frente a la semilla actual ("ccaa": conjunta
# sexo x edad x estudios x recuerdo del CIS de la comunidad).
# Solo compara tablas de postestratificación; no toca el MRP (eso es 39).
#
# Entradas: datos/tabla_post_prov.rds (actual), datos/tabla_post_prov_semilla_ccaa_edad_rec.rds
#           (NIVEL_SEMILLA=ccaa_edad_rec Rscript .../02_poblacion_raking.R),
#           datos/targets_prov.rds, datos/encuestas.rds,
#           ../mrp-preelectoral-cis/datos/avance_3584.rds (cruces del CIS 3584, independiente)
# Salida:   completo/datos/compara_semilla_edad_rec.rds
#
#   Rscript 2026/11/mrp-multiencuesta/completo/38_compara_semilla_edad_rec.R   (~3 min)

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(mipfp)
  library(parallel)
})
n_nucleos <- 10 # validación y bootstrap en paralelo (los ajustes multinivel tardan ~15 s)

dir_proy <- here::here("2026/11/mrp-multiencuesta")
dir_datos <- file.path(dir_proy, "datos")
source(file.path(dir_proy, "00_partidos.R")) # territorio, rec_lv
source(file.path(dir_proy, "semilla_multinivel.R")) # p_rec_multinivel()

actual <- readRDS(file.path(dir_datos, "tabla_post_prov.rds"))
nueva <- readRDS(file.path(dir_datos, "tabla_post_prov_semilla_ccaa_edad_rec.rds"))
anterior <- readRDS(file.path(dir_datos, "tabla_post_prov_semilla_prov.rds")) # semilla de provincia
mn_aditivo <- readRDS(file.path(dir_datos, "tabla_post_prov_semilla_mn_aditivo.rds"))
mn_completo <- readRDS(file.path(dir_datos, "tabla_post_prov_semilla_mn_completo.rds"))
tg <- readRDS(file.path(dir_datos, "targets_prov.rds"))
prov_ccaa <- readRDS(file.path(dir_datos, "prov_ccaa.rds"))
enc <- readRDS(file.path(dir_datos, "encuestas.rds"))
dn <- dimnames(actual)
stopifnot(identical(dimnames(nueva), dn), identical(dimnames(anterior), dn),
          identical(dimnames(mn_aditivo), dn), identical(dimnames(mn_completo), dn))
ccaa_fila <- as.character(prov_ccaa$ccaa[match(dn$prov, prov_ccaa$prov)])
nombre_prov <- c("28" = "Madrid", "32" = "Ourense", "31" = "Navarra",
                 "1" = "Álava", "20" = "Gipuzkoa", "48" = "Bizkaia")
stopifnot(all(names(nombre_prov) %in% dn$prov))

t1 <- xtabs(N ~ prov + sexo + edad + edu, tg$pob_prov)
t2 <- xtabs(N ~ prov + rec, tg$rec_prov)

# ---- 1. La misma construcción que 02_poblacion_raking.R (secciones 4 y 5) ----------

construye <- function(sd, nivel, alpha) {
  se <- xtabs(~ prov + sexo + edad + edu + rec, sd)
  dims <- dim(se)
  stopifnot(identical(dimnames(se), dn))
  if (nivel == "ccaa") {
    m_prov <- matrix(se, nrow = dims[1])
    m_ccaa <- rowsum(m_prov, ccaa_fila)[ccaa_fila, ]
    se[] <- m_ccaa / rowSums(m_ccaa) * rowSums(m_prov)
  }
  semilla <- alpha * array(1, dims, dn) / length(se) + (1 - alpha) * se / sum(se)
  if (nivel == "ccaa_edad_rec") {
    ccaa_lv <- sort(unique(ccaa_fila))
    n_cer <- xtabs(~ ccaa + edad + rec, mutate(sd, ccaa = factor(as.character(ccaa), ccaa_lv)))
    posible <- array(1, dim(n_cer), dimnames(n_cer))
    posible[, "18-20", setdiff(dn$rec, "NO_PODIA")] <- 0
    posible[, setdiff(dn$edad, "18-20"), "NO_PODIA"] <- 0
    for (p in intersect(names(territorio), dn$rec)) posible[!ccaa_lv %in% territorio[[p]], , p] <- 0
    n_cer <- n_cer * posible
    unif <- posible / as.vector(apply(posible, 1:2, sum))
    n_ce <- as.vector(apply(n_cer, 1:2, sum))
    p_emp <- n_cer / ifelse(n_ce > 0, n_ce, 1)
    p_emp[n_ce == 0] <- unif[n_ce == 0]
    p_star <- alpha * unif + (1 - alpha) * p_emp
    p_exp <- aperm(array(p_star[ccaa_fila, , , drop = FALSE],
                         c(dims[1], dims[3], dims[5], dims[2], dims[4])), c(1, 4, 2, 5, 3))
    semilla <- array(as.vector(t1), dims, dn) * p_exp
    semilla <- semilla / sum(semilla)
  }
  if (startsWith(nivel, "mn_")) { # semilla multinivel (sin alpha), como 02
    p_mn <- p_rec_multinivel(sd, sort(unique(ccaa_fila)), dn$sexo, dn$edad, dn$edu, dn$rec,
                             territorio, modelo = sub("^mn_", "", nivel))
    semilla <- array(as.vector(t1), dims, dn) * array(p_mn[ccaa_fila, , , , ], dims, dn)
    semilla <- semilla / sum(semilla)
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

sem_cis <- enc |>
  filter(casa == "CIS", !is.na(prov), !is.na(sexo), !is.na(edad), !is.na(edu), !is.na(rec)) |>
  mutate(prov = factor(prov, levels = dn$prov))
stopifnot(nrow(sem_cis) == 15540)

# comprobación: la función reproduce las tablas guardadas
rep_actual <- construye(sem_cis, "ccaa", 0.5)
rep_nueva <- construye(sem_cis, "ccaa_edad_rec", 0.5)
rep_anterior <- construye(sem_cis, "prov", 0.5)
cat("reproduce (dif. máx en personas): actual", signif(max(abs(rep_actual - actual)), 3),
    " nueva", signif(max(abs(rep_nueva - nueva)), 3),
    " anterior", signif(max(abs(rep_anterior - anterior)), 3), "\n")
rep_mn_ad <- construye(sem_cis, "mn_aditivo", NA)
rep_mn_co <- construye(sem_cis, "mn_completo", NA)
cat("reproduce: mn_aditivo", signif(max(abs(rep_mn_ad - mn_aditivo)), 3),
    " mn_completo", signif(max(abs(rep_mn_co - mn_completo)), 3), "\n")
stopifnot(max(abs(rep_actual - actual)) < 1e-3, max(abs(rep_nueva - nueva)) < 1e-3,
          max(abs(rep_mn_ad - mn_aditivo)) < 1e-3, max(abs(rep_mn_co - mn_completo)) < 1e-3)
# (anterior: si no cuadra, la semilla de provincia guardada se hizo con otra versión de 02)

# ---- 2. Calibración: targets, totales y ceros ---------------------------------------

calib <- function(tab, nombre) {
  tibble(tabla = nombre,
         err_T1 = max(abs(apply(tab, 1:4, sum) - t1)),
         err_T2 = max(abs(apply(tab, c(1, 5), sum) - t2)),
         total = sum(tab),
         negativas = sum(tab < 0),
         celdas_pos = sum(tab > 1e-6),
         no_podia_mal = sum(tab[, , "18-20", , dn$rec != "NO_PODIA"]) +
           sum(tab[, , dn$edad != "18-20", , "NO_PODIA"]),
         fuera_territorio = sum(sapply(intersect(names(territorio), dn$rec), function(p)
           sum(tab[!ccaa_fila %in% territorio[[p]], , , , p]))))
}
calibracion <- bind_rows(calib(actual, "actual"), calib(nueva, "nueva"),
                         calib(mn_aditivo, "mn_aditivo"), calib(mn_completo, "mn_completo"))
print(calibracion, width = Inf)
stopifnot(all(calibracion$err_T1 < 1), all(calibracion$err_T2 < 1),
          diff(range(calibracion$total)) < 1, all(calibracion$negativas == 0),
          all(calibracion$no_podia_mal == 0), all(calibracion$fuera_territorio == 0))
# mismas celdas con población en las dos (las celdas del MRP son las mismas)
stopifnot(identical(actual > 1e-6, nueva > 1e-6), identical(actual > 1e-6, mn_aditivo > 1e-6),
          identical(actual > 1e-6, mn_completo > 1e-6))

# ---- 3. Independencia condicional después del IPF ---------------------------------
# Información mutua condicional I(rec; sexo, estudios | provincia, edad), en nats:
#   sum N/Ntot * log( P(rec | prov, sexo, edad, edu) / P(rec | prov, edad) )
# Es 0 si el recuerdo no depende de sexo ni estudios dentro de provincia y edad.

imc <- function(tab) {
  p_celda <- tab / as.vector(apply(tab, 1:4, sum))
  m_pe <- apply(tab, c(1, 3, 5), sum)
  p_pe <- m_pe / as.vector(apply(m_pe, 1:2, sum))
  p_pe_exp <- aperm(array(p_pe, c(dim(p_pe), 2, 3)), c(1, 4, 2, 5, 3))
  ok <- tab > 0
  sum(tab[ok] * log(p_celda[ok] / p_pe_exp[ok])) / sum(tab)
}
indep <- tibble(tabla = c("actual", "nueva", "anterior", "mn_aditivo", "mn_completo"),
                imc_nats = c(imc(actual), imc(nueva), imc(anterior), imc(mn_aditivo), imc(mn_completo)))
print(indep)
stopifnot(indep$imc_nats[2] < 1e-8)

# ---- 4. Edad x recuerdo en Madrid, Ourense, Navarra y País Vasco ----------------------

a_largo <- function(tab, nombre) {
  as.data.frame.table(tab, responseName = "N", stringsAsFactors = FALSE) |> as_tibble() |> mutate(tabla = nombre)
}
largo <- bind_rows(a_largo(actual, "actual"), a_largo(nueva, "nueva"),
                   a_largo(mn_aditivo, "mn_aditivo"), a_largo(mn_completo, "mn_completo"))
territorio_sel <- function(prov) {
  case_when(prov == "28" ~ "Madrid", prov == "32" ~ "Ourense", prov == "31" ~ "Navarra",
            prov %in% c("1", "20", "48") ~ "País Vasco")
}
# CIS en bruto, para ver con cuántas entrevistas se estimaba antes
cis_bruto <- sem_cis |>
  mutate(prov = as.character(prov), territorio = territorio_sel(prov)) |>
  filter(!is.na(territorio)) |>
  count(territorio, edad = as.character(edad), rec = as.character(rec), name = "n_cis") |>
  mutate(n_edad = sum(n_cis), pct_cis = 100 * n_cis / n_edad, .by = c(territorio, edad))

edad_rec <- largo |>
  mutate(territorio = territorio_sel(prov)) |>
  filter(!is.na(territorio)) |>
  summarise(N = sum(N), .by = c(tabla, territorio, edad, rec)) |>
  mutate(pct = 100 * N / sum(N), .by = c(tabla, territorio, edad)) |>
  select(-N) |>
  pivot_wider(names_from = tabla, values_from = pct, names_prefix = "pct_") |>
  mutate(dif = pct_nueva - pct_actual) |>
  left_join(cis_bruto, by = c("territorio", "edad", "rec")) |>
  mutate(n_cis = coalesce(n_cis, 0L), pct_cis = coalesce(pct_cis, 0))
stopifnot(all(abs(summarise(edad_rec, s = sum(pct_actual), .by = c(territorio, edad))$s - 100) < 1e-8),
          all(abs(summarise(edad_rec, s = sum(pct_nueva), .by = c(territorio, edad))$s - 100) < 1e-8))
cat("\n== edad x recuerdo: mayores cambios (puntos de % dentro de la edad) ==\n")
edad_rec |> filter(edad != "18-20") |> slice_max(abs(dif), n = 4, by = territorio) |>
  mutate(across(where(is.double), \(x) round(x, 1))) |>
  select(territorio, edad, rec, pct_actual, pct_nueva, pct_cis) |> print(n = Inf)

# ---- 5. Celdas que más cambian ----------------------------------------------------------

celdas <- a_largo(actual, "actual") |> rename(N_actual = N) |> select(-tabla) |>
  mutate(N_nueva = as.vector(nueva), dif = N_nueva - N_actual) |>
  filter(N_actual > 1e-6)
cat("\nsuma de |cambios| / población:",
    round(100 * sum(abs(celdas$dif)) / 2 / sum(celdas$N_actual), 1), "% de la población cambia de celda\n")
top_celdas <- celdas |> slice_max(abs(dif), n = 15) |>
  mutate(prov = coalesce(nombre_prov[prov], prov))
print(top_celdas |> mutate(across(c(N_actual, N_nueva, dif), round)), n = Inf)

# ---- 6. Agregados por edad, provincia y recuerdo --------------------------------------
# provincia x recuerdo y provincia x edad están fijados por los targets: solo puede
# cambiar el cruce edad x recuerdo (dentro de cada provincia) y lo que cuelga de él.

edad_rec_nac <- largo |>
  summarise(N = sum(N), .by = c(tabla, edad, rec)) |>
  pivot_wider(names_from = tabla, values_from = N) |>
  mutate(dif_miles = (nueva - actual) / 1000, dif_rel = 100 * (nueva / actual - 1))
cat("\n== edad x recuerdo, España: mayores cambios ==\n")
edad_rec_nac |> filter(actual > 0) |> slice_max(abs(dif_miles), n = 10) |>
  mutate(across(where(is.double), \(x) round(x, 1))) |> print()
prov_edad_rec <- largo |>
  summarise(N = sum(N), .by = c(tabla, prov, edad, rec)) |>
  pivot_wider(names_from = tabla, values_from = N) |>
  filter(actual > 0)
cat("provincia x edad x recuerdo: % de población que cambia de grupo:",
    round(100 * sum(abs(prov_edad_rec$nueva - prov_edad_rec$actual)) / 2 / sum(prov_edad_rec$actual), 1), "\n")

# ---- 7. Asociaciones recuerdo x sexo y recuerdo x estudios ---------------------------
# Perfil de cada grupo frente al total: log( P(rec | grupo) / P(rec) ), sin NO_PODIA.
# Con razones así, un sesgo de recuerdo que no dependa del grupo (p. ej. menos
# abstención declarada) se cancela.

perfil_tabla <- function(tab, nombre, var) {
  a_largo(tab, nombre) |>
    filter(rec != "NO_PODIA") |>
    mutate(grupo = .data[[var]]) |>
    summarise(N = sum(N), .by = c(tabla, grupo, rec)) |>
    mutate(p = N / sum(N), .by = grupo) |>
    transmute(tabla, grupo = as.character(grupo), rec, p)
}
# CIS 3584 (preelectoral, 45.074 entrevistas, no entra en la semilla): cruces nacionales
avance <- readRDS(here::here("2026/11/mrp-preelectoral-cis/datos/avance_3584.rds"))
rec_3584 <- c(PP = "PP", PSOE = "PSOE", VOX = "VOX", Sumar = "SUMAR", ERC = "ERC",
              Junts = "JUNTS", `EH Bildu` = "BILDU", `EAJ-PNV` = "PNV", BNG = "BNG", CCa = "CCA",
              UPN = "UPN", PACMA = "OTROS", `Otro partido` = "OTROS", `En blanco` = "OTROS",
              `Voto nulo` = "OTROS")
perfil_3584 <- function(hoja, grupos) {
  a <- avance |> filter(hoja == !!hoja, pregunta %in% c("C1", "C1aR"), columna %in% names(grupos))
  voto <- a |> filter(pregunta == "C1", categoria %in% c("Votó", "No votó")) |>
    select(columna, categoria, pct, n)
  part <- a |> filter(pregunta == "C1aR", categoria %in% names(rec_3584)) |>
    mutate(rec = rec_3584[categoria]) |>
    summarise(pct = sum(pct), .by = c(columna, rec)) |>
    mutate(pct = pct / sum(pct), .by = columna)
  pv <- voto |> select(-n) |> pivot_wider(names_from = categoria, values_from = pct) |>
    mutate(p_voto = `Votó` / (`Votó` + `No votó`))
  n_col <- voto |> distinct(columna, n)
  bind_rows(part |> left_join(pv, by = "columna") |> transmute(columna, rec, p = pct * p_voto),
            pv |> transmute(columna, rec = "ABST", p = 1 - p_voto)) |>
    left_join(n_col, by = "columna") |>
    mutate(grupo = grupos[columna]) |>
    summarise(p = weighted.mean(p, n), .by = c(grupo, rec)) |> # varias columnas -> un grupo
    mutate(tabla = "CIS 3584")
}
sexo_3584 <- perfil_3584("Sexo", c(Hombre = "H", Mujer = "M"))
edu_3584 <- perfil_3584("Nivel de estudios", c(`Sin estudios` = "baja", Primaria = "baja",
                                                `Secundaria 1ª etapa` = "baja",
                                                `Secundaria 2ª etapa` = "media", Superiores = "alta"))
# en el CIS en bruto de la semilla (dentro de muestra: favorece a la tabla actual)
perfil_cis <- function(var) {
  sem_cis |> filter(rec != "NO_PODIA") |>
    count(grupo = as.character(.data[[var]]), rec = as.character(rec), name = "N") |>
    mutate(p = N / sum(N), .by = grupo) |> transmute(tabla = "CIS semilla", grupo, rec, p)
}
razon <- function(d, g1, g0) {
  d |> filter(grupo %in% c(g1, g0)) |>
    summarise(razon = p[grupo == g1] / p[grupo == g0], .by = c(tabla, rec)) |>
    pivot_wider(names_from = tabla, values_from = razon)
}
sexo <- bind_rows(perfil_tabla(actual, "actual", "sexo"), perfil_tabla(nueva, "nueva", "sexo"),
                  perfil_tabla(mn_aditivo, "mn_aditivo", "sexo"), perfil_tabla(mn_completo, "mn_completo", "sexo"),
                  sexo_3584, perfil_cis("sexo"))
edu <- bind_rows(perfil_tabla(actual, "actual", "edu"), perfil_tabla(nueva, "nueva", "edu"),
                 perfil_tabla(mn_aditivo, "mn_aditivo", "edu"), perfil_tabla(mn_completo, "mn_completo", "edu"),
                 edu_3584, perfil_cis("edu"))
stopifnot(all(abs(summarise(sexo, s = sum(p), .by = c(tabla, grupo))$s - 1) < 1e-6),
          all(abs(summarise(edu, s = sum(p), .by = c(tabla, grupo))$s - 1) < 1e-6))
razon_sexo <- razon(sexo, "M", "H")
razon_edu <- razon(edu, "alta", "baja")
cat("\n== P(rec | mujer) / P(rec | hombre), España, sin NO_PODIA ==\n")
print(razon_sexo |> select(rec, `CIS 3584`, actual, nueva, mn_aditivo, mn_completo) |>
        mutate(across(where(is.double), \(x) round(x, 2))))
cat("\n== P(rec | estudios altos) / P(rec | bajos) ==\n")
print(razon_edu |> select(rec, `CIS 3584`, actual, nueva, mn_aditivo, mn_completo) |>
        mutate(across(where(is.double), \(x) round(x, 2))))
# error frente al 3584: media de |log(razón tabla / razón 3584)| ponderada por P(rec) en el 3584
peso_rec <- sexo_3584 |> summarise(w = mean(p), .by = rec)
err_razon <- function(r) {
  r |> left_join(peso_rec, by = "rec") |>
    summarise(across(c(actual, nueva, mn_aditivo, mn_completo),
                     \(x) weighted.mean(abs(log(x / `CIS 3584`)), w)))
}
err_asoc <- bind_rows(err_razon(razon_sexo) |> mutate(cruce = "sexo (M/H)"),
                      err_razon(razon_edu) |> mutate(cruce = "estudios (alta/baja)"))
cat("\nerror medio |log razón| frente al 3584:\n"); print(err_asoc)

# ---- 8. Validación fuera de muestra: dejar fuera un estudio del CIS ------------------
# Se construye la tabla sin el estudio h y se puntúa el recuerdo de sus entrevistas:
#   log P_tabla(rec | prov, sexo, edad, edu)   (todas las opciones de recuerdo)
#   log P_tabla(rec | prov, sexo, edad, edu, votó)   (solo partidos)
#   ganancia por sexo y estudios = log P(rec | prov, sexo, edad, edu) - log P(rec | prov, edad)
# Sin 18-20 (siempre NO_PODIA). Más alto es mejor.

# Rejilla de alpha: alpha no significa lo mismo en las dos semillas (en la actual
# mezcla la conjunta; en la nueva, la condicional), así que se comparan curvas.
variantes <- tribble(
  ~variante, ~nivel, ~alpha,
  "actual (ccaa, 0,5)", "ccaa", 0.5,
  "nueva (ccaa_edad_rec, 0,5)", "ccaa_edad_rec", 0.5,
  "nueva (ccaa_edad_rec, 0,1)", "ccaa_edad_rec", 0.1,
  "anterior (prov, 0,5)", "prov", 0.5,
  "actual (ccaa, 0,25)", "ccaa", 0.25,
  "actual (ccaa, 0,75)", "ccaa", 0.75,
  "nueva (ccaa_edad_rec, 0,25)", "ccaa_edad_rec", 0.25,
  "nueva (ccaa_edad_rec, 0,75)", "ccaa_edad_rec", 0.75,
  "multinivel aditivo", "mn_aditivo", NA,
  "multinivel completo", "mn_completo", NA
)
# mclapply devuelve los errores como objetos: se comprueba que no haya ninguno
sin_errores <- function(x) {
  malos <- vapply(x, inherits, logical(1), "try-error")
  if (any(malos)) stop("falló en paralelo: ", conditionMessage(attr(x[[which(malos)[1]]], "condition")))
  x
}

# ---- 7b. Perfil de edad frente al CIS 3584 --------------------------------------------
# log( P(rec | edad) / P(rec) ) en España, sin NO_PODIA. 3584: "18 a 24" ~ 21-24
# (sin "no tenía edad"), 65-74 y 75+ -> 65+. Tablas construidas con todo el CIS.
edad_3584 <- perfil_3584("Edad", c(`De 18 a 24 años` = "21-24", `De 25 a 34 años` = "25-34",
                                   `De 35 a 44 años` = "35-44", `De 45 a 54 años` = "45-54",
                                   `De 55 a 64 años` = "55-64", `De 65 a 74 años` = "65+",
                                   `75 y más años` = "65+"))
lr <- function(d) d |> mutate(lr = log(p / weighted.mean(p, w_grupo)), .by = rec)
peso_edad <- a_largo(actual, "x") |> filter(rec != "NO_PODIA") |>
  summarise(w_grupo = sum(N), .by = edad) |> rename(grupo = edad)
ref_edad <- edad_3584 |> left_join(peso_edad, by = "grupo") |> lr() |>
  select(grupo, rec, lr_3584 = lr, p_3584 = p)
err_edad <- bind_rows(sin_errores(mclapply(seq_len(nrow(variantes)), mc.cores = n_nucleos, function(k) {
  tab <- construye(sem_cis, variantes$nivel[k], variantes$alpha[k])
  perfil_tabla(tab, variantes$variante[k], "edad") |>
    left_join(peso_edad, by = "grupo") |> lr() |>
    inner_join(ref_edad, by = c("grupo", "rec")) |>
    summarise(err_todo = weighted.mean(abs(lr - lr_3584), p_3584 * w_grupo),
              err_sin_abst = weighted.mean(abs(lr - lr_3584)[rec != "ABST"],
                                           (p_3584 * w_grupo)[rec != "ABST"])) |>
    mutate(variante = variantes$variante[k])
})))
cat("\n== perfil de edad: error medio |log| frente al 3584 ==\n")
print(err_edad |> mutate(across(where(is.double), \(x) round(x, 3))))
puntua <- function(tab, test) {
  p_celda <- tab / as.vector(apply(tab, 1:4, sum))
  m_pe <- apply(tab, c(1, 3, 5), sum)
  p_pe <- m_pe / as.vector(apply(m_pe, 1:2, sum))
  ix <- cbind(match(test$prov, dn$prov), match(test$sexo, dn$sexo), match(test$edad, dn$edad),
              match(test$edu, dn$edu), match(test$rec, dn$rec))
  p1 <- p_celda[ix]
  p0 <- p_pe[ix[, c(1, 3, 5)]]
  es_partido <- !test$rec %in% c("ABST", "NO_PODIA")
  sin_abst <- tab[, , , , !dn$rec %in% c("ABST", "NO_PODIA")]
  p_part <- rep(NA_real_, nrow(test))
  p_part[es_partido] <- (sin_abst / as.vector(apply(sin_abst, 1:4, sum)))[ix[es_partido, , drop = FALSE]]
  # una fila por entrevista; NA donde la tabla da probabilidad 0
  tibble(id = test$id, log_p = ifelse(p1 > 0, log(p1), NA),
         log_p_partidos = ifelse(p_part > 0, log(p_part), NA),
         ganancia_sexo_edu = ifelse(p1 > 0 & p0 > 0, log(p1 / p0), NA))
}
sem_cis <- sem_cis |> mutate(id = row_number())
estudios <- sort(unique(sem_cis$estudio))
t0 <- Sys.time()
trabajos <- expand.grid(h = estudios, k = seq_len(nrow(variantes)), stringsAsFactors = FALSE)
fuera <- bind_rows(sin_errores(mclapply(seq_len(nrow(trabajos)), mc.cores = n_nucleos, function(i) {
  h <- trabajos$h[i]
  k <- trabajos$k[i]
  entrena <- sem_cis |> filter(estudio != h)
  test <- sem_cis |> filter(estudio == h, edad != "18-20") |>
    mutate(across(c(prov, sexo, edad, edu, rec), as.character))
  tab <- construye(entrena, variantes$nivel[k], variantes$alpha[k])
  puntua(tab, test) |> mutate(estudio = h, variante = variantes$variante[k])
})))
cat("\nminutos en validación:", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "\n")
# entrevistas con probabilidad > 0 en todas las variantes (las demás: recuerdo
# fuera del territorio del partido, o celda sin población)
validas <- fuera |> summarise(ok = !anyNA(log_p), .by = id) |> filter(ok) |> pull(id)
cat("entrevistas puntuadas:", length(validas), " excluidas por probabilidad 0:",
    n_distinct(fuera$id) - length(validas), "\n")
fuera_v <- fuera |> filter(id %in% validas)
# diferencia pareada con la actual (por entrevista), con su error estándar
dif_par <- function(col) {
  w <- fuera_v |> select(id, variante, v = all_of(col)) |> filter(!is.na(v)) |>
    pivot_wider(names_from = variante, values_from = v) |> na.omit()
  ref <- w[["actual (ccaa, 0,5)"]]
  tibble(variante = variantes$variante,
         media = sapply(variantes$variante, \(v) mean(w[[v]])),
         dif_vs_actual = sapply(variantes$variante, \(v) mean(w[[v]] - ref)),
         ee_dif = sapply(variantes$variante, \(v) sd(w[[v]] - ref) / sqrt(nrow(w))),
         n = nrow(w), medida = col)
}
fuera_res <- bind_rows(dif_par("log_p"), dif_par("log_p_partidos"), dif_par("ganancia_sexo_edu"))
cat("\n== fuera de muestra (media por entrevista, nats; 4 estudios) ==\n")
print(fuera_res |> mutate(across(where(is.double), \(x) round(x, 4))), n = Inf, width = Inf)
cat("\nganancia por sexo y estudios, por estudio (tabla actual):\n")
print(fuera_v |> filter(variante == "actual (ccaa, 0,5)") |>
        summarise(ganancia = mean(ganancia_sexo_edu),
                  ee = sd(ganancia_sexo_edu) / sqrt(n()), n = n(), .by = estudio) |>
        mutate(across(where(is.double), \(x) round(x, 4))))

# ---- 9. Ruido: bootstrap de las entrevistas del CIS --------------------------------
# 30 remuestreos (dentro de cada estudio). Ruido = sum(sd de N) / sum(media de N),
# en celdas y en provincia x edad x recuerdo (el cruce que más pesa en el MRP).

set.seed(20261115)
B <- 30
t0 <- Sys.time()
# remuestreos en secuencia (mismos que antes de paralelizar); ajustes en paralelo
muestras <- lapply(seq_len(B), function(b) sem_cis |> slice_sample(prop = 1, replace = TRUE, by = estudio))
boot <- sin_errores(mclapply(seq_len(B), mc.cores = n_nucleos, function(b) {
  lapply(setNames(seq_len(nrow(variantes)), variantes$variante),
         function(k) construye(muestras[[b]], variantes$nivel[k], variantes$alpha[k]))
}))
cat("minutos en bootstrap:", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "\n")
ruido <- bind_rows(lapply(variantes$variante, function(v) {
  arr <- simplify2array(lapply(boot, `[[`, v)) # ... x B
  nd <- length(dim(arr))
  pe <- apply(arr, c(1, 3, 5, nd), sum)
  m_cel <- apply(arr, 1:5, mean); s_cel <- apply(arr, 1:5, sd)
  m_pe <- apply(pe, 1:3, mean); s_pe <- apply(pe, 1:3, sd)
  tibble(variante = v, ruido_celda = sum(s_cel) / sum(m_cel), ruido_prov_edad_rec = sum(s_pe) / sum(m_pe))
}))
cat("\n== ruido (bootstrap, B = 30): sum(sd) / sum(media) ==\n")
print(ruido |> mutate(across(where(is.double), \(x) round(100 * x, 2))))

saveRDS(list(calibracion = calibracion, indep = indep, edad_rec = edad_rec, celdas = celdas,
             top_celdas = top_celdas, edad_rec_nac = edad_rec_nac, prov_edad_rec = prov_edad_rec,
             razon_sexo = razon_sexo, razon_edu = razon_edu, err_asoc = err_asoc, err_edad = err_edad,
             fuera = fuera, fuera_res = fuera_res, ruido = ruido),
        file.path(dir_proy, "completo", "datos", "compara_semilla_edad_rec.rds"))
cat("guardado completo/datos/compara_semilla_edad_rec.rds\n")
