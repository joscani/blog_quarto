# Lector de los microdatos del preelectoral del CIS (3584).
#
# Los microdatos no han salido (12 nov 2026). El lector usa los nombres de
# variable del barómetro 3582 (comprobados en descargas/MD3582/3582.sav); si
# el 3584 trae otros, se cambian en `vars_3584` y nada más.
#
# Misma salida y mismas reglas que lee_cis() de mrp-multiencuesta/01_armoniza.R
# (sexo, edad, estudios, provincia, recuerdo con ABST y NO_PODIA, prob. de
# votar, peso). Cambia:
#   - voto y voto_sim con las candidaturas del 29-N (recod_3584 de 00_partidos.R);
#   - se añaden tamaño de hábitat, seguro/dudoso, ideología en 3 tramos y
#     PESOPROV si existe.
#
# Al ejecutar el script se prueba con el 3582: sexo, edad, estudios, provincia,
# recuerdo, prob. de votar y peso tienen que coincidir con lo que da lee_cis()
# para el 3582 en mrp-multiencuesta/datos/encuestas.rds.
#
#   Rscript 2026/11/mrp-preelectoral-cis/02_lee_3584.R            # prueba con el 3582
#   F3584=descargas/MD3584/3584.sav Rscript ...                    # con el 3584

library(haven)
library(dplyr)

source("2026/11/mrp-preelectoral-cis/00_partidos.R") # recod_3584, mascara_29n, rec_lv, se_presenta

vars_3584 <- list(
  sexo = "SEXO",
  edad = c("EDADEXACTA", "EDAD"), # 3584: EDADEXACTA; 3582: EDAD
  estudios = "NIVELESTENTREV",
  prov = "PROV",
  tamuni = "TAMUNI",
  intencion = c("INTENCIONGR", "INTENCIONG"), # 3584: recodificada por el CIS con las candidaturas del 29-N
  votosimg = "VOTOSIMG", # voto + simpatía recodificada por el CIS (3584)
  simpatia = "SIMPATIA",
  participacion = "PARTICIPACIONG",
  recuerdo = "RECUVOTOG",
  prob_voto = "PROBVOTO",
  ideologia = "ESCIDEOL",
  peso = "PESO",
  pesoprov = "PESOPROV" # anunciada en la ficha técnica del 3584; el 3582 no la tiene
)

edad_lv <- c("18-20", "21-24", "25-34", "35-44", "45-54", "55-64", "65+")
edu_lv <- c("baja", "media", "alta")
ideol_lv <- c("izq", "centro", "der")

recod_edu_cis <- function(nivel) {
  nivel <- as.character(nivel)
  case_when(
    grepl("^Menos de 5|^Educación [Pp]rimaria|^FP Básica|^F[.]P[.] Básica|^Educación secundaria", nivel) ~ "baja",
    grepl("^FP de Grado Medio|^Bachillerato", nivel) ~ "media",
    grepl("^FP de Grado Superior|^Universitarios|^Arquitectura|^Diplomatura|^Grado|^Licenciatura|^Máster|^Doctorado|^Títulos propios", nivel) ~ "alta",
    TRUE ~ NA_character_
  )
}

lee_3584 <- function(f, v = vars_3584) {
  d <- read_sav(f)
  # Cada entrada de `v` puede traer varios nombres: se usa el primero que exista
  nombre <- function(k) intersect(v[[k]], names(d))[1]
  falta <- names(v)[is.na(vapply(names(v), nombre, ""))]
  if (length(falta)) cat("variables que no están en", f, ":", paste(falta, collapse = ", "), "\n")
  col <- function(k) if (!is.na(nombre(k))) d[[nombre(k)]] else rep(NA, nrow(d))
  etq <- function(k) as.character(as_factor(col(k)))

  no_int <- c("No sabe todavía", "N.C.", "N.R.", "N.P.", "No votaría", "Voto nulo")
  intencion <- etq("intencion")
  out <- tibble(
    sexo = factor(etq("sexo"), levels = c("Hombre", "Mujer"), labels = c("H", "M")),
    edad_n = as.numeric(col("edad")),
    edu = factor(recod_edu_cis(etq("estudios")), levels = edu_lv),
    prov = as.integer(col("prov")),
    tamuni = etq("tamuni"),
    voto = recod_3584(ifelse(intencion %in% c("N.R.", "N.P."), "N.C.", intencion)),
    # Voto + simpatía con la regla de VOTOSIMG: la simpatía solo rellena a
    # quien dice "No sabe todavía", "N.C." o "No votaría" (como lee_cis()).
    # 3584: VOTOSIMG del CIS. Sin ella (3582): la regla de VOTOSIMG a mano.
    voto_sim = if (!is.na(nombre("votosimg"))) recod_3584(etq("votosimg")) else ifelse(
      intencion %in% c("No sabe todavía", "N.C.", "No votaría"),
      recod_3584(etq("simpatia")),
      recod_3584(ifelse(intencion %in% c("N.R.", "N.P."), "N.C.", intencion))
    ),
    participacion = case_when(
      etq("participacion") == "Votó" ~ "voto",
      etq("participacion") == "No votó" ~ "abst",
      etq("participacion") == "No tenía edad para votar" ~ "sin_edad",
      TRUE ~ NA_character_
    ),
    partido_rec = recod_cis_partido(etq("recuerdo"), no_validos = c("N.C.", "N.R.", "N.P."), aa = FALSE),
    prob_voto = ifelse(as.numeric(col("prob_voto")) %in% 0:10, as.numeric(col("prob_voto")), NA),
    ideol = ifelse(as.numeric(col("ideologia")) %in% 1:10, as.numeric(col("ideologia")), NA),
    peso = as.numeric(col("peso")),
    pesoprov = as.numeric(col("pesoprov"))
  )
  # SIMPATIA es pregunta con filtro: fuera del filtro viene vacía
  out$voto_sim[out$voto_sim %in% "N.S."] <- NA

  ccaa_tab <- prov_tab |> select(prov, ccaa)
  out <- out |>
    left_join(ccaa_tab, by = "prov") |>
    mutate(
      edad = cut(edad_n, breaks = c(18, 21, 25, 35, 45, 55, 65, Inf), labels = edad_lv, right = FALSE),
      # Recuerdo (23-J): regionales fuera de su comunidad, AC y Podemos como en 01_armoniza.R
      partido_rec = ifelse(!is.na(partido_rec) & !se_presenta(partido_rec, ccaa), "OTROS", partido_rec),
      partido_rec = ifelse(partido_rec == "AC", "OTROS", partido_rec),
      partido_rec = ifelse(partido_rec == "PODEMOS", "SUMAR", partido_rec),
      rec = case_when(
        edad == "18-20" ~ "NO_PODIA",
        participacion == "abst" ~ "ABST",
        participacion == "voto" ~ partido_rec,
        TRUE ~ NA_character_
      ),
      rec = factor(rec, levels = rec_lv),
      seg = factor(ifelse(prob_voto == 10, "seguro", "dudoso"), levels = c("seguro", "dudoso")),
      ideol3 = factor(cut(ideol, c(0, 4, 6, 10), labels = ideol_lv), levels = ideol_lv)
    )

  # Candidaturas fuera de su territorio del 29-N: en el 3584 no debería haber
  # ninguna (el cuestionario solo ofrece las que se presentan).
  out <- out |> mutate(voto = a_frente_29n(voto, ccaa), voto_sim = a_frente_29n(voto_sim, ccaa))
  m <- mascara_29n()
  fuera <- function(p) !is.na(p) & m[cbind(out$prov, match(p, colnames(m)))] == 0
  n_fuera <- c(voto = sum(fuera(out$voto)), voto_sim = sum(fuera(out$voto_sim)))
  cat("respuestas fuera del territorio del 29-N (van a OTROS):", n_fuera, "\n")
  out |>
    mutate(
      voto = factor(ifelse(fuera(voto), "OTROS", voto), levels = partidos_29n),
      voto_sim = factor(ifelse(fuera(voto_sim), "OTROS", voto_sim), levels = partidos_29n),
      ccaa = factor(ccaa)
    ) |>
    select(sexo, edad_n, edad, edu, ccaa, prov, tamuni, voto, voto_sim, rec, prob_voto, seg, ideol, ideol3, peso, pesoprov)
}

# ---------------------------------------------------------------------------
# Prueba con el 3582 (solo al ejecutar el script)
# ---------------------------------------------------------------------------
if (sys.nframe() == 0) {
  f <- Sys.getenv("F3584", "descargas/MD3582/3582.sav")
  d <- lee_3584(f)
  cat("\nfilas:", nrow(d), "\n")
  print(summary(d |> select(sexo, edad, edu, rec, seg, ideol3)))
  cat("\nvoto + simpatía (ponderado con PESO, % sobre quien da candidatura):\n")
  print(round(100 * prop.table(tapply(d$peso, d$voto_sim, sum, default = 0)), 1))

  if (grepl("3582", f)) {
    ref <- readRDS("2026/11/mrp-multiencuesta/datos/encuestas.rds") |> filter(estudio == "CIS 3582")
    stopifnot(nrow(ref) == nrow(d))
    iguales <- function(a, b) identical(as.character(a), as.character(b))
    comp <- c(
      sexo = iguales(d$sexo, ref$sexo), edad = iguales(d$edad, ref$edad), edu = iguales(d$edu, ref$edu),
      prov = iguales(d$prov, ref$prov), rec = iguales(d$rec, ref$rec),
      prob_voto = identical(d$prob_voto, ref$prob_voto), peso = isTRUE(all.equal(d$peso, ref$peso))
    )
    print(comp)
    # PP, PSOE y VOX no cambian de definición entre las dos listas de partidos
    for (p in c("PP", "PSOE", "VOX")) {
      comp[paste0("voto_sim_", p)] <- identical(d$voto_sim %in% p, ref$voto_sim %in% p)
    }
    print(comp[grepl("voto_sim", names(comp))])
    stopifnot(all(comp))
    cat("OK: lee_3584() coincide con lee_cis() en el 3582\n")
  }
}
