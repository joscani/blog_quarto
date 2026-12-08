# Funciones del post (V): balance de un experimento.
#
# El post (v-balance.qmd) solo llama a estas funciones. Leen salidas ya
# calculadas por los scripts de completo/ (todas sin reajustar el modelo, salvo los
# ajustes de 11 y de NumPyro que ya están hechos):
#   54_compara_numpyro_stan.R  compara_numpyro_stan_semilla_mn_lr.rds
#   56_compara_seguimiento.R   compara_seguimiento_<modelo>.rds
#   57_regionales_bruto.R      regionales_bruto_<modelo>.rds
#   55_jovenes_pv_cat.R        jovenes_pv_cat_nav.rds
#   58_figuras_seguimiento_mrp.R figuras_seguimiento_mrp_70.rds y las figuras fig_*.png
#   59_recuerdo_jovenes_3420.R recuerdo_jovenes_3420.rds
#   60_cifras_post_v.R         cifras_post_v.rds
# Antes de publicar, rehacer 56, 57 y 58 con el seguimiento del día.

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(gt)
})

dir_proy <- here::here("2026/11/mrp-multiencuesta")
dir_completo <- file.path(dir_proy, "completo", "datos")
# Modelo del post (18 nov 2026): semilla multinivel + recuerdo latente de los 18-20 +
# predictor de grupo de los jóvenes hasta 24, ajustado en NumPyro.
sufijo_modelo <- "_semilla_mn_lr_c24_numpyro"

# ---- Formato -------------------------------------------------------------------

num <- function(x, d = 0) {
  format(round(x, d), big.mark = ".", decimal.mark = ",", nsmall = d, trim = TRUE)
}
pct <- function(x, d = 1) paste(num(x, d), "%")

gt_es <- function(d, ...) {
  gt(d, ...) |> opt_table_font(size = px(14))
}
decimales <- function(g, cols, d = 1) fmt_number(g, {{ cols }}, decimals = d, dec_mark = ",", sep_mark = ".")

lee <- function(nombre) readRDS(file.path(dir_completo, nombre))
cifras <- function() lee("cifras_post_v.rds")

# ---- 1. Lo que ganamos: MRP frente al seguimiento ------------------------------

comparacion <- function() lee(paste0("compara_seguimiento", sufijo_modelo, ".rds"))

# correlación de la forma provincial (provincia / España) entre los dos métodos
tabla_forma <- function() {
  comparacion()$comparacion |>
    filter(partido %in% c("PP", "PSOE", "VOX", "SUMAR")) |>
    summarise(correlacion = cor(forma_mrp, forma_seguimiento), .by = partido) |>
    gt_es() |>
    cols_label(partido = "", correlacion = "Correlación de la forma provincial") |>
    decimales(correlacion, 2) |>
    tab_source_note("Forma = % del partido en la provincia / % en España, en cada método. 52 provincias. Voto a candidaturas, sin blancos.")
}

ganadores_distintos <- function() {
  g <- comparacion()$ganador
  list(iguales = sum(g$g_mrp == g$g_seg), total = nrow(g), distintos = filter(g, g_mrp != g_seg))
}

# ---- 2. Partidos regionales: 23-J, bruto, MRP y seguimiento ----------------------

tabla_regionales <- function() {
  lee(paste0("regionales_bruto", sufijo_modelo, ".rds")) |>
    summarise(across(c(j23, bruto, bruto_rec, mrp, seguimiento), mean), .by = partido) |>
    gt_es() |>
    cols_label(partido = "", j23 = "23-J", bruto = "Bruto", bruto_rec = "Bruto reponderado",
               mrp = "MRP", seguimiento = "Seguimiento") |>
    decimales(c(j23, bruto, bruto_rec, mrp, seguimiento), 1) |>
    tab_source_note("% de voto a candidaturas, media de las provincias de su territorio. Bruto: entrevistados con provincia conocida; reponderado: su recuerdo del 23-J igualado al de la población de su provincia.")
}

# ---- 3. Quién vota: métodos seg y celda --------------------------------------------

tabla_seg_celda <- function(partidos = c("PP", "PSOE", "VOX", "SUMAR")) {
  cifras()$seg_celda |>
    filter(partido %in% partidos) |>
    pivot_wider(names_from = metodo, values_from = c(pct, escanos)) |>
    select(partido, pct_seg, pct_celda, escanos_seg, escanos_celda) |>
    gt_es() |>
    cols_label(partido = "", pct_seg = "seg", pct_celda = "celda", escanos_seg = "seg", escanos_celda = "celda") |>
    tab_spanner("% de voto válido", c(pct_seg, pct_celda)) |>
    tab_spanner("Escaños (media)", c(escanos_seg, escanos_celda)) |>
    decimales(c(pct_seg, pct_celda), 1) |>
    decimales(c(escanos_seg, escanos_celda), 0) |>
    tab_source_note("Participación del 70,4 %. seg: votan todos los seguros y los dudosos completan. celda: seguros y dudosos en su proporción en la celda.")
}

# ---- 4. Los que no podían votar: jóvenes del País Vasco, Cataluña y Navarra --------

tabla_jovenes <- function(comunidad, tramo, partidos) {
  j <- lee("jovenes_pv_cat_nav.rds")
  n <- j$n$n[j$n$ccaa == comunidad & j$n$edad == tramo]
  j$jovenes |>
    filter(ccaa == comunidad, edad == tramo, partido %in% partidos) |>
    mutate(partido = factor(partido, partidos)) |> arrange(partido) |>
    select(partido, bruto, any_of(c("publicado", "lr", "c24"))) |>
    gt_es() |>
    cols_label(partido = "", bruto = paste0("Bruto (n = ", n, ")")) |>
    decimales(-partido, 1) |>
    tab_source_note("% de voto válido, participación del 70,4 %. publicado: modelo del post IV; c24: el de este post.")
}

# ---- 5. Las casas no entrevistan a la misma gente ----------------------------------

tabla_vox_casa <- function() {
  cifras()$vox_casa |>
    arrange(vox_mrp) |>
    select(casa, entrevistas, vox_publicado, vox_mrp, dif) |>
    gt_es() |>
    cols_label(casa = "", entrevistas = "Entrevistas", vox_publicado = "Publica la casa",
               vox_mrp = "MRP con esa casa", dif = "Diferencia") |>
    fmt_number(entrevistas, decimals = 0, sep_mark = ".") |>
    decimales(c(vox_publicado, vox_mrp, dif), 1) |>
    tab_source_note("VOX, % de voto válido. Publicado: media de sus estimaciones de junio a octubre de 2026. MRP: mismo modelo y tabla, con el efecto de esa casa en vez de la casa media; participación del 70,4 %.")
}

tabla_escanos_casa <- function() {
  lee("figuras_seguimiento_mrp_70.rds")$por_casa |>
    mutate(txt = sprintf("%s (%s-%s)", num(media), num(lo), num(hi))) |>
    select(metodo, partido, txt) |>
    pivot_wider(names_from = partido, values_from = txt) |>
    arrange(desc(metodo)) |>
    gt_es() |>
    cols_label(metodo = "") |>
    tab_source_note("Escaños, media e intervalo del 90 %. UPN sumado al PP. El seguimiento incluye el error histórico de las encuestas; el MRP, no.")
}

tabla_abstencionistas <- function() {
  cifras()$abst_ideologia |>
    mutate(txt = sprintf("%s (%s)", num(vox), n)) |>
    select(casa, ideol5, txt) |> arrange(ideol5) |>
    pivot_wider(names_from = ideol5, values_from = txt) |>
    gt_es() |>
    cols_label(casa = "", izq = "Izquierda", cizq = "Centro-izq.", centro = "Centro", cder = "Centro-der.", der = "Derecha") |>
    tab_source_note("Abstencionistas del 23-J que dicen VOX (voto + simpatía), % y entrevistas entre paréntesis, por ideología declarada. CIS: teléfono; las demás: panel online.")
}

# ---- 6. El recuerdo que se olvida ----------------------------------------------------

tabla_recuerdo_3420 <- function(recuerdos = c("PSOE", "ABST", "VOX")) {
  lee("recuerdo_jovenes_3420.rds")$cociente |>
    filter(rec %in% recuerdos) |>
    select(edad, rec, c_3420, c_2026) |>
    pivot_wider(names_from = rec, values_from = c(c_3420, c_2026)) |>
    select(edad, unlist(lapply(recuerdos, \(r) paste0(c("c_3420_", "c_2026_"), r)))) |>
    gt_es() |>
    cols_label(.list = c(list(edad = "Edad (2026)"),
                         setNames(rep(list("2023", "2026"), length(recuerdos)),
                                  unlist(lapply(recuerdos, \(r) paste0(c("c_3420_", "c_2026_"), r)))))) |>
    (\(g) Reduce(\(g, r) tab_spanner(g, r, paste0(c("c_3420_", "c_2026_"), r)), recuerdos, g))() |>
    decimales(-edad, 2) |>
    tab_source_note("Cociente % en la encuesta / % en la población (1 = como la población). 2023: postelectoral del CIS (estudio 3420), con 3 años más de edad para seguir a cada generación. 2026: las cuatro casas.")
}

# ---- 7. Lo que aguanta: el voto por provincia ------------------------------------------

provincia_estable <- function() cifras()$provincia_estable

# ---- Anexo: Stan frente a NumPyro -------------------------------------------------------

tabla_numpyro_stan <- function() {
  lee("compara_numpyro_stan_semilla_mn_lr.rds") |>
    select(bloque, n_par, z_max, sd_cociente_mediana) |>
    gt_es() |>
    cols_label(bloque = "", n_par = "Parámetros", z_max = "|z| máximo", sd_cociente_mediana = "sd NumPyro / sd Stan (mediana)") |>
    decimales(c(z_max, sd_cociente_mediana), 2) |>
    tab_source_note("Mismo modelo y mismos datos. z = (media NumPyro - media Stan) / sd posterior de Stan.")
}

# ---- Problema 5: ¿cada territorio con su curva de edad? (61_problema5_binomiales.R) ----

problema5 <- function() lee("problema5_binomiales.rds")

tabla_pendiente_edad <- function() {
  problema5()$pendiente_edad |>
    gt_es() |>
    cols_label(edad = "Edad", b = "Pendiente de ctx", ee = "Error estándar") |>
    decimales(c(b, ee), 2) |>
    tab_source_note("Binomial de VOX frente al resto. ctx = log(% de VOX en la provincia el 23-J) - log(% en España). Con casa, mes, sexo, edad, estudios, recuerdo, comunidad y provincia.")
}

tabla_dentro_muestra <- function() {
  problema5()$dentro_muestra |>
    gt_es() |>
    cols_label(grupo = "", entrevistas = "Entrevistas", observado = "Dicen VOX (%)",
               predicho = "Predicho (%)", predicho_sin_b_lp = "Predicho sin lengua (%)") |>
    decimales(c(observado, predicho, predicho_sin_b_lp), 1) |>
    tab_source_note("Entrevistados con provincia y seguridad conocidas. Predicho: media de la posterior predictiva del modelo con lengua x 18-24 (200 draws).")
}

# ---- Accesores para las cifras en línea -------------------------------------------------

vc <- function(casa, col) cifras()$vox_casa[[col]][cifras()$vox_casa$casa == casa]
ec <- function(metodo, partido) {
  e <- lee("figuras_seguimiento_mrp_70.rds")$por_casa
  e$media[as.character(e$metodo) == metodo & as.character(e$partido) == partido]
}
sc <- function(metodo, partido, col = "pct") {
  s <- cifras()$seg_celda
  s[[col]][s$metodo == metodo & s$partido == partido]
}
rc <- function(edad, rec, col) {
  r <- lee("recuerdo_jovenes_3420.rds")$cociente
  r[[col]][as.character(r$edad) == edad & r$rec == rec]
}
abst <- function(casa) {
  a <- cifras()$abst_perfil
  a$vox[a$casa == casa & a$grupo == "Se abstuvo el 23-J"]
}
origen <- function(rec, col = "puntos") { o <- cifras()$origen_vox; o[[col]][o$rec == rec] }
p5 <- function(edad) { p <- problema5()$pendiente_edad; p$b[p$edad == edad] }
lengua_b <- function(muestra = "todos") { l <- problema5()$lengua; l$b[l$prueba == "lengua x 18-24" & l$muestra == muestra] }
