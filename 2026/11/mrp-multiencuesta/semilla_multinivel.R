# Semilla multinivel del IPF (experimento del 15 nov 2026).
# La usan 02_poblacion_raking.R (NIVEL_SEMILLA=multinivel) y
# completo/38_compara_semilla_edad_rec.R (validación y bootstrap).
#
# P(rec | CCAA, sexo, edad, estudios) con un log-lineal de Poisson sobre los
# recuentos del CIS (equivale a una multinomial del recuerdo en cada celda):
#
#   n ~ 0 + celda + rec                     celda = CCAA x sexo x edad x estudios
#       + (1 | rec:edad) + (1 | rec:sexo) + (1 | rec:edu)   asociaciones nacionales
#       + (1 | rec:ccaa) + (1 | rec:ccaa:edad)                lo propio de cada CCAA
#   modelo = "completo" añade (1 | rec:sexo:edad) + (1 | rec:ccaa:tramo)
#   (tramos 21-34, 35-64, 65+). Los dos modelos se fijaron antes de ver resultados.
#
# Tras el IPF, rec y rec:ccaa se cancelan (los absorbe el target provincia x
# recuerdo); lo que llega a la tabla son los términos que varían dentro de la provincia.
#
# Las interacciones son aleatorias: el modelo decide cuánto se acerca cada
# comunidad (y cada edad dentro de ella) al perfil nacional. No hay alpha.
# Ceros estructurales: fuera del modelo. Solo edad 21+ y sin NO_PODIA; un partido
# regional solo entra en las filas de su territorio. En 18-20, P(NO_PODIA) = 1.
#
# sd_fija (16 nov 2026): vector con nombre, p. ej. c("rec:ccaa:tramo" = 0.15), que
# fija la sd de esos términos en vez de estimarla (glmmTMB, map + start). NULL = todo
# estimado, como antes.
#
# modelo = "simple" (16 nov 2026): completo sin (1 | rec:ccaa:edad); la edad propia
# de cada CCAA solo por tramos (compiten por la misma señal y los dos daban sd 0).
# priors (16 nov 2026): data.frame de priors de glmmTMB (estimación MAP), p. ej.
# data.frame(prior = "gamma(0.2, 2)", class = "ranef_sd", coef = "rec:ccaa:tramo").
#
# Devuelve un array CCAA x sexo x edad x edu x rec (cada celda suma 1).

p_rec_multinivel <- function(sd, ccaa_lv, sexo_lv, edad_lv, edu_lv, rec_lv, territorio,
                             modelo = c("aditivo", "completo", "simple"), detalle = FALSE,
                             sd_fija = NULL, priors = NULL) {
  modelo <- match.arg(modelo)
  edades <- setdiff(edad_lv, "18-20")
  recs <- setdiff(rec_lv, "NO_PODIA")
  rejilla <- expand.grid(ccaa = ccaa_lv, sexo = sexo_lv, edad = edades, edu = edu_lv,
                         rec = recs, stringsAsFactors = FALSE)
  regional <- intersect(names(territorio), recs)
  fuera <- rejilla$rec %in% regional &
    !mapply(function(r, cc) cc %in% territorio[[r]], rejilla$rec, rejilla$ccaa)
  rejilla <- rejilla[!fuera, ]
  rejilla$celda <- paste(rejilla$ccaa, rejilla$sexo, rejilla$edad, rejilla$edu)
  rejilla$tramo <- ifelse(rejilla$edad %in% c("21-24", "25-34"), "21-34",
                          ifelse(rejilla$edad == "65+", "65+", "35-64"))

  n <- sd |>
    dplyr::filter(as.character(edad) %in% edades) |>
    dplyr::count(ccaa = as.character(ccaa), sexo = as.character(sexo),
                 edad = as.character(edad), edu = as.character(edu), rec = as.character(rec))
  datos <- dplyr::left_join(rejilla, n, by = c("ccaa", "sexo", "edad", "edu", "rec"))
  datos$n[is.na(datos$n)] <- 0
  # recuerdos imposibles en los datos (partido regional fuera de su territorio)
  perdidos <- sum(n$n) - sum(datos$n)
  # celdas sin entrevistas no aportan nada a la multinomial
  con_datos <- ave(datos$n, datos$celda, FUN = sum) > 0
  ajuste <- datos[con_datos, ]
  ajuste$celda <- factor(ajuste$celda)
  ajuste$rec <- factor(ajuste$rec, levels = recs)

  f_base <- n ~ 0 + celda + rec + (1 | rec:edad) + (1 | rec:sexo) + (1 | rec:edu) +
    (1 | rec:ccaa) + (1 | rec:ccaa:edad)
  formula <- switch(modelo,
    aditivo = f_base,
    completo = update(f_base, . ~ . + (1 | rec:sexo:edad) + (1 | rec:ccaa:tramo)),
    simple = n ~ 0 + celda + rec + (1 | rec:edad) + (1 | rec:sexo) + (1 | rec:edu) +
      (1 | rec:sexo:edad) + (1 | rec:ccaa) + (1 | rec:ccaa:tramo))
  stopifnot(is.null(sd_fija) || is.null(priors))
  ctrl <- glmmTMB::glmmTMBControl(optCtrl = list(iter.max = 2000, eval.max = 4000))
  if (is.null(sd_fija)) {
    fit <- glmmTMB::glmmTMB(formula, family = poisson, data = ajuste, control = ctrl,
                            priors = priors)
  } else {
    # theta = log(sd), un valor por término, en el orden de condReStruc
    obj <- glmmTMB::glmmTMB(formula, family = poisson, data = ajuste, doFit = FALSE)
    terminos <- sub("^1 \\| ", "", names(obj$condReStruc))
    stopifnot(all(names(sd_fija) %in% terminos), all(sd_fija > 0))
    fija <- match(names(sd_fija), terminos)
    theta0 <- rep(0, length(terminos))
    theta0[fija] <- log(sd_fija)
    mapa <- seq_along(terminos)
    mapa[fija] <- NA
    fit <- glmmTMB::glmmTMB(formula, family = poisson, data = ajuste, control = ctrl,
                            start = list(theta = theta0), map = list(theta = factor(mapa)))
    sd_ok <- unlist(lapply(glmmTMB::VarCorr(fit)$cond, function(v) attr(v, "stddev")))
    stopifnot(max(abs(sd_ok[paste0(names(sd_fija), ".(Intercept)")] - sd_fija)) < 1e-8)
  }
  # convergencia: hessiano definido positivo y nlminb sin aviso
  stopifnot(isTRUE(fit$sdr$pdHess), fit$fit$convergence == 0)

  # predicción: la celda es una constante dentro de cada celda y se cancela al
  # normalizar, así que se usa la misma para todas las filas
  nuevo <- rejilla
  nuevo$celda <- factor(levels(ajuste$celda)[1], levels = levels(ajuste$celda))
  nuevo$rec <- factor(nuevo$rec, levels = recs)
  eta <- predict(fit, newdata = nuevo, type = "link", re.form = NULL, allow.new.levels = TRUE)
  eta <- eta - ave(eta, rejilla$celda, FUN = max)
  p <- exp(eta) / ave(exp(eta), rejilla$celda, FUN = sum)

  out <- array(0, c(length(ccaa_lv), length(sexo_lv), length(edad_lv), length(edu_lv), length(rec_lv)),
               list(ccaa = ccaa_lv, sexo = sexo_lv, edad = edad_lv, edu = edu_lv, rec = rec_lv))
  out[cbind(match(rejilla$ccaa, ccaa_lv), match(rejilla$sexo, sexo_lv), match(rejilla$edad, edad_lv),
            match(rejilla$edu, edu_lv), match(rejilla$rec, rec_lv))] <- p
  out[, , "18-20", , "NO_PODIA"] <- 1
  stopifnot(!anyNA(out), all(abs(apply(out, 1:4, sum) - 1) < 1e-9))
  if (detalle) {
    attr(out, "sd") <- unlist(lapply(glmmTMB::VarCorr(fit)$cond, function(v) attr(v, "stddev")))
    attr(out, "perdidos") <- perdidos
    attr(out, "filas") <- nrow(ajuste)
    attr(out, "fit") <- fit
    attr(out, "convergencia") <- fit$fit$convergence
    attr(out, "datos") <- ajuste
  }
  out
}
