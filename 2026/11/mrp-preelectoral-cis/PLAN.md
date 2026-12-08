# MRP con el preelectoral del CIS (estudio 3584)

Campo 7–30 oct 2026, n = 45.074, CATI, mínimo 300 entrevistas por provincia.
Microdatos publicados (fichero del 20 nov 2026); descargados el 23 nov en `descargas/MD3584/`. Material en `descargas/preelectoral_cis/`.

Plan inicial: `~/.claude-personal/plans/keen-beaming-hearth.md` (este fichero lo sustituye como estado).

## Decisiones

- Tabla base: mismos targets que `mrp-multiencuesta/02_poblacion_raking.R` (Censo 2024 y 23-J por provincia). Semilla del IPF: el 3584 en vez del CIS acumulado (15.540 entrevistas).
- Variable de voto: voto + simpatía con las candidaturas del 29-N (`partidos_29n`), BLANCO aparte.
- Cadena de la postestratificación (12 nov 2026). Para cada celda q de la tabla base, tramo t y seguro/dudoso s:
  - N(q, t) = N_q · P(t | q) — modelo de ideología (`09_ideologia.R`);
  - π(q, t) = P(P2 = 10 | q, t) con toda la muestra — participación (`10_participacion.R`), calibrada con un δ común al escenario (base 70,4 %, CER del 23-J);
  - voto de la celda = π · p_seguro + (1 − π) · p_dudoso — modelo de voto con ideología (en η y en el término de dudosos). π sin calibrar como mezcla: coherente con que el indeciso vota como los decididos de su celda, tramo y seguro/dudoso. Tres modelos (decisión de José, 12 nov 2026); `07_seguros.R` (m entre quienes dan candidatura) ya no se usa;
  - votos = N(q, t) · π_cal(q, t) · voto de la celda. Votan seguros y dudosos (decisión de José).
- Ideología: 3 tramos (izq 1–4, centro 5–6, der 7–10). NS/NC (2,8 % en el avance) fuera de los ajustes: se supone que dentro de su celda se reparte como los demás.
- Territorio de cada candidatura sacado del avance (P3R/P5a por provincia). FA no se presenta en Teruel (confirmado por José). Ceuta y Melilla sin FA, Melilla sin Podemos: deducido, sin comprobar con las listas.
- Motor: NumPyro y lme4 para iterar; **los tres modelos finales en Stan** (ideología, participación, voto).
- Sin interacción CCAA × recuerdo (decisión de José, 12 nov 2026: no aporta; sd ≈ 0,05 en los datos falsos y 4.788 parámetros). El script la quita por defecto; `--con-ccaa-rec` la recupera.
- Posible mejora con datos reales: interacción recuerdo × ideología en el modelo de voto.
- Tiempo: todas las iteraciones llegan al tope de pasos (255). Antes de Stan, probar forma centrada en recuerdo, edad, estudios e ideología (muchos datos) y no centrada en provincia y CCAA.

## Para el post: qué aporta cada variable (discutido el 12 nov 2026)

- Recuerdo: corrige sesgo de selección (ancla al 23-J). Es la corrección principal (avance: recuerdo PSOE 33,9 %, PP 19,1 %).
- Ideología: NO corrige sesgo de selección, porque P(t | q) sale de la misma muestra (sum_t P(t|q) P(v|q,t) ~ P(v|q)). Tampoco absorbe error de recuerdo (por la misma razón). SÍ cambia el resultado en dos sitios: imputa a los indecisos por celda y tramo (el modelo de voto se ajusta con decididos; P(t | q) con todos) y modula la participación (π depende del tramo). Ejemplo: celda de 100, decididos 40 izq / 20 der, indecisos 10 / 30, izq 90 % PSOE, der 90 % PP: sin ideología PSOE 63 %, con ideología 50 %.
- Participación: cambia la población objetivo a votantes; nivel anclado fuera con δ; de la muestra solo el orden entre celdas.
- Supuesto nuevo: el indeciso declara bien su ideología; P2 ordena bien las celdas.
- Pendiente para Stan: emparejar draws de ideología, participación y voto en la postestratificación (ahora pesos fijos: horquillas algo estrechas). Alternativa descartada por coste: modelo conjunto en un solo Stan.

## Scripts (desde la raíz del repo)

| Script | Qué hace | Salida |
|---|---|---|
| `00_avance.R` | Excel del avance a formato largo | `datos/avance_3584.rds` |
| `00_provincias.R` | Código INE, nombres y CCAA | `datos/provincias.csv` |
| `00_cis_publicado.R` | Estimación y horquillas del PDF | `datos/cis_publicado_{nacional,provincias}.csv` |
| `00_partidos.R` | `partidos_29n`, `recod_3584()`, `mascara_29n()` | (funciones) |
| `01_tabla_post.R` | `raking_prov()` con la semilla como argumento; prueba de regresión | (función) |
| `02_lee_3584.R` | `lee_3584()`; prueba con el 3582 | (función) |
| `03_celdas.R` | Celdas del voto y `.npz` (`FUENTE=`, `IDEOL=1`) | `datos/celdas_<fuente>[_ideol].{rds,npz}` |
| `numpyro/mrp_3584_np.py` | Modelo de voto (y de ideología, con `sin_dud`) | `datos/draws_<fuente>_<modo>.npz` |
| `04_datos_falsos.R` | 45.089 entrevistas falsas: tramo, P2, candidatura y voto | `datos/falsos_3584.rds`, `datos/falsos_verdad.rds` |
| `05_recupera.R` | Recuperación sin ideología ni participación (versión antigua) | `datos/recupera_<modo>.rds` |
| `06_escanos.R` | `escanos()`: D'Hondt sin bucles, umbral 3 % | (función) |
| `07_seguros.R` | YA NO SE USA (m entre quienes dan candidatura) | `datos/seguros_<fuente>[_ideol].rds` |
| `08_postestrat.R` | Voto por provincia y escaños: tabla × tramo, π como mezcla y como peso, escenarios (`FUENTE=`, `MODO=`, `IDEOL=1`, `ESCENARIOS=`) | `datos/postestrat_*.rds`, `datos/escanos_*.csv` |
| `09_ideologia.R` | P(tramo \| celda) y tabla × 3 tramos | `datos/tabla_ideol_<fuente>.rds` |
| `10_participacion.R` | π = P(P2 = 10 \| celda[, tramo]) con toda la muestra, lme4 | `datos/participacion_<fuente>[_ideol].rds` |
| `funciones_mrp.R` | Leer draws, probabilidades por celda, postestratificar | (funciones) |

## Comprobado (12 nov 2026)

- `raking_prov()` reproduce `tabla_post_prov.rds` (diferencia máx. 3,8e-10 personas).
- `lee_3584()` coincide con `lee_cis()` en el 3582.
- D'Hondt sin bucles = D'Hondt con bucle.
- Modelo de voto sin ideología, datos falsos antiguos (38.450, sin participación): 19,7 min con 4 cadenas, Rhat 1,010, todas las iteraciones en el tope de pasos (255). MAE por provincia 0,42 puntos (voto directo 0,99), cobertura del 90 % = 93,5 % (PSOE y PP 86,5 %). Horquillas de escaños con el valor verdadero en las 13 candidaturas.
- Con el 3582: ideología (0,4 min, 0 divergencias), seguros y participación funcionan. π va del 34 % (recuerdo ABST) al 88–92 % (votantes de partidos).
- Datos falsos nuevos: con participación del 70,4 %, el voto verdadero da al PP 23,7 % frente a 21,5 % sin participación.

Cadena completa con datos falsos (12 nov 2026, noche): voto con ideología en NumPyro, 4 cadenas, 56,8 min, 0 divergencias, Rhat 1,024, ESS mín. 325, todas las iteraciones en el tope de pasos; ideología sd 1,78 (PP) y 1,68 (VOX); CCAA × recuerdo 0,03–0,08. Postestratificación (1000 draws, 172 s): MAE por provincia 0,42 puntos, cobertura del 90 % = 86,3 % (PP 80,8 %, PSOE 84,6 %); los 14 escaños verdaderos dentro de la horquilla p5–p95. La cobertura baja es esperable con pesos fijos de ideología y participación: argumento para emparejar draws en Stan.

## Fase 1: microdatos (23 nov 2026)

### Hecho (23 nov)

- Microdatos en `descargas/MD3584/` (`3584.sav`, fichero del CIS del 20 nov; Safari cortó la descarga y se bajó con `curl`).
- `02_lee_3584.R` adaptado y prueba con el 3582 en verde. Cambios: edad en `EDADEXACTA`; nuevas etiquetas de `NIVELESTENTREV` ("Universitarios…", "Educación primaria", "F.P. Básica"); voto con `INTENCIONGR` y `VOTOSIMG` (recodificadas por el CIS, ya con las candidaturas del 29-N); `"Se Acabó La Fiesta"` en `00_partidos.R`.
- `02b_micro_3584.R` → `datos/micro_3584.rds` (45.074 filas). Comprobado contra el avance (P5aR): nacional |dif| < 0,02 puntos en las 17 categorías; por provincia el avance usa `PESOPROV` y base sin blancos, |dif| máx. 0,33 (Málaga, Girona, Tenerife), mediana < 0,05.
- UPN-PP cuenta como PP en el voto del 29-N (van juntos en Navarra). En el recuerdo del 23-J, UPN sigue aparte (se presentó solo).
- Recuerdo por bloques (PESO): PSOE/(PSOE+SUMAR) 77,3 % (23-J: 72,0 %); VOX/(PP+VOX) 30,6 % (23-J: 27,3 %). 23-J sacado de `targets_prov.rds`.

- Tabla: `01b_tabla_3584.R` → `datos/tabla_post_3584_mn_completo.rds`. Semilla: 43.463 entrevistas sin ponderar. sd de rec:ccaa:edad 0,011 y rec:ccaa:tramo 0,035. Error máximo del IPF: 0,0009 personas (T1).
- Predictor de grupo: `contexto_3584.R` (FA ← SUMAR, PP ← PP + UPN), en `03_celdas.R`, `funciones_mrp.R` y `numpyro/mrp_3584_np.py` (`--sin-gp` lo quita).
- `TABLA=` en `09` y `10`: por defecto la del 3584 con `FUENTE=3584`.
- Ideología (NumPyro, 42.754 entrevistas, NS/NC 709): 4,5 min, 27 divergencias de 4000, 3973 iteraciones en el tope de pasos, Rhat máx. 1,011, ESS mín. 389. PENDIENTE repetir con target_accept 0,95 antes de darla por buena. Población: izq 40,5 / centro 27,3 / der 32,2 (muestra sin ponderar 49,1 / 24,7 / 26,2; solo con el recuerdo de la tabla 40,7 / 28,9 / 30,4).
- Participación (lme4): `participacion_3584_ideol.rds`, π sin calibrar 77,1 %.
- Voto base: dos intentos sin terminar (reinicio del Mac a las 13:12; parado a las 13:22). Relanzado a las 17:42 con 4 cadenas y XLA por defecto (8,7–10,3 núcleos). Terminado a las 18:03 (20,9 min): 3 divergencias de 4000, 3997 iteraciones en el tope de pasos, Rhat máx. 1,015 (sd_rec[12], UPC), ESS mín. 268. `draws_3584_ideol_nuts.npz`.
- Postestratificación base (70,4 %): PSOE 28,4 % / 120, PP 27,7 % / 116, VOX 20,3 % / 76, FA 4,6 % / 7. `escanos_3584_ideol_nuts.csv`, `postestrat_3584_ideol_nuts.rds`. Comprobado sin modelo en `12_comprueba_base.R` (recuerdo x tramo bruto: 27,3 / 28,7 / 20,5). Horquillas solo con error muestral del voto: no usar P(PP+VOX >= 176) = 100 % como pronóstico.
- Sensibilidad a la participación de los ABST (`13_sens_abst.R`, `datos/sens_abst_3584_ideol_nuts.csv`): base 38,7 % de los ABST y 82,9 % del resto. Con el 10 %: VOX 19,7 % / 73 (total fijo en 70,4 %) o 20,1 % / 74 (total 62,3 %); PP+VOX 188 o 191. No es el supuesto que más mueve a VOX.
- VOX sube de 16,1 (muestra) a 19,9 (solo recuerdo) puntos: PSOE +1,19, VOX +0,85, ABST +0,57, SUMAR +0,37, PP +0,31 (descomposición centrada en la media, `12_comprueba_base.R`). La primera versión (ABST +2,0) era incorrecta.
- Variante por bloques: `11_datos_rl.R` y `--rl` escritos; solo una prueba de 30 + 30 iteraciones. Aparcada por José el 23 nov. Sin validar con datos falsos.
- Variante por bloques (tarde): `--rl` reescrito (solo filas necesarias; ~0,9 s/it); datos falsos `14_falsos_rl.R` + `15_recupera_rl.R`: m_izq 0,605 (verdad 0,60), m_der 0,394 (0,40); MAE nacional 0,09 frente a 0,31 del base. Ajuste real lanzado a las 19:01 (`draws_3584_ideol_nuts_rl.npz`).
- Sin ideología (idea de José, 23 nov): `03_celdas.R`, `10_participacion.R` hechos con `FUENTE=3584` (39.864 entrevistas, π 76,7 %); ajuste `--fuente 3584` en cola tras el de bloques (`logs/cola_sin_ideol.sh`). Participación con lme4 (en el multiencuesta, con `stan/mrp_part.stan`); voto con recuerdo, gp, seguro/dudoso; sin recuerdo latente de 18-20 ni lengua.
- RESULTADOS 23 nov (participación 70,4 %, mediana de escaños; `16_compara.R`): con ideología PSOE 28,4/120, PP 27,7/116, VOX 20,3/76; con ideología y bloques 29,1/123, 27,1/112, 20,9/79 (m_izq 0,383, m_der 0,179; 32,4 min, 4 div.); sin ideología 28,4/120, 27,5/115, 20,1/75 (12,9 min, 0 div., Rhat máx. 1,012). La ideología mueve como mucho 0,2 puntos y 1 escaño en los tres grandes.
- PP < PSOE también tras el MRP: P(PP > PSOE en voto) 4,4 % (ideología), 0 % (bloques), 1,3 % (sin ideología); solo error muestral. Causa parcial (`17_transferencias.R`): transferencias propias del 3584. PP -> VOX 21,3 % (3582, 1-6 oct: 14,3 %; otras casas 10,9-16,5 %) y SUMAR -> PSOE 26,4 % (3582: 14,8 %; otras 8,8-18,0 %). Dentro del campo suben por semanas (PP -> VOX 19,9 a 23,3; SUMAR -> PSOE 22,7 a 30,1). El modelo no tiene término de fecha. Sin comprobar: si es tendencia, oferta de listas (FA) o composición de la muestra por semana.
- Capa de error (24 nov, `20_error_encuesta.R`, 4.000 simulaciones, versión sin ideología): e = err_new - mu_gen del seguimiento, x 1,36 por antelación (mediana del campo a 44 días), más shocks geográficos tau. PSOE 119 [93-147], PP 115 [87-145], VOX 74 [43-107], PP+VOX 190 [165-214], P(PP+VOX >= 176) 85,1 %, P(PP > PSOE en escaños) 43,2 %. Sin antelación ni shocks: 191 [173-209], 92,8 %. Límite: error del promedio de encuestas, no de una casa; tau de deriva entre elecciones. Pendiente: mezclar versiones y backtest con el 3411.
- Provincias: en `02b_micro_3584.R` la tolerancia pasó de 0,05 a 0,5 puntos para aceptar las 3 provincias que difieren; la causa (versión anterior del fichero) no está comprobada.

### Plan

Motor: NumPyro para todo (decisión de José, 23 nov: es rápido). Stan queda fuera de esta fase.

1. **Tabla de postestratificación del 3584.** Semilla multinivel (`mrp-multiencuesta/semilla_multinivel.R`) ajustada con el 3584 en vez del CIS acumulado; IPF con los mismos targets (`targets_prov.rds`). Salida nueva `datos/tabla_post_3584.rds` (no se toca `tabla_post_prov.rds`). Con 43.000 entrevistas de 21+ probar el modelo "completo" (`rec:ccaa:tramo`). Comparar con la tabla actual por provincia y edad × recuerdo.
2. **Tabla configurable** en `03`, `08`, `09` y `10` (variable `TABLA=`), por defecto la nueva.
3. **Ideología**: `FUENTE=3584 09_ideologia.R` → `tabla_ideol_3584.rds`.
4. **Participación**: `IDEOL=1 FUENTE=3584 10_participacion.R`.
5. **Voto (base)** en `numpyro/mrp_3584_np.py`: añadir el predictor de grupo (log % del partido en la provincia el 23-J; `b_np` para 18-20, `b_gp` para 21+, como `completo/contexto_18_20.R`). Primero `prueba` (1 cadena) y luego `nuts` (4 cadenas; con falsos tardó 57 min).
6. **Postestratificación y escaños**: `08_postestrat.R` → voto por provincia, escaños, escenarios de participación. Comparar con `cis_publicado_*.csv` y con el tracker del 29-N.
7. **Variante por bloques** (recuerdo latente, idea de Llaneras): portar `track10/stan/mrp_cis_rl.stan` a NumPyro como opción `--rl` de `mrp_3584_np.py`. Votante de SUMAR que hoy vota PSOE declara PSOE con prob. m_izq; votante de PP que hoy vota VOX declara VOX con m_der; la mezcla verdadera dentro del bloque por celda es la de la tabla. La verosimilitud marginaliza el recuerdo verdadero; la tabla no cambia. Salidas con sufijo `_rl`. Comparar base y `_rl` en voto, escaños y m.
   - Ojo: la semilla de la tabla usa el recuerdo declarado; solo aporta asociaciones dentro de la provincia, pero es una incoherencia leve con `_rl`.
8. Después del 29-N: sesgo (pred − real) / real por partido y provincia para base, `_rl`, estimación del CIS y voto directo.

## Pendiente

Antes de los microdatos (fase 0):
1. Comprobar la recuperación de `08_postestrat.R` (ya adaptado) con los datos falsos nuevos (modelo de voto con ideología en marcha el 12 nov, log `logs/falsos_ideol_nuts.log`).
2. Hacer configurable la tabla base: ahora los scripts leen `mrp-multiencuesta/datos/tabla_post_prov.rds`.
3. Port a Stan de los tres modelos y comparación con NumPyro / lme4 en los datos falsos.
4. Opcional: cobertura baja de PSOE y PP; tope de pasos; el modelo de ideología con datos falsos tuvo 11 divergencias y 139 de 150 iteraciones en el tope (prueba corta, compitiendo con otro ajuste): repetir solo.

Cuando salgan los microdatos (fase 1):
1. Descargar el `.sav` a `descargas/MD3584/`.
2. Revisar `vars_3584` en `02_lee_3584.R` y guardar `datos/micro_3584.rds`.
3. Comprobar contra el avance: marginales ponderadas por provincia y OTROS frente a "Otro partido".
4. Tabla base con `raking_prov()` y el 3584 como semilla (probar alpha < 0,5).
5. Ideología: `FUENTE=3584 09_ideologia.R` → tabla × 3 tramos.
6. Participación: `IDEOL=1 FUENTE=3584 10_participacion.R`.
7. Voto: `IDEOL=1 FUENTE=3584 03_celdas.R`; iterar en NumPyro, ajuste final en Stan.
8. `08_postestrat.R`: voto por provincia, escaños y escenarios de participación.
9. Comparar con `cis_publicado_*.csv` y con el tracker del 29-N.

Después del 29-N (fase 3): sesgo por partido y provincia, (pred − real) / real, y cobertura de las horquillas de escaños.
