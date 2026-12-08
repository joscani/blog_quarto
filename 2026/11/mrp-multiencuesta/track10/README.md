# Tracking 40dB Día 10 como MRP de una sola casa

Cocina autocontenida (patrón `sintrec/`): el tracking del Día 10 de 40dB
(campo 17-21 nov 2026, n = 2.000 CAWI, panel CINT) entra solo en
`stan/mrp_cis.stan` — el modelo de una sola encuesta, sin efecto casa ni filas
mezcla. La tabla de postestratificación es la de producción
(`../datos/tabla_post_prov.rds`: censo 66600 + 23-J por municipio, IPF,
provincia × sexo × edad × edu × recuerdo), para que el resultado sea comparable
con el modelo de las casas.

## Orden de ejecución

```
Rscript 01_armoniza_track.R     # -> datos/enc_track10.rds
Rscript 02_celdas_track.R       # -> datos/celdas_voto_track.rds, celdas_part_track.rds
Rscript 03_datos_stan_track.R   # -> datos/datos_track10.rds
Rscript 04_ajusta_track.R       # modo <- "prueba" | "nuts" -> fit/estim
Rscript 05_post_escanos_track.R # -> post_celdas_track10.rds, escanos_track10_*.csv/png
Rscript 06_contraste_track.R    # vs informe publicado y vs multiencuesta
```

Para el día 11 (y siguientes) del tracking: cambiar `estudio` y `fichero` en
`01_armoniza_track.R` (y el `mes` si cambia). El resto no se toca.

## Decisiones

- **Edad**: el tracking trae la edad exacta (18-92), así que el tramo 18-20/21-24
  se separa como en producción. Los 62 "no tenía edad" del recuerdo caen todos
  exactamente en 18-20 (mejor que en Ateneo, donde la regla era aproximada):
  cero 21+ que digan no tener edad y cero 18-20 que digan haber votado.
- **AA**: el cuestionario la ofrece (31 menciones en p2), así que entra como en
  el CIS, sin máscara `sin_aa`. **AC (Aliança Catalana) no se ofrece**: va a
  "Otro" -> OTROS, igual que en MIC y Ateneo.
- **CC**: la etiqueta es larga ("Coalición Canaria – Municipalistas Primero
  Canarias (CCa – 1º CAN)"); `recod_track()` la reconoce (la de producción,
  `recod_partido_otras`, solo casaba la etiqueta corta).
- **Ponderación**: celdas con recuentos sin ponderar (como el resto del
  pipeline). `ponde` se usa solo para la validación contra la tabla del informe.
- **Recuerdo**: NS/PNC como NA (fuera del modelo), igual que producción. La
  variante latente (lección 5) no se ha tocado: aquí NO_PODIA no está
  confundido con el tramo, porque la edad es exacta.
- **Participación**: p1 0-10 (99 = NS, 31 casos fuera); "seguro" = 10 (72 %
  bruto); calibrada al 70,4 % del 23-J (misma `part_obj` que producción).
- **Validación de la cocina**: la intención bruta ponderada con `ponde`
  reproduce la tabla "Intención de voto" del informe (p. 17) con desviación
  máxima 0,0 pp.

## Resultados (ajuste nuts: 4 x 1000, seed 2026, 10,9 min; 0 divergencias,
12/4000 en max_treedepth, Rhat máx 1,008, ESS bulk mín 587)

Electorado (% votos válidos): PP 32,2 / PSOE 28,6 / VOX 17,5 / SUMAR 4,9 /
OTROS 6,3. Escaños: PP 138 (127-149), PSOE 118 (108-127), VOX 60 (51-70),
SUMAR 6, ERC 9. P(PP+VOX >= 176) = 0,999.

## Contraste con lo publicado (06_contraste_track.R)

- Voto (p. 6 del informe, % válidos): PP 31,9 vs 32,2 (MRP) y VOX 16,9 vs 17,5
  casi clavados; la diferencia grande es PSOE: 31,6 publicado vs 28,6 MRP.
  La estimación de 40dB baja el PSOE bruto (41,6 % sobre válidos con su propia
  tabla de intención) hasta 31,6 con su segmentación por recuerdo; nuestro MRP
  lo deja en 28,6. Diferencia de método, no de datos: la validación del punto
  anterior confirma que partimos de la misma muestra.
- Escaños (p. 8): ellos publican bloques (131 vs 125, Otros 32, Vox 54 (49-59));
  el MRP da Vox 60 y PP+VOX con mayoría casi segura. El bloque grande de ellos
  (131, 125-136) no es descomponible por partido desde el PDF sin ambigüedad.
- Multiencuesta (casa media de `estim_separado_nuts.rds`, la fase 3, no el
  modelo final de `completo/`): el tracking mueve PP +4,6, PSOE +2,3,
  VOX -2,0, SUMAR -1,8, PODEMOS -1,7 frente a esa referencia antigua.

## No hecho a propósito

- No se ha tocado ningún script de producción (01-16, stan/, numpyro/, rtmb/),
  ni `encuestas.rds`, ni la carpeta `sintrec/`.
- No se ha renderizado nada del site.

## Consistencia del método de estimación de 40dB (08_consistencia_40db.R, pre1/)

Pregunta: ¿el salto PSOE 29,9 -> 31,6 entre el preelectoral I y el tracking es
de los datos o del estimador? Hallazgos:

- El bruto (ponde) de las dos encuestas reproduce sus tablas al decimal
  (dif máx 0,05 pp): partimos de los mismos datos que ellos.
- Su "Estimación de voto" NO es el bruto: aplica un lift fuerte y asimétrico
  (PP +8,4/+6,1; PSOE -3,0/-1,9; VOX estable ~-2,5). El lift del PP cambia
  2,3 pp entre encuestas: el efecto del método no es constante.
- Las notas metodológicas no documentan la estimación (terminan en la
  ponderación): el paso es una caja negra.
- Las transiciones recuerdo -> intención son estables entre las dos encuestas:
  los datos brutos se movieron poco y de forma coherente.
- Test con método congelado (nuestro MRP, mrp_cis.stan, sobre las dos
  encuestas): PSOE 27,7 -> 28,6 (+0,9), PP 29,2 -> 32,2 (+3,0),
  VOX 19,4 -> 17,5 (-1,9). El bruto y el MRP van en la misma dirección
  (PP arriba, PSOE casi plano, VOX abajo); su estimación publicada aplana
  al PP (+0,0 pese a +2,0 bruto) y duplica el movimiento de PSOE.

Veredicto: no se puede demostrar un "cambio de método" (no hay método
documentado que cambiar), pero su serie publicada no es reproducible desde
sus propios microdatos con ninguna regla estable que hayamos probado, y sus
movimientos relativos (PSOE sube, PP plano) contradicen la dirección que dan
sus propios datos brutos. La subida de PSOE en la serie del tracking es del
estimador, no del electorado.
