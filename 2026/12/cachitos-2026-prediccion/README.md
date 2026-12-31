# Nochevieja a Cachitos 2026: predicción registrada antes de la emisión

Hecho el 31 de diciembre de 2026, antes del programa. No se cambia después.

## Ficheros

- `prediccion.R`: lee los rótulos de 2019 a 2025, cuenta menciones y ajusta el modelo.
- `menciones_detalle.csv`: cada rótulo contado, para revisarlo a mano.
- `menciones_2019_2025.csv`: menciones por persona y año.
- `prediccion_modelo.csv`: Poisson multinivel (persona, año, persona × año). Solo conoce el pasado.
- `prediccion_claude.csv`: predicción a juicio de Claude, escrita antes de ver la del modelo. Usa noticias de diciembre de 2026.
- `sucesos_claude.csv`: probabilidades de sucesos de sí o no.
- `rotulos_falsos.csv`: 20 rótulos escritos por Claude antes del programa. **No mirar si se va a jugar a distinguirlos.**

## Reglas de evaluación

1. Las menciones se cuentan con las expresiones regulares de `prediccion.R`, sin cambiarlas.
2. Para comparar con los años anteriores se usa la misma extracción: 1 de cada 200 fotogramas, con el recorte y el OCR de siempre. La extracción nueva encuentra más rótulos y no vale para esta comparación.
3. El modelo supone 632 rótulos, los de 2025. Si el número real es otro, se repite la predicción solo con ese dato cambiado y se publican las dos.
4. Menciones: error absoluto medio y número de personas dentro del intervalo del 80 %.
5. Sucesos: puntuación de Brier. Cada suceso se comprueba leyendo los rótulos.

## Límites

- Las 14 personas se eligieron mirando los datos de 2019 a 2025. Eso favorece a quienes ya salieron.
- El modelo no sabe que hubo elecciones el 29 de noviembre.
- Con datos hasta 2024, el intervalo del 80 % acertó en 12 de 14 personas de 2025. Es una sola prueba.

## Huella de los rótulos falsos

`rotulos_falsos.csv` se publica después del programa. Su SHA-256, fijado antes de la emisión, es:

`a509cbbc97f7fe12e525bd427acdfe29c9fa34b536502a910136d0b2e929477f`
