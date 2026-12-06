# Esbozo: un mundo que no se sature, con regiones y depredadores con preferencias

Este documento es un plan, no algo implementado (salvo donde se dice). Sale de una pregunta: ¿qué
paso biológico falta para que aparezcan organismos con estrategias, formas y comportamientos
distintos? La respuesta corta es **nichos**: varias maneras de ganarse la vida, con costos que
impidan ser bueno en todo, repartidas en un mundo que no sea igual en todas partes.

El primer paso, **recursos múltiples** (luz, nutrientes y restos), ya está en el motor (etapa 24 de
la bitácora). Acá se esbozan los dos siguientes y cómo evitar que el mundo se llene enseguida.

---

## 1. Por qué el mundo se satura y cómo evitarlo

**Qué pasa hoy.** Con «Equilibrado» en 1024 × 1024 hay unas 616.000 células a los 1.600 ticks. La
población llega a su capacidad de carga (K) en pocas generaciones y la comida alcanza en casi todo
el mapa, así que las células lo cubren de punta a punta.

**El principio.** K ≈ alimento que entra por tick ÷ lo que gasta cada célula por tick. Hay cuatro
palancas, y no hacen lo mismo:

| Palanca | Qué cambia | Efecto |
|---|---|---|
| **Más superficie** (mundo 2048) | El mismo tope de células en 4× el área | Si la comida por área es la misma, la población crece 4× y choca con el tope: hay que bajar la productividad por área |
| **Productividad en manchas** | La comida se concentra en oasis | Hay zonas llenas y zonas vacías: queda espacio para moverse, migrar y colonizar |
| **Ciclo celular mínimo** | Cuánto tarda una célula en volver a dividirse | El mundo tarda más en llenarse (r más bajo), pero K no cambia |
| **Costo del espacio** | Mantenimiento que sube con la presión | Baja K donde hay apiñamiento (inhibición por contacto: ya existe como `crowdLimit`) |

**Qué ya se puede usar:**
- Mundo de **2048 × 2048** (mismo tope de 1 millón de células, menos denso).
- **Ciclo celular mínimo** (`cycleMin`).
- **Franjas de luz** (`lightBands`): la primera región real.

La receta para «no saturado» combina tres cosas: menos productividad por área, manchas y un ciclo
celular de unas decenas de ticks.

**Cómo medirlo.** `FSimLab.niche` cuenta la **ocupación**: la fracción de casillas de 4 × 4 con al
menos una célula. «Equilibrado» da 0,99, o sea saturado. El objetivo es 0,3 a 0,6: hay vida
densa en algunas zonas y espacio libre en otras.

---

## 2. Un mundo con regiones

**Idea.** Hoy el mundo cambia en *cuánto* alimento hay. Falta que cambie *qué conviene hacer*. Cada
casilla del mundo tendría una **región** que modifica localmente algunos parámetros:

| Región | Luz | Nutrientes | Restos | Otros | Estrategia que favorece |
|---|---|---|---|---|---|
| **Aguas someras** | mucha | medios | pocos | — | fotosintéticas, formas planas y extendidas (cuanta menos sombra propia, mejor) |
| **Fondo profundo** | nada | pocos | muchos («nieve marina» que cae de arriba) | — | descomponedoras, lentas y baratas |
| **Fumarolas** | nada | altísimos en puntos | — | toxicidad alta (`sigTox` local) | quimiótrofas resistentes, colonias densas alrededor de la fuente |
| **Arrecife** | media | media | media | refugio: el mordisco rinde menos | formas porosas o con cavidades; presas pequeñas |
| **Mar abierto** | media | escasos y móviles | — | moverse cuesta menos | nadadoras, cazadoras activas |

**Cómo implementarlo:**

1. **Mapa de regiones.** Al reiniciar se genera, con la semilla, un campo de baja frecuencia: 2 o 3
   octavas de ruido y un umbral por región. Ocupa 4 floats por casilla (pesos de cada región, para
   que las fronteras sean graduales: **ecotonos**). Cuesta lo mismo que el campo de nutrientes.
2. **Modificadores locales.** `lightAt`, `capacityAt`, el mordisco, `sigTox` y `moveCost` se
   multiplican por el peso de la región de la casilla. Es la misma forma en que hoy actúan las
   franjas de luz, sólo que con más dimensiones.
3. **Barreras.** Una franja de desierto (sin ningún recurso) entre regiones separa poblaciones.
   Ahí puede pasar **especiación alopátrica**: linajes que divergen porque no se cruzan... en un
   mundo clonal, porque no compiten. Si la barrera es intermitente (sube y baja con las
   estaciones), hay migración ocasional.
4. **Vista.** Un modo «Regiones» del fondo, con un tono suave por región, y la región de la célula
   seleccionada en el inspector.

**Qué medir:**
- **Composición por región.** Fracción de cada estrategia en cada región: diversidad β (cuánto
  difieren las regiones entre sí).
- **Diferenciación genética.** Distancia media entre genomas de una misma región frente a la
  distancia entre regiones (un análogo de F_ST).
- **Clinas.** Cómo cambia un gen (por ejemplo, la porosidad) a lo largo de un gradiente.
- **Prueba de trasplante.** Llevar un organismo de una región a otra y medir si le va peor. Si es
  así, hay **adaptación local**, la prueba clásica de ecología evolutiva (los trasplantes
  recíprocos).

**Qué ya hay.** Las franjas de luz son una región de una sola dimensión. En las corridas de prueba
las fotosintéticas viven en la franja iluminada (luz media recibida ≈ 0,7, contra 0,5 si
estuvieran al azar).

---

## 3. Depredadores con preferencias

**Qué pasa hoy.** Una depredadora muerde a cualquier célula ajena más chica que su boca. No le
importa *quién* es, así que la presa más común no paga ningún costo por ser común. En la
naturaleza pasa lo contrario: los depredadores forman una **imagen de búsqueda** (Tinbergen) y
cambian a la presa más abundante (**prey switching**, Murdoch, 1969). En microbios, los virus y
los protistas que «matan al ganador» (Thingstad, 2000) mantienen cientos de linajes en el mismo
lugar.

> **Implementado** (etapa 25 de la bitácora), con un cambio importante respecto del plan: la
> imagen de búsqueda heredada no funcionó, porque las presas escapan por mutación más rápido de lo
> que las cazadoras las alcanzan. Funciona cuando **se aprende**: cada cazadora corre su imagen hacia
> la firma de las presas que encuentra, y sus hijas la heredan. El gen 20 queda como imagen innata
> de partida. Resultado: la firma rara gana más con preferencias que sin ellas en 8 de 9
> comparaciones pareadas. La especificidad, en cambio, evoluciona hacia generalista (σ ≈ 0,2–0,4).

**Propuesta original: tres genes nuevos** (bloque 3 del genoma, genes 19 a 21, hoy libres):

| Gen | Nombre | Qué hace |
|---|---|---|
| 19 | **Firma** | Un rasgo químico de superficie de cada célula (un ángulo de 0 a 1, como el tono de linaje pero heredado aparte). Es neutro para la presa: sólo sirve para que la reconozcan. |
| 20 | **Imagen de búsqueda** | La firma que la depredadora prefiere (otro ángulo de 0 a 1). |
| 21 | **Especificidad** | Cuánto se concentra en su preferida. |

**El mordisco efectivo** sería:

```
coincidencia = exp(−d² / 2σ²)          d = distancia circular entre firma de la presa e imagen de búsqueda
rinde        = bite · (1/σ)^0,5 · coincidencia / normalización
```

- **Compromiso especialista/generalista.** Con σ chico (especialista) el mordisco a la preferida
  rinde mucho más, pero casi nada a las demás. Con σ grande (generalista) muerde a todas, pero
  poco. Es el mismo tipo de compromiso convexo que ya usan los oficios del soma y los recursos.
- **Dinámica esperada.** La presa más común atrae depredadoras especializadas en su firma. Entonces
  conviene tener una firma rara, y la firma de las presas deriva y se diversifica. Las depredadoras
  la persiguen: una **Reina Roja** sobre la firma. Así se mantiene la diversidad de presas, y debería
  verse en el gráfico de linajes (Muller) como un recambio constante.
- **Defensas distintas.** Si además se agrega un gen de **toxicidad** (la presa daña a quien la
  muerde, y cuesta energía), puede aparecer **aposematismo**: presas tóxicas con firma llamativa
  que las depredadoras aprenden... en este caso, *evolucionan* a evitar. Es un paso más.

**Implementación:**
1. Tres genes en el bloque 3, sembrados al azar.
2. En `thinkCell`, en el bucle de vecinas donde se calcula `bm` (el mordisco), multiplicar por la
   coincidencia. La firma de la vecina se lee de su genoma (`metaB[j].w`), igual que hoy se leen
   sus funciones de soma.
3. **Vista:** un modo «Firma» (tono = firma; en las depredadoras, borde con su imagen de búsqueda).
4. **Inspector:** «busca firma 0,62 (especialista)».

**Qué medir:**
- **Seguimiento.** Correlación en el tiempo entre la firma más común de las presas y la imagen de
  búsqueda media de las depredadoras. Si hay prey switching, la segunda sigue a la primera con
  retraso.
- **Diversidad de firmas** (número efectivo, e^H) con y sin preferencias. La predicción es que
  sea mayor con preferencias.
- **Ventaja de lo raro.** Prueba de competencia: sembrar una firma al 5 % y otra al 95 % con el
  resto del genoma idéntico. Si la rara crece, hay **selección dependiente de la frecuencia
  negativa**, el mecanismo que mantiene la diversidad.

---

## 4. Orden sugerido

1. **Mundo sin saturar.** Hecho: el escenario «Nichos» queda con una ocupación de 0,43 a 0,64.
2. **Depredadores con preferencias.** Hecho, con la imagen de búsqueda aprendida: ser raro da
   ventaja. Falta que aparezcan especialistas y probar la toxicidad (aposematismo).
3. **Regiones.** Hecho (etapa 26 de la bitácora): cinco regiones con fronteras graduales; la
   diferencia de composición entre zonas se triplica. Barreras: hechas (etapa 27), como paredes
   con pasos en lugar de desierto; la divergencia genética entre regiones casi se duplica.
   Organismos en regiones: hecho (etapa 28); los organismos se mantienen el triple que en el
   ambiente simple, pero todavía sin una forma propia de cada región.
   Faltan barreras que suban y bajen con las estaciones, los trasplantes recíprocos y que las regiones premien formas distintas (porosidad) en «Organismos complejos».
