# FSim · vida unicelular

Visualizador en el navegador de una simulación de vida unicelular: hasta un millón de células (puntos) que se alimentan, crecen, se dividen con mutación, se depredan, se comunican y mueren. Nada está programado para producir colonias, patrones o «organismos»: aparecen por selección natural.

## Abrirlo

**Online:** https://darthfafo.github.io/FSim/ (Chrome, Edge o Safari 18+ con WebGPU). Arranca en «Organismos complejos»: pulsa **Ir a un organismo** (o `O`) para saltar a uno y seguirlo. Con `?escenario=equilibrado` (o cualquier otro id) arranca en otro escenario.

**Presentación:** https://darthfafo.github.io/FSim/presentacion/ · qué es FSim, cómo evolucionó y los principios que usa, en una página.

**Conectoma de la mosca:** https://darthfafo.github.io/FSim/conectoma/ · el cerebro entero de *Drosophila* (FlyWire 783: 138.639 neuronas, 15,1 M conexiones) como red de neuronas integradoras con fuga en WebGPU, con el modelo de Shiu et al. (2024). Se estimulan grupos sensoriales (azúcar, amargo, agua, antenas…) o neuronas sueltas, se silencian otras y se ve la actividad en 3D. «Medir 1 s» reproduce el experimento del paper. Ver [Conectoma](#conectoma).

**Bitácora del recorrido:** [BITACORA.md](BITACORA.md): de un punto que come a organismos con línea germinal, etapa por etapa, con lo que funcionó y lo que no.

En local:

Sírvelo en local (WebGPU necesita `http://`, no `file://`):

```bash
python3 -m http.server 8765
```

Después abre http://localhost:8765 en Chrome, Edge o Safari 18+. Si el navegador no tiene WebGPU, se usa automáticamente el motor CPU (modelo simple) y un aviso dice por qué. Los escenarios que necesitan WebGPU siguen en la lista, deshabilitados. `?cpu` en la URL lo fuerza. Si la GPU no admite el mundo elegido (pasa en celulares), se usa el más grande que entra y los demás quedan deshabilitados.

## Dos motores

| | Motor WebGPU (por defecto) | Motor CPU (respaldo) |
|---|---|---|
| Células | hasta 262 mil / 524 mil / 1 millón (mundo 512 / 768 / 1024) | ~3–15 mil |
| Conducta | red neuronal por genoma (24 → 24 → 14) | 7 genes con pesos fijos |
| Extras | adhesión, 2 señales químicas, memoria, polaridad, compartir energía, organismos multicelulares, cámara con zoom | — |

### Modelo neuronal (GPU)

- **Genoma** = cabecera (tono de linaje, dieta, masa de división, velocidad máxima) + pesos de la red en f16. Los clones comparten genoma en un banco de la GPU (8.192 en el mundo 1024). Al dividirse, con un 2 % de probabilidad (× tasa de mutación) la hija recibe una copia mutada.
- **Entradas (24):** energía, tamaño, nutrientes y su gradiente, cuántas vecinas hay y qué fracción son parientes, dirección media de parientes y de ajenas, señales A y B y su gradiente, daño recibido, 2 memorias, reloj interno, ruido y edad. Las direcciones van en el marco propio de la célula (delante / izquierda).
- **Salidas (14):** avanzar, girar, adhesión a parientes, ataque, compartir energía, emitir A, emitir B, ganas de dividirse, 2 memorias, soltar a la hija (modo cuerpos) y destino de la hija: soma o germen, y qué tipo de soma (línea germinal).
- **Ingredientes de dinámicas complejas:** la adhesión produce cadenas, membranas y cuerpos; las señales A (corto alcance) y B (largo alcance) dan patrones tipo Turing; la memoria heredada permite diferenciación; la división a lo largo del eje da filamentos; compartir energía permite cooperar; la **defensa en grupo** (cada pariente pegado reduce el mordisco recibido) premia los cuerpos multicelulares.
- **Genealogía:** cada genoma guarda el tick en que nació y su genoma padre.
- **Quórum (opcional):** cada célula suelta un poco de señal B. Dentro de una colonia B es máxima en el centro y baja hacia el borde, así que los clones reciben entradas distintas según dónde estén: es información posicional, como un morfógeno. Si además B es tóxica, el centro de las colonias densas cuesta energía.
- **Organismos (modo cuerpos, opcional):** cada célula lleva el identificador de su cuerpo y lo hereda al dividirse. Sólo se pega, comparte energía, cuenta para la defensa en grupo y percibe como «pariente» a las de su mismo cuerpo; dos cuerpos del mismo linaje ya no se funden, pero tampoco se muerden. Un cuerpo nuevo empieza cuando:
  - la red de la madre decide soltar a la hija (propágulo);
  - la hija es mutante (cuello de botella unicelular: cada organismo es un clon);
  - una célula se queda sola.

  Las **uniones** (`bond`) igualan la velocidad de cada célula con las de su cuerpo que toca, así el organismo se mueve entero en vez de desgarrarse.

  El **tamaño de cada organismo** se mide cada 64 ticks como componente conexa: células del mismo cuerpo que se tocan, por enganche y salto de punteros en la GPU. Los fragmentos sueltos con el mismo identificador cuentan aparte. El inspector muestra el organismo de la célula seleccionada y su tamaño.
- **Boca (`gape`, opcional):** una depredadora muerde de lleno organismos de hasta `gape` veces el suyo; contra uno mayor, el mordisco cae con el cuadrado de la razón. Es la hipótesis clásica del origen de la multicelularidad por depredación. El **refugio** (`gapeCap`) hace que por encima de ese tamaño ser más grande ya no proteja más: sin él, los organismos crecen hasta cubrir el mundo.
- **Contacto:** si una célula llega al tope de vecinas que examina (zonas apiñadas), su repulsión se escala con una estimación de las vecinas reales. Antes las pilas de células superpuestas no se deshacían.

## Escenarios

Desde la pestaña **Control** se elige un escenario. Cada uno reinicia con otros parámetros:

| Escenario | Qué favorece |
|---|---|
| Equilibrado | Valores por defecto. |
| Sopa primordial | Nutrientes abundantes: poblaciones enormes y competencia por el espacio. |
| Escasez | Poco alimento y estaciones duras: eficiencia y cooperación. |
| Archipiélago | Islas fértiles separadas por desierto: linajes aislados que divergen (anillos y cuerpos redondos). |
| Depredadores | Morder rinde más: carreras armamentísticas y ciclos fuertes. |
| Cooperación | Señales baratas, compartir eficiente y defensa en grupo fuerte: cuerpos multicelulares. |
| Mutación alta | Evolución rápida e inestable. |
| Multicelulares | Modo cuerpos con uniones, boca (×2) y refugio de tamaño (100 células): ~70–80 % de las células vive en miles de organismos separados (racimos, rosetas, cuerpos redondos, redes ramificadas) que se reproducen soltando propágulos. Activa el color «Cuerpo». |
| Línea germinal | Como «Multicelulares», pero la red decide si cada hija es soma (no se divide, recibe un 80 % menos de daño, gasta menos y cede su excedente al cuerpo) o germen. El germen se pega más al germen y se agrupa en el centro; un borde mantiene separados los organismos. Germen con el color de su organismo, soma con el complementario. |
| Organismos complejos | Línea germinal con tres tipos de soma cuyas funciones evolucionan (proteger, absorber, moverse), ciclo de vida con tamaño adulto heredable, cada tipo buscando su sitio según su función, con tipos distintos que se deslizan entre sí, el mismo tipo más pegajoso intercambio de vecinas y soma que se divide (hasta 4 veces) sólo en su sitio: germen dentro, soma fuera y tejidos de un mismo tipo en todas las semillas probadas. Activa el color «Tipos». **Es el escenario inicial** si hay WebGPU. |
| Nichos | Recursos múltiples: luz (con sombra, en una franja iluminada y otra oscura), nutrientes en manchas y restos de las muertas. Cada célula reparte su alimentación según tres genes, y especializarse rinde más. Mordisco más débil, ciclo celular mínimo de 40 ticks y menos fertilidad para que el mundo no se sature. Conviven fotosintéticas en la franja iluminada, consumidoras de nutrientes en la oscura y cazadoras. Las cazadoras aprenden a buscar la presa común (mordisco 0,10). Activa el color «Estrategia». |
| Regiones | Como «Nichos», en un mundo con regiones (mapa distinto con cada semilla): aguas someras (mucha luz), fondo profundo (sin luz; caen restos), fumarolas (muchos nutrientes, agua tóxica), arrecife (refugio: morder rinde menos) y mar abierto (pobre; moverse cuesta la mitad). Las fronteras son graduales. El fondo del mundo muestra cada región con un tinte. Paredes grises con algunos pasos (85 % del borde cerrado) separan las regiones. |
| Organismos en regiones | Los organismos de «Organismos complejos» en el mundo de «Regiones», con barreras y con un mordisco más suave (0,07). Los organismos se mantienen mucho mejor que en el ambiente simple (el 40 % de las células a los 8.000 ticks, contra el 12 %) y conviven cuerpos fotosintéticos, consumidores, comedores de restos y cazadores. |
| Organismos | Quórum con toxicidad leve: colonias con zonas concéntricas (centro y borde con células en otro estado), laberintos tipo Turing y campos punteados. Activa el color «Estado». |

## Colores

- **Linaje:** color heredado; colores parecidos son parientes.
- **Conducta:** rojo = ataque, verde = adhesión, azul = compartir.
- **Energía:** de morado (hambrienta) a amarillo (bien alimentada).
- **Señales:** magenta = emite A, cian = emite B.
- **Estado:** el color sale del estado de la red de cada célula (memoria y salidas). Los clones de un mismo linaje cambian de color según su posición, así que se ven capas, núcleos, bordes y tipos celulares que en «Linaje» son invisibles.
- **Tipos:** gris apagado = célula suelta; ámbar = germen de un organismo; el soma según su función: azul protección, verde absorción, magenta movimiento, y mezclas de esos colores si sus genes reparten el esfuerzo.
- **Estrategia** (con recursos múltiples): verde = luz, azul = nutrientes, ocre = restos, rojo = caza; las mezclas, en tonos intermedios. El fondo muestra los restos en pardo y la franja iluminada con un velo cálido.
- **Firma** (con depredadoras con preferencias): el tono es la firma química de cada célula; las cazadoras, pálidas, llevan el tono de la firma que buscan.
- **Cuerpo:** cada organismo con su propio tono dentro del color de su linaje; las células del borde (pocas vecinas del mismo cuerpo) brillan más. Con línea germinal, el germen lleva el color de su organismo y el soma el complementario, más oscuro: un núcleo rodeado de un anillo de otro color.

## Indicadores (arriba a la izquierda)

Lo necesario para describir el estado del sistema y repetir una corrida:

| Grupo | Indicador | Qué mide |
|---|---|---|
| Tiempo | ticks, gen. máx., estación, semilla | Tiempo simulado, generación más alta y forzamiento ambiental. Con la semilla y el escenario la corrida se puede repetir. |
| Población | células, natalidad/tick, mortalidad/tick, r/tick | Tamaño N y tasas per cápita (nacimientos o muertes por tick ÷ N); r = natalidad − mortalidad, el crecimiento neto. |
| Diversidad | genomas, linajes efectivos, depredadoras | Genomas distintos vivos; linajes efectivos = e^H, el número de Hill de orden 1 con H la entropía de Shannon del color de linaje (48 clases); fracción de células depredadoras (estructura trófica). |
| Organismos | en organismos, en ≥ 20, organismos, tamaño medio, soma | Fracción de células en organismos de 2 o más y de 20 o más; número de organismos (Σ 1/tamaño); tamaño medio del organismo en el que vive una célula (ponderado por células); fracción de soma entre las células de organismos. Sólo en modo cuerpos. |
| Estrategias | luz, nutrientes, restos, caza, efectivas | Sólo con recursos múltiples: fracción de células según su estrategia principal (genes 16–18; caza = dieta ≥ 0,4) y número efectivo de estrategias (e^H, de 1 a 4). |
| Presas | firmas efectivas, solapamiento, σ media | Sólo con depredadoras con preferencias: diversidad de firmas de las presas (e^H, 16 clases); solapamiento entre las firmas que buscan las cazadoras y las que hay (Σ min(p, q)); ancho medio de su preferencia (0,05 especialista, 0,5 generalista). |
| Energía | reserva media, masa media | Energía por unidad de masa (condición) y masa media. |

Todo se calcula en la GPU sobre todas las células vivas, cada ~32 ticks. Debajo, en gris, el rendimiento (ticks por segundo y zoom).

## Datos y linajes

- **Datos:** cifras clave (población, genomas, linajes, % de depredadoras, nacimientos por tick, generación máxima), población apilada herbívoras / depredadoras, ciclo depredador–presa en espacio de fases, linajes en el tiempo (Muller), evolución de la distribución de un rasgo (si se parte en dos bandas, hay diversificación), medias de rasgos y espacio de rasgos. Todas tienen lectura al pasar el ratón.
- **Linajes:** los 12 genomas con más clones vivos, con su cuota, edad, genoma padre y conducta media. Pasa el ratón para resaltar sus células en el mundo, haz clic para fijar el resaltado e «Ir» para centrar la cámara en su colonia. Debajo, el inspector de la célula seleccionada.

## Organismos con membrana y núcleo: qué se buscó

Con `js/lab.js` se probaron unas 120 combinaciones de parámetros con 1 o 2 semillas, de 12 a 40 mil ticks cada una. Mide los cuerpos (parientes en contacto), si el borde se comporta distinto del interior y si hay capas centro / zona media / borde.

- **Con el modelo original, ningún ajuste de parámetros lo consigue.** Más adhesión y defensa en grupo forman cuerpos, pero no se diferencian: pegarse es gratis, así que todas las células lo hacen igual. Con el tiempo los cuerpos se funden en una alfombra de un solo linaje.
- **Lo que sí funciona es el quórum con toxicidad leve** (escenario «Organismos»). Las colonias se organizan en zonas concéntricas y aparecen laberintos y campos punteados. Todo se ve con el color «Estado».
- **Organismos que se reproducen como unidad** (modo cuerpos, escenario «Multicelulares»). Funciona: entre el 45 y el 70 % de las células vive en organismos separados que fundan otros con propágulos. Sin las uniones, los cuerpos se desgarran porque cada célula empuja hacia donde quiere su red. Con la física de tejido o con toxicidad, en cambio, ganan las células sueltas.
- **Que el tamaño importe (boca).** Con la boca, la multicelularidad sube del ~50 % a entre el 70 y el 95 %. Pero sin tope los organismos crecen sin fin hasta formar redes de 50–150 mil células que cruzan el mundo. Limitar la absorción del interior (`exposure`) no lo frena, porque las redes son finas y casi todas sus células tocan el medio. El refugio de tamaño sí: con tope en 100 hay miles de organismos de mediana 15–18 células y los mayores de 200 a 4.000.
- **Lo que sigue faltando: membrana y núcleo.** En ninguna configuración la métrica detecta un borde y un centro diferenciados dentro de los organismos. Las formas aparecen (racimos, cuerpos redondos, redes), pero no la división de tareas por posición.
- **Fallo corregido por el camino:** en la GPU, `tanh` de valores grandes podía dar NaN. Entre el 5 y el 8 % de las células acababa «zombi» (estado NaN, nunca moría) en todos los escenarios. Ahora el argumento se acota y una célula con estado no finito muere. Los resultados de antes de este arreglo incluían esas células.

Parámetros experimentales del motor (por defecto apagados; se cambian desde la consola):

| Parámetro | Qué hace | Resultado en las pruebas |
|---|---|---|
| `bodies`, `bond` | Modo cuerpos y uniones (también hay casilla) | Organismos multicelulares separados de ~15 células |
| `gape`, `gapeCap` | Boca de las depredadoras y refugio de tamaño | 70–95 % multicelular; sin tope, redes gigantes |
| `exposure` | Las células rodeadas por su cuerpo absorben menos nutrientes | No limita el tamaño (las redes son finas) |
| `germline`, `somaBonus` | Línea germinal y ventaja del soma (también hay casilla y deslizador) | Ver «Del unicelular al organismo» |
| `somaTypes` | Oficios del soma: 1 coraza; 2 + absorbente; 3 + motora (también hay deslizador) | Ver «Tipos de soma» |
| `openFunctions` | Cada tipo de soma reparte protección / absorción / movimiento según 3 genes (rendimiento convexo, w^1,5) | La evolución inventa especialistas propios |
| `typeCohesion` | Genes de cohesión por tipo: mismo tipo del mismo cuerpo se pega y compacta más | Sin organelas medibles todavía |
| `typeSorting` | Cada tipo busca su profundidad según su función (germen al centro, protección al borde) | Con adhesión 3 y uniones 0,9, el soma queda hacia fuera del germen (+0,19/+0,23 de radio frente a ≈0 sin orden) |
| `mateStiffness` | Rigidez extra entre células del mismo cuerpo: la adhesión fuerte no las apila | Con ×3,5: sin apilamiento (1,0 frente a 2,6–3,3), organismos del doble de tamaño (mediana 20–27) y 59–70 % de células en organismos |
| `hetSlide` | Contactos entre tipos distintos del mismo cuerpo menos rígidos: se deslizan unas junto a otras | Con 0,8 el soma queda hacia fuera en las tres semillas probadas (+0,07 a +0,13); sin él, en una sí y en otra no |
| `homoAdh` | Adhesión extra entre células del mismo tipo (por su gen de cohesión), sin acercarlas | Con deslizamiento 0,8 y ×3: soma hacia fuera +0,11 a +0,21 en todas las semillas, sin apilar, organismos mayores (mediana 18–31); organelas débiles (0,18 en dos de tres) |
| `swapRate` | Intercambio de vecinas: vecinas de distinto tipo del mismo cuerpo cambian de sitio si así quedan junto a más células de su tipo (pesado con 1 + gen de cohesión) | Organelas ~0,3 donde hay soma frente a ~0,17 sin él; grupos de 2–5 células. Cuesta ~27 % más por tick. `swapEvery` lo hace cada N ticks (cada 2 rinde menos) |
| `somaDivs` | Divisiones que le quedan al soma nacido del germen; sus hijas son de su tipo, no mutan ni fundan organismos | Más soma (15–30 % donde era 7–9 %) y algunos dominios grandes en pantalla, pero organelas iguales en promedio y peor orden (el soma que se divide dentro se queda dentro). Sin `somaAtSite` no se activa en ningún escenario |
| `somaAtSite` | El soma sólo se divide si no está más adentro de la profundidad que le toca según su función | Con 4 divisiones: organelas en todas las semillas (0,14–0,41, media 0,25), soma hacia fuera en todas (media +0,11) y mucho más soma (16–75 %). Activado en «Organismos complejos» |
| `cellsPerFounder` | Células con las que arranca cada especie fundadora. Deslizador «Células por especie» (se aplica al reiniciar) | La interfaz arranca con 15 (antes 250): el mundo de 1024 se llena hacia los ~1000 ticks en vez de ~750, al principio hay espacio libre y conviven más linajes (18,8–24 efectivos contra 9,9–13,9), con casi la misma multicelularidad (69–71 % en organismos). Menos especies (40 × 30) llena aún más tarde pero pierde los organismos complejos (41–43 %) |
| `porosity` | Gen 15 de porosidad: un tejido poroso tiene menos contacto efectivo entre sus células (el interior come mejor con exposición, la defensa en grupo es más débil) y las separa un poco; uno denso, al revés | En competencia (mismos genomas salvo este gen, 5 semillas): sin exposición gana lo denso (0,14 de fracción porosa contra 0,36 del control) y con exposición 0,8, lo poroso (0,61 contra 0,40). Activado en «Organismos complejos» con exposición 0,8. `porForce` lo fuerza en el laboratorio |
| `resources` | Recursos múltiples: luz (`lightFlux` por casilla y tick, repartida entre las que la piden: sombra; `lightBands` = franja iluminada y oscura), nutrientes y restos de las muertas (`detFrac`, `detDecay` mineralización, `detDiff` difusión, `detYield` energía). Genes 16–18 = estrategia, con rendimiento reparto^`tradeoff`. Cada célula huele lo que come | En «Nichos» (mordisco 0,08, ciclo 40, fertilidad 0,6, manchas 4, mineralización 0,0003), 3 semillas a los 8.000 ticks: 2,2–3,4 estrategias efectivas; las de luz en la franja iluminada (0,60–0,76) y las de nutrientes en la oscura (0,17–0,34). Con mineralización 0,004 las descomponedoras desaparecían |
| `barriers` | Paredes en los bordes entre regiones (2 casillas de grosor). Cierra esa fracción del borde; los pasos quedan en tramos continuos. No se puede entrar en una pared, y una hija no nace dentro de una | Con 85 %, la divergencia genética entre regiones (F_ST) sube de 0,055 a 0,094 (3 de 3 semillas, 8.000 ticks) |
| `regions` | Mapa de regiones generado con la semilla (fumarolas como manchas, el resto con ondas lentas y un softmax: ecotonos). Cambia la luz, la capacidad de nutrientes, la lluvia de restos, el mordisco, la toxicidad y el costo de moverse según la región | β (diferencia de composición entre regiones) 0,31 contra 0,11 del control; 3,16 estrategias efectivas contra 2,60 (3 semillas, 8.000 ticks) |
| `preyPref` | Depredadoras con preferencias: firma heredable de cada célula (gen 19), imagen de búsqueda innata (gen 20) que cada cazadora corre hacia las firmas que encuentra (`learnRate`; las hijas la heredan) y especificidad (gen 21). Mordisco × (0,2/σ)^`prefPow` · e^(−d²/2σ²) | Con imagen heredada no hace nada; aprendida, la misma firma gana más siendo rara (+0,14 frente al control, 5 de 6 semillas) y pierde siendo común (−0,11, 3 de 3). Activado en «Nichos» con mordisco 0,10: 2,47 estrategias efectivas frente a 2,22 |
| `cycleMin` | Ciclo celular mínimo: ticks entre dos divisiones de una misma célula. Deslizador | Junto con menos fertilidad y manchas, la ocupación (casillas de 4×4 con alguna célula) baja de 0,99 a 0,43–0,64. Mundo de 2048 × 2048 disponible (mismo tope de células, menos denso) |
| `adultSpan` | Hasta dónde puede evolucionar el tamaño adulto: adulto = `adultMin` + `adultSpan` · sigmoide(gen 13). Deslizador «Tamaño adulto máximo» | Con 300, el gen se amontonaba contra el techo y los organismos quedaban en ~100 células; con 3000, tamaño típico ~990, 40–51 organismos de ≥ 500 (45–47 % de las células) y máximos de 3.700–4.450. Activado en «Organismos complejos» |
| `exposure` | Exposición: una célula rodeada por su organismo absorbe menos (el borde come, el interior no). Ahora con deslizador | Sola no cambia las formas: los organismos llenan el mundo y su forma la imponen los vecinos |
| `divPolarity` | Gen 14 de polaridad: eje de división hacia afuera o a lo largo del borde, adhesión por los polos o los costados, y crecimiento sólo en las puntas (> 0) o en el interior (< 0) | Forzado, se ven organismos lobulados contra compactos; libre para evolucionar, no aparece una relación clara entre el gen y la forma (ver la bitácora). Apagado por defecto. `polForce` lo fuerza en el laboratorio |
| `depthInput` | La red recibe cuán al borde de su organismo está (en vez del reloj interno) | Mucho orden en una semilla (+0,26, organelas 0,48) y nada en otra; no está activado en ningún escenario |
| `fragmentation` | Los trozos separados de un organismo (menores que el principal) pasan a ser organismos nuevos | El doble de células en organismos de ≥ 20 (~30 % frente a ~14 %) y el soma más hacia fuera; los organismos siguen siendo de tamaño medio |
| `lifeCycle`, `adultMin` | Sólo al llegar al tamaño adulto (gen heredable, mínimo `adultMin`) el organismo suelta propágulos; la red ya no suelta hijas antes | Más soma y más organismos mixtos; el tamaño no sube porque los organismos se rompen antes |
| `bodyGap` | Borde entre organismos: células de cuerpos distintos se repelen antes de tocarse | Con 0,8, la mitad de las células en organismos separados y ~3–4 veces más organismos con capas |
| `germCohesion` | Adhesión extra germen–germen (adhesión diferencial de Steinberg) | Con 1, unas 3 veces más organismos con núcleo de germen y borde de soma; con 2 los organismos se aprietan y la multicelularidad cae |
| `quorum`, `sigTox` | Emisión basal de B y su toxicidad (también hay deslizadores) | Zonas concéntricas; con `sigTox` > 0,002 la población cae; con cuerpos, la toxicidad favorece a las células sueltas |
| `adhCost` | Energía por adherirse | Algo de diferenciación del borde; con escasez, casi extinción |
| `adhMutual` | La adhesión depende de ambas células (las más cohesivas van al centro) | Efecto pequeño |
| `adhRange`, `stiffness`, `contactInh` | Alcance de la adhesión, rigidez e inhibición por contacto | Tejidos en una capa, pero tienden a una lámina continua |
| `crowdLimit` | Una célula apretada no se divide | Sin efecto claro |
| `regenLogistic` | El nutriente rebrota desde lo que queda | La población se hunde a ~10 mil células |

## Del unicelular al organismo: principios y qué se probó aquí

Las «grandes transiciones» de la evolución (Maynard Smith y Szathmáry) comparten un patrón: unidades que antes se reproducían solas pasan a reproducirse sólo como parte de un todo. Para que ocurra hacen falta tres cosas: que cooperar compense, que los tramposos no lo arruinen y que el todo se reproduzca como unidad.

**Principios matemáticos**
- **Regla de Hamilton** (`r·B > C`): un comportamiento que cuesta `C` a una célula y da `B` a otras se selecciona si el parentesco `r` es alto. Si cada organismo nace de una sola célula, sus células son clones (`r = 1`) y la cooperación sale a cuenta.
- **Ecuación de Price / selección multinivel:** el cambio de un rasgo se reparte entre la selección *entre* grupos y *dentro* de ellos. La transición ocurre cuando la primera domina; los cuellos de botella y la línea germinal reducen la segunda.
- **Convexidad del compromiso fecundidad–viabilidad** (Michod): si mejorar en sobrevivir y en reproducirse a la vez sale más caro que especializarse, lo óptimo es que unas células se dediquen a reproducirse (germen) y otras a mantener vivo al grupo (soma).
- **Información posicional y reacción–difusión** (Wolpert, Turing): un gradiente químico o una pareja activador–inhibidor bastan para que células idénticas adopten papeles distintos según dónde estén.
- **Atractores de redes de regulación** (Kauffman): cada tipo celular es un estado estable de la misma red genética. Aquí, la memoria recurrente de la red neuronal hace ese papel.

**Principios biológicos**
- **Depredación:** en el laboratorio, el alga *Chlorella vulgaris* se volvió multicelular en menos de 100 generaciones al ponerle un depredador que sólo traga presas pequeñas (Boraas y otros, 1998).
- **Tamaño y división del trabajo:** en las volvocales (*Chlamydomonas → Gonium → Pandorina → Volvox*), al crecer el organismo aparece la separación germen–soma; el número de tipos celulares crece con el tamaño (Bell y Mooers).
- **Adhesión diferencial** (Steinberg): las células más cohesivas quedan dentro y las menos, fuera. Basta para formar capas.

**Principios genéticos**
- **Cuello de botella unicelular:** empezar cada organismo desde una célula mantiene su genoma uniforme.
- **Secuestro de la línea germinal** (Weismann, Buss): si sólo unas pocas células pueden dar descendencia, una mutante egoísta en el soma no pasa a la siguiente generación.

**Qué se probó en FSim (con `js/lab.js`)**

| Principio | Mecanismo en FSim | Resultado |
|---|---|---|
| Cooperación entre clones | Modo cuerpos: adhesión, reparto y defensa sólo dentro del propio cuerpo | Cuerpos separados de ~15 células |
| Cuello de botella | La hija mutante o la que funda un cuerpo empieza uno nuevo | Organismos clonales; se reproducen con propágulos |
| Depredación por tamaño | Boca (`gape`) con refugio (`gapeCap`) | Multicelularidad del ~50 % al 70–95 % |
| Información posicional | Quórum de la señal B | Zonas concéntricas en las colonias |
| Germen y soma | Línea germinal (`germline`, `somaBonus`) | Funciona sólo si el soma sirve al grupo (ver abajo) |

**La línea germinal, paso a paso**
1. **Soma que sólo se beneficia a sí mismo** (menos daño y menos gasto): desaparece. Con ventaja 0,5 cae del 10 % al 1,6 %; con 0,8 se queda en un 5–20 % sin orden espacial. Es lo esperable: una célula que no se reproduce y no ayuda a nadie es pura pérdida para su genoma (regla de Hamilton con `B = 0`).
2. **Soma que cede su excedente al cuerpo:** casi igual, porque el soma seguía engordando (no se divide y convertía la energía en masa) en vez de repartir.
3. **Soma que deja de crecer al llegar a su masa de división**, de modo que el excedente queda para el cuerpo: el soma se sostiene en un 13–56 % de las células y aparecen **organismos con un núcleo de germen rodeado de soma** (borde con ≥ 40 puntos más de soma que el centro). Es la condición de Michod: la especialización sólo se selecciona si el soma aumenta la viabilidad del grupo.
4. **Adhesión diferencial** (`germCohesion` = 1): el germen se pega más al germen, se agrupa en el centro y empuja el soma al borde. Los organismos con núcleo y membrana aparecen unas 3 veces más (media de ~6 a la vez frente a menos de 2), aunque siguen siendo una minoría.
5. **Borde entre organismos** (`bodyGap` = 0,8): sin él, los organismos se tocan y forman una alfombra en la que no se distingue ninguno. Con un hueco entre cuerpos distintos (una «pared»), en torno a la mitad de las células vive en organismos separados de 20 a 2.000 células y los organismos con núcleo de germen y borde de soma suben a 7–8 a la vez (frente a 0–2,5).
6. **Tipos de soma** (`somaTypes` = 3, escenario «Organismos complejos»): el soma puede especializarse en coraza, absorbente o motora, y la madre elige el oficio de cada hija. Con un solo oficio, un organismo tiene como mucho 2 tipos celulares (1,3–2 de media). Con tres, la media sube a 1,7–2,9 tipos por organismo: en la mejor semilla, al tick 12.000, 614 organismos combinan 3 tipos, 10 tienen los 4 y el 57 % de las células vive en organismos de 3 o más tipos. El oficio más elegido es el absorbente, luego la coraza; la motora es rara. Varía mucho entre semillas: en unas la complejidad crece con el tiempo y en otras decae.
7. **Funciones abiertas, organelas y lugar de cada tipo** (escenario «Organismos complejos»). Cada genoma tiene 16 genes nuevos de forma y función: cohesión de cada tipo celular, reparto de cada tipo de soma entre proteger, absorber y moverse, y tamaño adulto.
   - **Funciones:** la evolución inventa sus propios especialistas. En una semilla, el tipo 1 acabó absorbente, el 2 protector y el 3 absorbente; en otra, uno motor y otro protector. El movimiento es el oficio menos elegido.
   - **Ciclo de vida:** con tamaño adulto, el soma sube al 35–58 % de las células y los organismos con varios tipos pasan de 100–250 a 800–1.500, con 2,1–2,6 tipos por organismo.
   - **Lugar de cada tipo:** con la física por defecto, **no** funciona. Ni los genes de cohesión, ni compactar el mismo tipo, ni que cada tipo busque su profundidad según su función producen capas u organelas medibles. El soma ya queda un poco más en el borde que el germen (borde local 0,60–0,64 frente a 0,55), pero los organismos tienen una mediana de 13–16 células y casi todas son de borde: no hay un «dentro» donde ordenar nada. Hace falta que los organismos sean más grandes y compactos; imponer un tamaño adulto mínimo de 120 no lo consigue, porque se rompen antes.
8. **Organismos más cohesivos y el sitio de cada tipo.** Diagnóstico: los organismos se parten (por identificador hay organismos de 8.766 células, pero sus trozos conectados no pasan de 250–600) y el 72 % de las muertes son mordiscos. Ni impedir que la red suelte hijas antes de tiempo, ni subir el tamaño adulto, ni quitar mutación o borde, ni bajar la depredación agrandan los organismos (mediana 10–20). Pero con **adhesión 3 y uniones 0,9**, el orden por función sí coloca cada tipo: el soma queda hacia el borde y el germen dentro (+0,19 y +0,23 de radio normalizado frente a ≈0 sin orden, dos semillas); con orden 2 se desordena. El coste: menos células en organismos (21–28 % frente a 32–50 %). En pantalla aparecen anillos de soma cerrados, como membranas.
9. **Tamaño:** la relación de las volvocales (más soma en organismos más grandes) aparece de forma pasajera (22–26 % de soma en organismos de más de 512 células frente a 1–5 % en los pequeños) pero no se mantiene. El resultado varía mucho entre semillas: en algunas un organismo gigante sin soma domina el mundo.

## Conectoma

Página aparte en [conectoma/](conectoma/) ([js/conectoma.js](js/conectoma.js)). No comparte código con la simulación de vida.

- **Datos:** [conectoma/datos/](conectoma/datos/), unos 25 MB, generados con [herramientas/convertir_conectoma.py](herramientas/convertir_conectoma.py). Las fuentes son `Connectivity_783.parquet` y `Completeness_783.csv` del [modelo de Shiu](https://github.com/philshiu/Drosophila_brain_model) y `Supplemental_file1_neuron_annotations.tsv` de [flywire_annotations](https://github.com/flyconnectome/flywire_annotations). Para regenerarlos:

  ```bash
  python3 herramientas/convertir_conectoma.py CARPETA_CON_LOS_TRES_ARCHIVOS
  ```

- **Modelo:** el de Shiu et al. con los mismos parámetros:
  - reposo −52 mV, umbral −45 mV;
  - τm 20 ms, τ sináptica 5 ms;
  - refractario 2,2 ms, retardo 1,8 ms;
  - 0,275 mV por sinapsis.

  El estímulo son espigas de Poisson de 68,75 mV. La integración es exacta en pasos de 0,1 ms.
- **Validación:** [herramientas/referencia_lif.py](herramientas/referencia_lif.py) simula lo mismo en CPU desde las tablas originales. Con azúcar a 150 Hz:
  - CPU: 398 neuronas activas, MN9 a 98 Hz;
  - GPU: 385 activas, MN9 a 96 Hz;
  - correlación de las 60 más activas: r = 0,986.
- **Consola:** `FSimConectoma.measure({ group: 'azucar', hz: 150, ms: 1000 })` devuelve las neuronas activas, las tasas de las neuronas con nombre (MN9) y las más activas. Los grupos están en `FSimConectoma.meta.groups`.
- **Datos de FlyWire** bajo CC-BY 4.0. Citar a Dorkenwald et al. 2024, Schlegel et al. 2024 y Shiu et al. 2024 (*Nature* 634).

## Controles

- **Rueda / pellizco:** zoom. **Arrastrar** (con «Inspeccionar», o botón derecho / Mayús con cualquier herramienta): mover la cámara. **Doble clic** o `0`: vista completa.
- **Panel de control:** arriba quedan el escenario, las acciones con el entorno, la velocidad, la vista y la herramienta. Todos los parámetros (mundo, entorno y biología) están en **Ajustes avanzados**, un desplegable.
- **Acciones con el entorno:** botones que cambian el mundo en el momento.
  - Instantáneas: 🌧 **Lluvia de nutrientes** (alimento en todo el mundo), ☄️ **Meteorito** (arrasa una zona al azar) y 🧫 **Nueva especie** (siembra un genoma al azar).
  - Temporales, con cuenta regresiva: ☀️ **Sequía** (600 ticks: el alimento rebrota mucho más lento), ☢️ **Radiación** (400 ticks: mutación ×6) y 🦷 **Depredadores voraces** (600 ticks: morder rinde y daña el doble). Al terminar, los parámetros vuelven a su valor. Reiniciar o cambiar de escenario las cancela.
- **Parámetros en vivo:** todos los deslizadores y casillas de Control cambian la simulación en marcha, sin reiniciar. Sólo «Especies fundadoras», la semilla y el tamaño del mundo se aplican al reiniciar; elegir un escenario reinicia con sus valores.
- **Vista:** con WebGPU el mundo ocupa todo el escenario, sin franjas: como es un toro, con zoom 1 el lado mayor muestra el mundo entero y en el menor se ve una parte.
- **Celular:** las mismas funciones que en la computadora. El panel va debajo del mundo, a todo el ancho. En pantallas pequeñas o táctiles el mundo arranca en 512 (más fluido).
  - **Cámara:** pellizco con dos dedos para el zoom (y moverlos para desplazarse); arrastrar con un dedo para mover; botones **+ − ⤢** junto al mapa (acercar, alejar, vista completa: lo que en la computadora son la rueda y la tecla 0).
  - **Indicadores:** **ⓘ qué mide** muestra la definición de cada uno; **▴ ocultar** los pliega (se recuerda).
  - **Organismo:** tocar una célula lo selecciona; la tarjeta baja a la izquierda y **tipos ▾** despliega la composición por tipos.
  - **Explicaciones:** tocar el nombre de un control muestra su explicación (lo que en la computadora sale al pasar el ratón).
  - **Gráficas:** tocar una gráfica fija su lectura hasta tocar otra cosa.
  - Atajos de teclado y su equivalente táctil: espacio = Pausa, `.` = Paso, R = Reiniciar, O = Ir a un organismo, Esc = ✕, F = Seguir, 0 = ⤢.
- **Mapa** (abajo a la derecha): todo el mundo con el modo de color actual y el rectángulo de lo que se está viendo. Clic o arrastre: centra la cámara ahí. Se oculta con «Mapa» en Vista.
- **Organismos** (escenarios con modo cuerpos): **clic** en una célula de un organismo lo selecciona entero. El resto del mundo queda en penumbra, la cámara sigue su centro y una tarjeta arriba a la derecha muestra cuántas células tiene, su tamaño adulto y cuántas hay de cada tipo, con el reparto de funciones del soma (% protección · absorción · movimiento). Botones: **Ir a un organismo** (`O`, uno al azar de 12 células o más; los grandes salen más), **Otro**, **El más grande** y **Seguir**. `Esc` o la ✕ lo suelta. Si se parte, sigue al trozo donde quedó la célula; si se deshace, avisa.
- **Zoom:** de lejos, cada célula es un punto luminoso (mezcla aditiva); de cerca, un disco opaco con membrana oscura y, si cabe, núcleo. Así un tejido apretado se ve como células y no como una mancha.
- **Clic** con «Inspeccionar» (sin modo cuerpos): selecciona una célula (genoma, clones vivos, conducta actual). `F`: la cámara la sigue. Si muere, pasa a seguir a una de sus hijas.
- **Sembrar / Nutrientes / Exterminar:** intervenciones sobre el mundo.
- `Espacio` pausa · `.` paso a paso · `R` reiniciar · `O` ir a un organismo · `Esc` soltarlo · **flechas** mover la cámara (mientras se mantienen; dejan de seguir) · `+` / `−` zoom.
- **Siguiendo un organismo:** el resto del mundo queda atenuado pero con su color, para ver el contexto (vecinos, depredadores), y el organismo resalta un poco.

## Estructura

| Archivo | Qué hace |
|---|---|
| `js/gpu-engine.js` | Motor WebGPU: buffers, shaders WGSL de cómputo (rejilla espacial, red neuronal, metabolismo, divisiones, banco de genomas, campos) y de render (manchas/discos aditivos con estelas, cámara). |
| `js/cpu-engine.js` | Adaptador del modelo simple con la misma interfaz. |
| `js/sim.js` | Modelo simple en CPU (también corre en Node). |
| `js/render.js` | Render 2D del motor CPU y utilidades de color. |
| `js/charts.js` | Gráficas: población apilada, ciclo depredador–presa, Muller, evolución de un rasgo, minigráficas de medias y espacio de rasgos, con tooltip común. |
| `js/main.js` | Elección de motor, bucle, pestañas, escenarios, controles, cámara, ranking de genomas e inspector. |
| `js/lab.js` | Laboratorio de búsqueda de parámetros (no lo carga la página; ver abajo). |

## Depurar desde la consola

```js
await FSimApp.engine.profile()      // ms de GPU por pasada en un tick (timestamp-query)
FSimApp.engine.p.mutProb = 0.05     // cualquier parámetro de GPU_DEFAULTS, en caliente
FSimApp.engine.p.brainEvery = 1     // evaluar la red en todos los ticks (más lento)
FSimApp.reset(42)                   // reiniciar con semilla 42
```

Laboratorio de búsqueda (con el motor WebGPU en marcha):

```js
const s = document.createElement('script'); s.src = 'js/lab.js'; document.body.append(s);
await FSimLab.trial({ quorum: 0.015, sigTox: 0.001 }, { seed: 1, ticks: 6000, every: 2000 })  // filas con la métrica
FSimLab.search([['base', {}], ['quorum', { quorum: 0.015 }]], { seeds: [1, 2] })            // en segundo plano
FSimLab.table()                                                                              // resumen por configuración
FSimLab.go({ bodies: true, bond: 0.6, adhesion: 1.5 }, { seed: 2 })                         // una prueba y deja el mundo a la vista
```

Con `bodies: true` la métrica agrupa por el identificador de cuerpo del motor (`fMulti` = fracción de células en organismos de 8 o más).

Las pruebas usan por defecto el mundo de 512 con 60 fundadoras.

## Rendimiento

Medido en una GPU Apple (Metal 3), mundo 1024, con `FSimApp.engine.profile()`:

| Células | Tick | Dibujo (zoom 1) |
|---|---|---|
| 450 mil | ~10 ms | ~3 ms |
| 550 mil | ~12 ms | ~3–4 ms |

Claves de la optimización:
- **Rejilla espacial por ordenación** (contar → suma prefija → colocar): las vecinas quedan contiguas en memoria y no hay desbordamiento de cubetas.
- **Reordenación periódica** de las células en memoria según su posición (`reorderEvery`, 64 ticks): las pasadas leen de forma coherente.
- **Red neuronal desenrollada** con pesos f16 leídos en bloques de 16 bytes; se evalúa cada 2 ticks por grupos SIMD completos.
- **Nivel de detalle al dibujar:** puntos de 1 px con resplandor cuando la vista está alejada; halos con zoom medio; discos opacos con membrana y núcleo con mucho zoom.
- Estadísticas reducidas por grupo de trabajo y acumuladores que sólo se escriben si cambian.

Con organismos, boca y línea germinal (escenario «Línea germinal», ~530 mil células) `think` ronda 9–12 ms; los mecanismos nuevos añaden menos de 1 ms porque todo lo que una célula necesita saber de sus vecinas (masa, velocidad, energía, ataque, soma, tamaño de su organismo) va empaquetado en f16 en su copia compacta, sin lecturas sueltas de memoria. El tamaño de cada organismo se guarda en la propia célula y se recalcula repartido en 5 ticks de cada 64 (unos 4 ms en cada uno, en vez de 23 ms de golpe).

La resolución interna del canvas no pasa de 2560 px en el lado mayor: con zoom 1 el mundo no tiene más detalle y la pasada final se paga por píxel (dibujo de ~8 a ~3 ms en una pantalla grande).

El intercambio de vecinas de «Organismos complejos» suma ~27 % al tick (de ~10,4 a ~13,5 ms con ~280 mil células). Las células sueltas lo saltan; si la máquina va justa, se puede bajar o apagar con su deslizador.

El motor ajusta solo cuántos ticks caben en cada frame.
