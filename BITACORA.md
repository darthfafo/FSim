# Bitácora de FSim

**Del punto que come al organismo con línea germinal.** Diario del recorrido de la simulación: qué buscábamos en cada etapa, qué construimos, qué salió (con números), qué no salió y qué aprendimos.

Versión online: https://darthfafo.github.io/FSim/ · Documentación técnica: [README.md](README.md)

```mermaid
timeline
  title Recorrido de FSim
  Los comienzos : Prototipo en CPU : WebGPU y redes neuronales : Dinámicas del vídeo 2 : Optimización y datos
  Forma : Buscando membrana y núcleo : Organismos como unidad : El tamaño importa : Visor y rendimiento
  División del trabajo : Línea germinal : Online : Núcleos más claros : Tipos de soma
  Complejidad : Funciones abiertas y ciclo de vida : Cada tipo en su sitio : Organismos más grandes : Ver y seleccionar organismos
  Tejidos : Orden por tipo robusto : Intercambio de vecinas : Soma que se divide : Tejidos en su sitio
  Cerebros : El conectoma de la mosca
  Formas : Morfoespacio y gen de polaridad : Organismos más grandes : Porosidad que da ventaja
```

## Índice

1. [El encargo](#1-el-encargo)
2. [Primer prototipo en CPU](#2-primer-prototipo-en-cpu)
3. [El salto a WebGPU](#3-el-salto-a-webgpu)
4. [Las dinámicas del segundo vídeo](#4-las-dinámicas-del-segundo-vídeo)
5. [Optimización y visualización de datos](#5-optimización-y-visualización-de-datos)
6. [Buscando membrana y núcleo](#6-buscando-membrana-y-núcleo)
7. [Organismos que se reproducen como unidad](#7-organismos-que-se-reproducen-como-unidad)
8. [Que el tamaño importe](#8-que-el-tamaño-importe)
9. [El visor: sin franjas, con mapa y más rápido](#9-el-visor-sin-franjas-con-mapa-y-más-rápido)
10. [La línea germinal](#10-la-línea-germinal)
11. [Online](#11-online)
12. [Núcleos más frecuentes y más visibles](#12-núcleos-más-frecuentes-y-más-visibles)
13. [Tipos de soma](#13-tipos-de-soma)
14. [Funciones abiertas, ciclo de vida y el lugar de cada tipo](#14-funciones-abiertas-ciclo-de-vida-y-el-lugar-de-cada-tipo)
15. [Organismos más cohesivos: cada tipo en su sitio](#15-organismos-más-cohesivos-cada-tipo-en-su-sitio)
16. [Ver los organismos y seleccionarlos](#16-ver-los-organismos-y-seleccionarlos)
17. [Revisión de la interfaz y orden por tipo en todas las semillas](#17-revisión-de-la-interfaz-y-orden-por-tipo-en-todas-las-semillas)
18. [Intercambio de vecinas: organelas](#18-intercambio-de-vecinas-organelas)
19. [Soma que se divide](#19-soma-que-se-divide)
20. [El soma se divide sólo en su sitio](#20-el-soma-se-divide-sólo-en-su-sitio)
21. [El conectoma de la mosca](#21-el-conectoma-de-la-mosca)
22. [Formas que se heredan: un primer intento](#22-formas-que-se-heredan-un-primer-intento)
23. [Los túneles y una forma que da ventaja](#23-los-túneles-y-una-forma-que-da-ventaja)
24. [Lo que aprendimos: principios](#24-lo-que-aprendimos-principios)
25. [Trampas y errores](#25-trampas-y-errores)
26. [Estado actual y próximos pasos](#26-estado-actual-y-próximos-pasos)

---

## 1. El encargo

La idea: un visualizador en el navegador de formas de vida unicelulares, «pequeños puntos en el espacio», que evolucionan unas contra otras con un objetivo simple: **alimentarse, crecer y reproducirse**.

Hubo dos referencias en vídeo, que no están en el repositorio:

1. **Unas 400 mil partículas** sobre fondo negro, con brillo aditivo y coloreadas por linaje. Las colonias se expanden en oleadas y se reemplazan unas a otras.
2. **Un millón de partículas replicantes**, «cada una definida por una red neuronal aleatoria de unas 10 mil conexiones; sin entrenamiento, sólo energía y selección natural». Muestra membranas y anillos, espumas y redes en panal, patrones de huecos tipo Turing, cadenas y «organismos» redondos con estructura interna, con zoom de hasta 73×.

El requisito que marcó todo lo que vino después: **las dinámicas del segundo vídeo tenían que aparecer también.**

## 2. Primer prototipo en CPU

**Qué construimos:**
- **El mundo:** JavaScript puro con un canvas 2D y entre 3 y 15 mil células. Hay un campo de nutrientes que se regenera, con manchas fértiles que se desplazan y estaciones.
- **El genoma:** 7 genes (linaje, velocidad, quimiotaxis, cohesión, masa de división, depredación y exploración).
- **El ciclo de vida:** cada célula se mueve, se alimenta (del medio o de otras células), crece, se divide en dos con mutaciones y muere de hambre, de vejez o devorada, devolviendo parte de su materia al medio.

**Qué pasó:** colonias por linaje que se expanden en ondas, como en el primer vídeo. Este modelo sigue en el proyecto como respaldo (`?cpu` en la dirección).

![Prototipo en CPU: colonias por linaje](docs/bitacora/01-cpu-prototipo.jpg)

## 3. El salto a WebGPU

Para acercarse al millón de células, todo pasó a la GPU.

- **Mundos de 512, 768 y 1024**, con hasta 262 mil, 524 mil y 1 millón de células.
- **Cada genoma es una red neuronal** (24 entradas → 24 ocultas → 10 salidas) con pesos de 16 bits. Los clones comparten genoma en un banco de la GPU; al dividirse, con un 2 % de probabilidad la hija recibe una copia mutada.
- **Lo que ve la red:** energía, tamaño, nutrientes y su gradiente, vecinas parientes y ajenas, dos señales químicas, daño recibido, memoria, reloj interno, ruido y edad. Todo en el marco propio de la célula (delante e izquierda).
- **Lo que hace la red:** avanzar, girar, pegarse, atacar, compartir energía, emitir dos señales, dividirse y actualizar dos neuronas de memoria.
- **La cámara:** zoom y seguimiento. Con poco zoom cada célula es un punto luminoso; con mucho, un disco con borde y polaridad.

![Zoom: las células como discos](docs/bitacora/04-zoom-discos.jpg)

## 4. Las dinámicas del segundo vídeo

**La pregunta:** ¿qué permitiría que aparecieran membranas, anillos, espumas y organismos? Respondimos añadiendo ingredientes, no programando las formas:

| Ingrediente | Para qué |
|---|---|
| Adhesión entre parientes | Cadenas, membranas, cuerpos |
| Dos señales que difunden a distinta velocidad (A corta, B larga) | Patrones de reacción–difusión tipo Turing |
| Memoria recurrente que se hereda | Diferenciación: mismo genoma, distinto papel |
| División a lo largo del eje de la célula | Filamentos |
| Compartir energía con parientes | Cooperación |
| Depredación | Carreras armamentísticas, ciclos |

**Qué pasó:** cuerpos clonales redondos, laberintos y retículas, franjas tipo Turing, anillos con borde de membrana y ciclos depredador–presa de auge y caída.

![Patrones en WebGPU: cuerpos, retículas y un cuerpo con borde](docs/bitacora/02-webgpu-patrones.jpg)
![Laberinto reticulado](docs/bitacora/03-webgpu-laberinto.jpg)

## 5. Optimización y visualización de datos

**Rendimiento**, medido pasada a pasada con `timestamp-query` en la GPU:

| ~550 mil células | Antes | Después |
|---|---|---|
| Tick de simulación | 15,7 ms | 12,1 ms |
| Pasada `think` | 10,7 ms | 7 ms |
| Dibujo a vista completa (450 mil) | 13,6 ms | ~3 ms |

Las claves fueron cuatro:
- **Red neuronal desenrollada:** pesos leídos en bloques de 16 bytes, unas 4 veces más rápida.
- **Rejilla espacial exacta:** las células se ordenan por casilla (contar → suma prefija → colocar).
- **Reordenación periódica en memoria:** cada 64 ticks, las vecinas en el espacio pasan a ser vecinas en memoria.
- **Dibujo por nivel de detalle:** puntos, halos o discos según el zoom.

**Datos:** tres pestañas.
- **Control:** escenarios y parámetros.
- **Datos:**
  - cifras clave;
  - población apilada de herbívoras y depredadoras;
  - ciclo en espacio de fases;
  - linajes en el tiempo (Muller);
  - evolución de un rasgo;
  - medias de rasgos;
  - espacio de rasgos.
- **Linajes:** ranking de genomas con resaltado e «Ir», e inspector de células.

También hubo 7 escenarios: Equilibrado, Sopa primordial, Escasez, Archipiélago, Depredadores, Cooperación y Mutación alta.

![Panel de datos](docs/bitacora/05-panel-datos.jpg)
![Linajes en el tiempo](docs/bitacora/06-muller.jpg)

## 6. Buscando membrana y núcleo

**El objetivo:** organismos con una membrana (un borde distinto) y un núcleo (un centro distinto).

**El método:** construimos un laboratorio ([js/lab.js](js/lab.js)). Corre el motor sin dibujar, lee el estado de la GPU y mide tres cosas: los cuerpos (parientes en contacto), si su borde se comporta distinto del interior y si hay capas.

**Qué pasó:**
- **Los parámetros solos no bastan.** Probamos unas 50 combinaciones. Pegarse era gratis, así que todas las células lo hacían por igual y nada distinguía borde de interior. Los cuerpos acababan fundidos en una alfombra de un solo linaje.
- **Un error propio:** tres barridos corrieron sobre una copia vieja del motor que el navegador tenía en caché, así que sus resultados no valían. Los repetimos.
- **Mecanismos nuevos** como parámetros opcionales: coste de adhesión, adhesión mutua, rigidez e inhibición por contacto, inhibición de la división por apiñamiento y nutrientes que rebrotan desde lo que queda.
- **Un fallo de física:** había pilas de 157 células superpuestas en un radio de 3. Cada célula sólo miraba 24 vecinas, así que dentro de una pila no veía a casi ninguna. Se corrigió escalando la repulsión.
- **La clave visual:** al estudiar fotogramas del segundo vídeo vimos que su estructura interna se nota porque cada partícula se colorea por su **estado interno**, no por su linaje. Creamos el color **«Estado»**.
- **Información posicional:** si cada célula suelta un poco de señal B (quórum), dentro de una colonia hay más señal en el centro que en el borde. La red lee esa diferencia y aparecen **zonas concéntricas**, laberintos y campos punteados. De ahí salió el escenario «Organismos».

![Colonias redondas tempranas](docs/bitacora/07-colonias-redondas.jpg)
![Quórum: zonas dentro de las colonias](docs/bitacora/08-quorum-zonas.jpg)
![Cuerpos con manchas internas](docs/bitacora/09-cuerpos-con-nucleo.jpg)
![Escenario «Organismos»: laberintos tipo Turing y cuerpos](docs/bitacora/10-organismos-turing.jpg)
![Zonación radial: centro, anillo y exterior](docs/bitacora/11-zonacion-radial.jpg)

**Lo que faltaba:** una membrana fina alrededor de cuerpos separados que persistieran.

## 7. Organismos que se reproducen como unidad

**Modo cuerpos:** cada célula lleva el identificador de su organismo.
- **Dentro del cuerpo:** sólo se pega, comparte energía y se defiende con las células de su mismo cuerpo.
- **Propágulo:** una salida nueva de la red decide si la hija funda otro organismo.
- **Cuello de botella:** las mutantes y las células que se quedan solas también empiezan uno nuevo, así cada organismo es un clon.
- **Uniones:** sin ellas los cuerpos se desgarraban, porque cada célula empujaba hacia donde quería su red. Ahora cada célula iguala su velocidad con las de su cuerpo que toca.

**Qué pasó:**
- Entre el 45 y el 70 % de las células vive en organismos separados, de unas 15 células de mediana (escenario «Multicelulares»).
- La toxicidad y la física de tejido favorecen a las células sueltas.

![Organismos multicelulares: racimos y rosetas](docs/bitacora/12-multicelulares.jpg)

## 8. Que el tamaño importe

Nada premiaba ser grande, así que probamos la hipótesis de la depredación: en el laboratorio, el alga *Chlorella* se volvió multicelular frente a un depredador que sólo traga presas pequeñas (Boraas y otros, 1998).

- **Boca:** una depredadora muerde de lleno sólo organismos de hasta el doble de su tamaño.
- **Dos errores encontrados por el camino:**
  - **Células «zombi»:** `tanh` de valores grandes daba NaN en la GPU. Entre el 5 y el 8 % de las células acababa con estado NaN y nunca moría, en todos los escenarios. Se corrigió acotando el argumento.
  - **Identificadores desperdigados:** los fragmentos sueltos de un organismo compartían identificador, y la boca los contaba como un organismo gigante sin estar unidos. Se corrigió midiendo el tamaño como **componente conexa** en la GPU, por enganche y salto de punteros.
- **Sin tope:** la multicelularidad sube al 70–95 %, pero los organismos crecen hasta redes de 50–150 mil células que cruzan el mundo. Limitar la absorción del interior no lo frena, porque las redes son finas.
- **Con refugio de tamaño** (más allá de 100 células no protege más): miles de organismos, de 15–18 células de mediana y hasta unos 4.000 de máximo.

![Boca con refugio: una comunidad de organismos](docs/bitacora/13-boca-refugio.jpg)

## 9. El visor: sin franjas, con mapa y más rápido

- **Vista sin franjas:** el mundo cubre todo el escenario. Como es un toro, el lado menor muestra una parte.
- **Minimapa:** todo el mundo, calculado en la GPU con el modo de color actual, y el rectángulo de la vista, que cruza los bordes. Se mueve con clic o arrastre.
- **Rendimiento:**
  - las componentes conexas se reparten en 5 ticks: unos 4 ms en cada uno, en vez de 23 ms de golpe cada 64 ticks;
  - lo que una célula necesita de sus vecinas va empaquetado en 16 bits, sin lecturas sueltas, y los mecanismos nuevos cuestan menos de 1 ms;
  - la resolución interna se limita a 2.560 px, y el dibujo baja de ~8 a ~3 ms.
- **Un fallo de diseño:** al agrandar la ventana, el canvas conservaba su tamaño viejo y quedaban franjas. Ahora el canvas no puede empujar el diseño.

![Minimapa (ampliado para la prueba): el rectángulo cruza los bordes del mundo](docs/bitacora/16-minimapa.jpg)

## 10. La línea germinal

Al dividirse, la red de la madre decide si la hija es **soma** o **germen**. El soma no se divide, recibe menos daño y gasta menos; el germen es el único que se reproduce. Quien funda un organismo es siempre germen.

Fue un experimento en tres pasos:

1. **Soma que sólo se beneficia a sí mismo:** desaparece (del 10 % al 1,6 %). Una célula que no se reproduce ni ayuda a nadie es pura pérdida para su genoma.
2. **Soma que cede su excedente al cuerpo:** casi igual, porque el soma seguía engordando en lugar de repartir.
3. **Soma que deja de crecer al llegar a su masa de división**, de modo que el excedente queda para el cuerpo: el soma se sostiene en el 13–56 % de las células y aparecen **organismos con un núcleo de germen rodeado de soma**. Es la primera estructura membrana–núcleo que se midió.

La relación de las volvocales, más soma en organismos más grandes, apareció de forma pasajera: 22–26 % de soma en organismos de más de 512 células, frente a 1–5 % en los pequeños.

![Un núcleo de germen (blanco) rodeado de soma (rosa)](docs/bitacora/14-germen-soma.jpg)
![Varios organismos con núcleo](docs/bitacora/15-varios-nucleos.jpg)

## 11. Online

El proyecto se subió a GitHub y se publicó con GitHub Pages: https://darthfafo.github.io/FSim/. Cada cambio posterior se publica con un commit en `main`.

## 12. Núcleos más frecuentes y más visibles

- **El problema visual:** «se ve todo blanco». El germen se dibujaba casi blanco y, a vista completa, muchas células se suman en un píxel. Ahora germen y soma llevan el color de su organismo, y luego el soma pasó a usar el color complementario.
- **Adhesión diferencial** (Steinberg): el germen se pega más al germen, se agrupa en el centro y empuja el soma al borde. Aparecen unas 3 veces más organismos con núcleo y membrana.
- **Borde entre organismos:** sin él, todo era una alfombra continua en la que no se distinguía ningún organismo. Con una repulsión entre cuerpos distintos antes de tocarse, la mitad de las células vive en organismos separados, y los organismos con capas suben a 7–8 a la vez (frente a 0–2,5).

![Germen claro y soma oscuro dentro de un organismo](docs/bitacora/17-germen-soma-color.jpg)
![Núcleo rosado con anillo turquesa (color complementario)](docs/bitacora/18-complementario.jpg)

## 13. Tipos de soma

El soma puede especializarse en tres oficios, y la madre elige el de cada hija:
- **Coraza:** recibe menos daño.
- **Absorbente:** toma más nutrientes.
- **Motora:** se mueve más rápido y arrastra al organismo.

La complejidad se mide como el **número de tipos celulares que conviven en un organismo**:
- **Con un solo oficio:** como mucho 2 tipos, con una media de 1,3–2.
- **Con tres:** 1,7–2,9 tipos por organismo. En la mejor semilla, 614 organismos con 3 tipos y 10 con los 4; el 57 % de las células vive en organismos de 3 o más tipos.
- **Preferencias:** la evolución elige sobre todo el absorbente, luego la coraza; la motora es rara.

![Tipos celulares: ámbar germen, azul coraza, verde absorbente, magenta motora](docs/bitacora/19-tipos-celulares.jpg)

## 14. Funciones abiertas, ciclo de vida y el lugar de cada tipo

Cada genoma ganó 16 genes de forma y función:
- la cohesión de cada tipo celular;
- el reparto de cada tipo de soma entre proteger, absorber y moverse;
- el tamaño adulto.

**Qué funcionó:**
- **Funciones abiertas:** la evolución inventa sus propios especialistas. En una semilla, un tipo acabó absorbente y otro protector; en otra, uno motor y otro protector. El movimiento sigue siendo el oficio menos elegido.
- **Ciclo de vida** (como *Volvox*): al llegar al tamaño adulto, el organismo suelta propágulos. El soma sube al 35–58 % y los organismos con varios tipos pasan de 100–250 a 800–1.500, con 2,1–2,6 tipos por organismo.
- **Celular:** panel a todo el ancho, pellizco para zoom y mundo de 512 por defecto.

**Qué no funcionó: que cada tipo ocupe su lugar.** Probamos tres mecanismos:
- genes de cohesión por tipo;
- compactar las células del mismo tipo;
- que cada tipo busque una profundidad según su función, como hacen las células de *Dictyostelium*.

Ninguno produjo capas ni organelas medibles. El soma queda apenas más en el borde que el germen (0,60–0,64 frente a 0,55 de «borde local»). La razón de fondo: los organismos tienen 13–16 células de mediana y casi todas están en el borde, así que no hay un «dentro» donde ordenar nada. Imponer un tamaño adulto mínimo de 120 no ayudó, porque los organismos se rompen antes de llegar.

![FSim en el celular](docs/bitacora/20-celular.jpg)

## 15. Organismos más cohesivos: cada tipo en su sitio

**El diagnóstico:** ¿por qué los organismos no crecen?
- **Se parten:** por identificador hay organismos de 8.766 células, pero sus trozos conectados no pasan de 250–600. Como el tamaño adulto se mide por trozo, ninguno lo alcanza.
- **Se los comen:** el 72 % de las muertes son mordiscos, con un 57 % de depredadoras.

**Lo que no agrandó los organismos** (la mediana siguió en 10–20 células):
- impedir que la red suelte hijas antes del tamaño adulto (ciclo de vida determinado, como *Volvox*);
- subir el tamaño adulto mínimo a 60 o a 150;
- quitar la mutación o el borde entre cuerpos;
- bajar la depredación, que además devuelve la ventaja a las células sueltas.

**Lo que sí funcionó:** con **adhesión 3 y uniones 0,9**, que cada tipo busque su profundidad según su función **coloca a cada tipo en su sitio**, con el germen dentro y el soma hacia el borde.

| Orden por función | Soma frente a germen (radio normalizado) | Células en organismos |
|---|---|---|
| 0 | +0,015 / −0,059 (sin sitio) | 32–50 % |
| **1** | **+0,22 / +0,19** | 21–28 % |
| 2 | +0,13 / +0,06 (demasiado fuerte) | 18–28 % |

En pantalla aparecen **anillos cerrados de soma**, protección (azul) y absorción (verde), como una membrana, junto a racimos de germen. El escenario «Organismos complejos» usa ahora esta combinación.

![Un anillo cerrado de soma (azul y verde) junto a germen ámbar](docs/bitacora/21-anillo-de-soma.jpg)

**Fragmentación.** Los trozos separados de un organismo, menores que su trozo principal, pasan a ser organismos nuevos. Así cada uno mide su propio tamaño adulto, y además es una forma real de reproducirse (colonias, filamentos). Con dos semillas:

| | Sin fragmentación | Con fragmentación |
|---|---|---|
| Células en organismos de 20 o más | ~14 % | ~30 % |
| Soma hacia fuera del germen | +0,00 a +0,14 | +0,10 a +0,28 |
| Mediana de tamaño | 10–11 | 10–16 |
| Tipos por organismo | 2,3–3,1 | 1,8–2,6 |

Hay organismos más numerosos y mejor ordenados, pero no mucho más grandes ni más variados; en pantalla el cambio es pequeño. Quedó activada en «Organismos complejos».

**Rigidez dentro del cuerpo.** Con adhesión fuerte las células se apilaban: 262 células en un radio de 3,4. Ahora, entre células del mismo cuerpo, la repulsión es más rígida: se tocan pero no se superponen. Con dos semillas:

| | Rigidez normal | Rigidez ×3,5 |
|---|---|---|
| Apilamiento (1 = sin superponer) | 2,6–3,3 | **0,9–1,2** |
| Mediana de tamaño | 9–13 | **20–27** |
| Células en organismos | 17–57 % | **59–70 %** |
| En organismos de 20 o más | 4–41 % | **49–64 %** |
| Soma hacia fuera | −0,10 a +0,20 | +0,23 en una semilla, ~0 en la otra |
| Tipos por organismo | 2,4–3,2 | 1,8–1,9 |

Por fin los organismos crecen, al doble, y dejan de ser pilas; en pantalla se ven regiones definidas de germen y de soma. El precio: algo menos de variedad y un orden por tipo que no siempre se mantiene. Quedó activada en «Organismos complejos».

![Tejido sin apilar: masas de germen (ámbar) y de soma (violeta y azul)](docs/bitacora/22-tejido-sin-apilar.jpg)

**Lo que sigue pendiente:** que con organismos de este tamaño el orden por tipo sea robusto en todas las semillas, y organelas.

## 16. Ver los organismos y seleccionarlos

**El problema, visto desde fuera:** al abrir la versión online «no se ve nada, y no se pueden seleccionar organismos pluricelulares». Tenía tres causas:
- **La página arrancaba en «Equilibrado»,** un escenario sin organismos: todo lo de las etapas 7 a 15 sólo aparecía eligiendo otro escenario.
- **Con zoom, el tejido era una mancha.** Las células se dibujaban con mezcla aditiva (cada una suma su luz), pensada para ver un millón de puntos desde lejos. En un organismo apretado, los discos se solapan, la luz se suma y todo se funde en un amarillo borroso.
- **El clic seleccionaba una célula, no un organismo,** y el inspector estaba al fondo de la pestaña «Linajes».

**Qué cambiamos:**
- **Escenario inicial:** «Organismos complejos» con el color «Tipos». Ahí las células sueltas salen en gris apagado y el germen de los organismos en ámbar, así que los organismos resaltan sobre los unicelulares, también en el minimapa. `?escenario=…` elige otro.
- **Discos opacos de cerca:** cuando una célula mide unos 2,5 píxeles de radio o más, se dibuja como un disco que tapa a los de debajo (mezcla «encima», no suma), con membrana oscura y un núcleo si cabe.
- **Selección de organismo en la GPU:** al hacer clic, una pasada busca la célula y otra recorre todas las células sumando las de su cuerpo: cuántas hay de cada tipo y la suma de sus posiciones relativas, de la que sale el centro. Cada 250 ms se repite con el identificador del cuerpo, prefiriendo la misma célula y, si no, una de germen. Si el organismo se parte, sigue al trozo donde quedó la célula.
- **Tarjeta flotante:** tamaño, tamaño adulto, una barra por tipo y el reparto de funciones de cada tipo de soma. El resto del mundo queda en penumbra y la cámara sigue el centro del organismo con suavidad.
- **Botones para encontrarlos:** «Ir a un organismo» (`O`) elige uno al azar de 12 células o más; cada célula vota, así que los grandes salen más. «El más grande» busca el máximo. Si todavía no hay organismos de ese tamaño, se prueba con 4 y luego con 2.
- **En el celular,** la tarjeta se compacta abajo a la izquierda, sin tapar el minimapa.

![Un organismo de 435 células seleccionado: germen ámbar y soma claro; el resto en penumbra](docs/bitacora/23-organismo-seleccionado.jpg)

![De cerca, discos opacos con membrana: masas de germen (ámbar) y soma azul y verde](docs/bitacora/24-discos-opacos.jpg)

**Lo que se ve al seguirlos:**
- Al principio (tick ~1.000) los organismos son frágiles: uno de 59 células quedó en una sola en 250 ticks, devorado.
- Más adelante, uno de 155 células se partió en uno de 76 y siguió estable durante 1.000 ticks.
- Hay organismos de más de 400 células con germen y dos tipos de soma, y también organismos «estériles», todo soma y sin germen: un callejón sin salida, porque el soma no se divide.

## 17. Revisión de la interfaz y orden por tipo en todas las semillas

**¿Los controles cambian la simulación en marcha?** Sí. Lo comprobamos uno por uno:
- se movió cada deslizador y cada casilla y se leyó el parámetro que llega a la GPU (15 de 15 cambian en vivo);
- también funcionan las herramientas, los siete colores, las pestañas, pausa y paso, el ranking con «Ir» y el cambio de tamaño del mundo;
- sólo «Especies fundadoras», la semilla y el tamaño del mundo esperan a reiniciar, y ahora lo dicen.

**Indicadores científicos:** el texto de arriba (tick, población, linajes) pasó a un panel con cinco grupos: tiempo y semilla, demografía per cápita, diversidad (linajes efectivos por entropía de Shannon), multicelularidad (células en organismos, número y tamaño de organismos, fracción de soma) y energía.

**Textos corregidos:** las reglas decían «11 salidas» (son 14) y no explicaban las funciones abiertas, el ciclo de vida ni el orden por tipo. La tarjeta dice «adulto desde N»: es el tamaño desde el que el organismo suelta propágulos, no un tope. El 5 % de las células está en organismos que lo pasan, como mucho 1,4 veces, porque el tamaño se mide cada 64 ticks.

**El orden por tipo, otra vez.** Con organismos grandes y rígidos, empujar a cada célula hacia su profundidad no bastaba: el tejido está atascado y las células no pueden adelantarse unas a otras. En una semilla el soma quedaba fuera, en otra no (0). Probamos tres ideas:

| Idea | Qué hace | Soma hacia fuera (semillas 1 · 3 · 5) | Organelas |
|---|---|---|---|
| Base | Orden por tipo 1 con rigidez | +0,07–0,11 · 0 · — | 0,28 · 0,10 · — |
| Entrada de profundidad | La red recibe cuán al borde está (en vez del reloj), y la madre elige el tipo de la hija según dónde nace | +0,22–0,26 · 0 · — | 0,48 · 0,10 · — |
| **Deslizamiento entre tipos** (0,8) | Los contactos entre tipos distintos del mismo cuerpo son menos rígidos: las células se deslizan unas junto a otras | +0,11 · +0,07 · +0,13 | ~0,1 |
| Deslizamiento + cohesión por tipo 2,5 | El mismo tipo se acerca más | +0,18 · +0,03 · +0,33 | 0,45 · 0,03 · 0,36, pero **apiladas** (2–4) |
| **Deslizamiento + adhesión del mismo tipo** (×3) | El mismo tipo se pega más, sin acercarse más | **+0,17 · +0,11 · +0,21** | 0,18 · 0,01 · 0,18 |
| Deslizamiento + adhesión ×6 | Más pegajoso | +0,16 · +0,23 · +0,07 | 0,20 · 0,22 · −0,10 |

**Lo que funcionó:** deslizamiento más adhesión del mismo tipo.
- Es la primera vez que el soma queda hacia fuera en **todas** las semillas probadas.
- No apila células.
- Los organismos crecen: mediana de 18 a 31 células.

Es lo que pedía la adhesión diferencial de Steinberg: que las células puedan reordenarse (un tejido «líquido») y que el mismo tipo se pegue más a sí mismo. Quedó activado en «Organismos complejos» y con dos deslizadores nuevos.

**Las organelas, a medias.** Los dominios de un mismo tipo aparecen débiles: homofilia de 0,18–0,22 en dos de tres semillas y nada en la tercera. Lo que más las forma (comprimir el mismo tipo) apila las células.

![Organismo de 81 células: germen ámbar en el centro y soma azul (protección) y magenta (movimiento) alrededor](docs/bitacora/25-germen-dentro-soma-fuera.jpg)

## 18. Intercambio de vecinas: organelas

**La idea.** En un tejido rígido una célula no puede adelantarse a sus vecinas, y los dominios de un mismo tipo (organelas) no llegan a formarse. Los tejidos reales se reordenan intercambiando vecinas (transiciones T1), y el modelo de Potts de Graner y Glazier lo simula intercambiando sitios.

**Cómo es en la GPU:**
- Cada tick, la mitad de las células, elegidas al azar, son «proponentes». Cada una elige una vecina en contacto, del mismo organismo, de otro tipo y que sea «receptora».
- Cuenta cuántos contactos con su propio tipo tendría cada una en el sitio de la otra. Propone el intercambio si la suma mejora, pesando cada tipo con 1 + su gen de cohesión: la evolución puede reforzar que un tipo se agrupe.
- Cada receptora acepta a lo sumo una propuesta, la de mayor ganancia, con un entero atómico por célula. Después se intercambian las posiciones de las dos.
- Ocurren unos 390 intercambios por tick, de 2.400 propuestas con pareja.

**Qué salió** (homofilia de contactos dentro de cada organismo: 0 = tipos mezclados al azar, 1 = dominios puros):

| Variante | Semillas | Organelas | Soma hacia fuera |
|---|---|---|---|
| Sin intercambio | 1 · 3 · 5 | 0,25 · 0,05 · 0,32 | +0,19 · +0,14 · +0,25 |
| Peso = sólo el gen de cohesión | 1 · 3 · 5 | 0,24 · 0,18 · 0,09 | sin mejora |
| Peso fijo 1 | 1 · 3 · 5 | **0,34 · 0,34 · 0,25** | +0,17 · +0,27 · +0,18 |
| **Peso 1 + gen** (el elegido) | 1 · 3 · 5 | **0,23 · 0,42** · 0,07 (casi sin soma) | +0,14 · +0,30 · +0,12 |
| Cada 2 ticks | 1 · 3 · 5 · 7 | 0,24 · 0,14 · 0,36 · 0,12 | +0,08 a +0,29 |
| Aceptando también los neutros | 1 · 3 · 5 · 7 | 0,29 · 0,20 · 0,20 · 0,06 | +0,04 a +0,19 |

**Lo que aprendimos:**
- Con el peso sólo del gen, el empuje era muy débil: los genes de cohesión suelen quedar cerca de cero. Con una base de 1, las organelas pasan de ~0,17 de media a ~0,3 donde hay soma.
- No apila células y el soma sigue quedando hacia fuera.
- Cada 2 ticks rinde menos.
- Aceptar los intercambios neutros (para que una célula aislada vague hasta encontrar a las suyas) no ayudó.
- **El precio:** un 27 % más de tiempo por tick. El deslizador «Intercambio de vecinas» lo baja o lo apaga.

**Lo que se ve:** la mejora es medible pero modesta. De cerca, el soma suele estar en grupos de 2 a 5 células dentro del germen, no en organelas grandes y nítidas. Un límite de fondo: el soma no se divide, así que cada célula de soma nace al lado de una madre de germen, en cualquier parte del organismo, y hay que juntarlas después.

## 19. Soma que se divide

**La hipótesis.** Si el soma nunca se divide, cada célula de soma nace junto a una madre de germen, en cualquier parte del organismo, y hay que juntarlas después. Si pudiera dividirse unas pocas veces, como las células madre de un tejido, cada grupo crecería en su sitio.

**Cómo es:**
- Cuatro bits de la generación guardan cuántas divisiones le quedan a cada célula de soma.
- El soma recién nacido del germen recibe `somaDivs`; madre e hija de soma gastan una cada una.
- La hija es de su mismo tipo y se queda en el organismo.
- La hija nunca muta ni funda organismos: la línea germinal sigue siendo la única que transmite cambios.
- Es la red de cada célula la que decide si se divide.

**Qué salió** (con intercambio de vecinas; semillas 1 · 3 · 5 · 7):

| Divisiones del soma | Organelas | Soma hacia fuera | % de soma |
|---|---|---|---|
| 0 | 0,32 · 0,29 · 0,23 · 0,00 | +0,10 · +0,25 · +0,17 · +0,06 | 55 · 8 · 7 · 9 |
| 2 | 0,35 · 0,42 · 0,13 · 0,06 | +0,02 · +0,30 · +0,05 · +0,01 | 64 · 15 · 26 · 16 |
| 4 | 0,22 · 0,31 · 0,21 · 0,14 | −0,06 · +0,16 · +0,06 · +0,08 | 52 · 30 · 20 · 20 |

**Lo que aprendimos:**
- **Hay más soma:** donde era escaso (7–9 %) pasa a 15–30 %.
- **Las organelas no mejoran en promedio** (0,21 → 0,22–0,24).
- **El orden empeora:** el soma que se divide dentro del organismo se queda dentro.

En pantalla, sin embargo, aparecen grupos más grandes. Por ejemplo, un organismo polarizado con un dominio de soma motor (magenta) de un lado y el germen del otro, como una cola. Quedó como opción («Divisiones del soma») pero no se activa en «Organismos complejos».

![Con 4 divisiones del soma: un organismo de 113 células con un dominio grande de soma motor (magenta) y el germen (ámbar) del otro lado](docs/bitacora/26-soma-que-se-divide.jpg)

## 20. El soma se divide sólo en su sitio

**La idea.** El soma que se dividía en el interior del organismo se quedaba ahí y deshacía el orden. Combinamos las dos cosas: una célula de soma sólo puede dividirse si no está más adentro de la profundidad que le toca según su función. Es la misma profundidad que usa el orden por tipo, estimada por cuán asimétricos están sus parientes. Así cada tejido crece donde debe estar, como en un embrión, donde las células madre se dividen en su nicho.

**Qué salió** (semillas 1 · 3 · 5 · 7, con intercambio de vecinas):

| Variante | Organelas | Soma hacia fuera | % de soma |
|---|---|---|---|
| Soma que no se divide | 0,32 · 0,29 · 0,23 · 0,00 (media 0,21) | media +0,145 | 55 · 8 · 7 · 9 |
| 4 divisiones, donde sea | 0,22 · 0,31 · 0,21 · 0,14 (0,22) | media +0,06 | 52 · 30 · 20 · 20 |
| 2 divisiones, sólo en su sitio | 0,31 · 0,33 · 0,19 · 0,10 (0,23) | media +0,10 | 66 · 31 · 14 · 14 |
| **4 divisiones, sólo en su sitio** | **0,25 · 0,41 · 0,20 · 0,14 (0,25)** | media +0,11, positiva en todas | **75 · 36 · 29 · 16** |

**Lo que aprendimos:**
- Las organelas aparecen en **todas** las semillas: la mínima pasa de 0 a 0,14.
- El soma queda hacia fuera en todas, aunque algo menos que sin divisiones.
- **Hay mucho más soma (16–75 %):** organismos más diferenciados, con pocas células de germen y mucho tejido, como en *Volvox*.
- Quedó activado en «Organismos complejos».

**En pantalla** se ve por primera vez algo parecido a tejidos. Un ejemplo: un organismo alargado de 508 células, con apenas 8 de germen. Tiene un núcleo de soma claro (tipo 1), franjas violetas de soma tipo 2 a lo largo de sus bordes y células azules de protección (tipo 3) en el borde de afuera.

![Organismo de 508 células: núcleo de soma claro, franjas violetas de otro tipo de soma a lo largo de los bordes y células azules de protección afuera; pocas de germen (ámbar)](docs/bitacora/27-tejidos-en-su-sitio.jpg)

## 21. El conectoma de la mosca

**La idea.** FlyWire reconstruyó en 2024 el cerebro entero de una mosca de la fruta a partir de microscopía electrónica: 138.639 neuronas y 15,1 millones de conexiones entre pares. Shiu et al. (2024) le pusieron a ese cableado neuronas integradoras con fuga (LIF), sin entrenar nada, y predijeron qué circuitos se encienden al sentir azúcar. Lo comprobaron después en moscas vivas. Queríamos correr ese modelo en el navegador, en la GPU, y verlo en 3D.

**Qué construimos** (página aparte: [conectoma/](conectoma/)):
- `herramientas/convertir_conectoma.py` pasa las tablas públicas a 25 MB:
  - las conexiones en CSR;
  - los destinos como diferencias en varint, con las neuronas reordenadas por curva de Morton para que las conectadas tengan índices cercanos;
  - los pesos en int8 con escape.
- El motor hace tres despachos por paso de 0,1 ms:
  - integrar cada neurona;
  - contar las espigas;
  - propagarlas con un grupo de trabajo por espiga, que suma con `atomicAdd` en un anillo de 18 pasos (el retardo de 1,8 ms).

  Los pesos son enteros (número de sinapsis con signo), así que la suma atómica es exacta.
- `herramientas/referencia_lif.py` hace la misma simulación en CPU con numpy, leyendo las tablas originales. Sirve para validar.

**Qué salió.** Estímulo: los receptores de azúcar del ejemplo de Shiu a 150 Hz durante 1 s.

| | Referencia CPU (3 ensayos) | WebGPU (5 ensayos) |
|---|---|---|
| Neuronas activas por ensayo | 398 | 385 |
| MN9, motoneurona de la probóscide | 98 Hz | 96 Hz |
| Tasa media de las 60 más activas | 127 Hz | 126 Hz |
| Correlación de las 60 más activas | | r = 0,986 |

- El paper habla de «unas 400» neuronas activas.
- La GPU simula 1 s en 0,52 s, es decir, **1,9 veces más rápido que el tiempo real**, con el cerebro entero.
- Con amargo, MN9 queda en 0 Hz.
- Si se silencian las dos motoneuronas CB0700 (las más activas), MN9 también se apaga.

![El cerebro de la mosca con los receptores de azúcar estimulados: la actividad se enciende en la zona subesofágica](docs/bitacora/28-conectoma-azucar.jpg)

**Lo que aprendimos:**
- Un cerebro entero de insecto cabe de sobra en una GPU de navegador. El cuello de botella no es la cantidad de neuronas sino los despachos por paso.
- Sin actividad espontánea, el modelo está en reposo hasta que se lo estimula. Es una limitación del modelo, no un error.

## 22. Formas que se heredan: un primer intento

**El objetivo:** que los organismos puedan evolucionar formas que los ayuden a prevalecer y a diferenciarse. Que la forma tenga un costo y un beneficio: lo compacto se defiende mejor y lo alargado o ramificado come más.

**Primero, medir.** El laboratorio ahora describe el morfoespacio de los organismos de 20 células o más:
- **redondez:** raíz del cociente entre los ejes, 1 = redondo;
- **fracción de borde;**
- **compacidad:** qué parte del círculo que ocupa el organismo está llena de células;
- **formas efectivas:** e^H sobre clases de forma y tamaño;
- **heredabilidad:** qué parte de la variación de forma explica el genoma, ω² entre genomas con 2 organismos o más.

**Lo que había:** conviven unas 13 formas distintas, pero la forma casi no se hereda: heredabilidad de la redondez de 0 a 0,14. Sin herencia, la selección no tiene sobre qué actuar.

**Lo que probamos:**
- **Exposición** (ya existía, ahora con deslizador): el interior absorbe menos y el borde come más. No cambió las formas.
- **Gen 14, polaridad** (opción «Gen de polaridad de división»), en tres pasos:
  1. Orientar el eje de división hacia afuera (crecer por las puntas) o a lo largo del borde (crecer redondo).
  2. Pegarse más por los polos o por los costados.
  3. Que sólo se dividan las puntas o sólo el interior.
- **Prueba de fuerza bruta:** con la polaridad forzada al máximo en todos (±0,95), la redondez salió igual (0,55–0,60) con el tejido fluido, con espacio libre y con el tejido rígido. Recién con la zona de crecimiento se ve a simple vista una diferencia: organismos lobulados contra manchas compactas.
- **Con el gen libre para evolucionar** (3 semillas, 6000 ticks): no apareció una relación clara entre el gen y la forma. La heredabilidad de la compacidad fue de 0,08–0,65 con el gen y de 0,08–0,36 sin él, y las diferencias entre grupos cambiaron de signo según la semilla.

**Por qué no alcanzó:**
- **Apiñamiento:** los organismos llenan el mundo como una espuma, y cada uno tiene la forma del hueco que le dejan los vecinos.
- **Tejido líquido:** con la adhesión, el deslizamiento y el intercambio de vecinas que pusimos para que cada tipo encuentre su sitio, cualquier forma se redondea, como una gota. Ordenar por tipo pide un tejido fluido, y conservar una forma pide uno sólido.

**Segundo intento: uniones madre–hija.** Como en las algas filamentosas y los hongos, cada célula queda unida a su madre por un resorte. La red de uniones sería la forma del organismo, y las reglas que la arman se heredarían:
- cada célula guarda hasta 4 uniones (su madre y 3 hijas) por su número único, así sobreviven al reordenamiento de la memoria;
- el gen 14 decide si la hija nace en la punta de la cadena o de costado;
- un gen 15 decide cuánto se pega a las vecinas con las que no está unida.

**Qué pasó:** las uniones funcionan, pero no duran.
- Sólo el 10–15 % de las células conserva la unión con su madre.
- Entre las recién nacidas, un tercio: las demás son propágulos que fundan otro organismo.
- Entre las de más de 200 ticks, el 5 %: la madre ya murió, de vieja o mordida.
- Con la forma forzada (cadenas abiertas contra formas compactas), la redondez salió 0,64 contra 0,63, y 0,59 contra 0,59 con el tejido rígido.
- Sin depredadores para que las células vivan más, la multicelularidad se derrumba (2 %): el tamaño sirve justamente para protegerse de ellos.

**Conclusión:** en este mundo las células se renuevan demasiado rápido para que una red de uniones sostenga una forma. No quedó en el motor: agregaba una región de memoria para todas las células y no aportaba nada medible. El código está en la rama `experimento-uniones`.

**Tercer intento: matriz extracelular.** Algo que dure más que las células, como la pared de las plantas o la matriz de los tejidos:
- cada organismo deposita «pared» en una grilla (una celda cada 2 unidades), con dueño;
- la pared se degrada despacio, con una vida media de unos 350 ticks, más que una célula típica;
- la pared ajena densa no se puede pisar, así que entre organismos quedan paredes;
- en el contorno de la pared propia, las células reciben un empujón hacia adentro, y el organismo sólo crece donde una célula que se asoma alcanza a depositar pared;
- el gen 14 decide quién deposita de más: las puntas (crecer en dedos y ramas) o todo el borde (crecer redondo).

**Qué pasó:**
- Con la primera versión (atraer hacia la pared más densa), los rastros de los organismos que se mueven y mueren cubrieron el 95 % del mundo y bloquearon a los vivos.
- Con la pared que confina, la cobertura bajó al 60–70 %, pero la forma forzada siguió igual: redondez 0,58 contra 0,57 y compacidad 0,87 contra 0,88.
- En pantalla se ve el porqué de fondo: los organismos son chicos (unas 20 células de mediana) y viven poco, porque se los comen, se parten o se reproducen enseguida. Con 20 células no hay diferencia entre crecer por las puntas o parejo: todo es una manchita.

**Conclusión de los tres intentos:** una forma necesita **tamaño y tiempo** para expresarse. El código de la matriz está en la rama `experimento-matriz`.

**Organismos más grandes.** Primero medimos qué los limitaba:
- **El tamaño adulto heredable** (gen 13) ya había evolucionado a unas 256 células, cerca del máximo posible de 360.
- **Casi ninguno llegaba:** sólo el 1 % alcanzaba el 80 % de su tamaño adulto, y el 77 % de las muertes eran mordiscos.
- **La mediana engañaba.** Daba 2 células porque contaba miles de pedacitos que quedan de los mordiscos, pero ya había unos 140 organismos de 100 células o más, con el 38 % de las células. En las pruebas de forma habíamos medido sobre todo organismos de 20 a 60 células.

Las palancas ecológicas (refugio por tamaño más fuerte, más defensa en grupo, mordiscos más débiles, presas que rinden menos, más alimento) no cambiaron eso de forma clara.

**Lo que sí funcionó: subir el techo.** El gen del tamaño adulto estaba amontonado contra su límite. Un parámetro nuevo, `adultSpan`, define hasta dónde puede evolucionar ese tamaño (semillas 1 y 7, 6000 ticks):

| Techo del tamaño adulto | Tamaño típico (ponderado por célula) | Organismos de ≥ 500 | Células en ellos | El más grande |
|---|---|---|---|---|
| 360 (antes) | 106–133 | 1–6 | 1–3 % | 632–858 |
| 1.260 | 502–575 | 27–48 | 28–39 % | ~1.800 |
| **3.060** | **~990** | **40–51** | **45–47 %** | **3.700–4.450** |

- La evolución tomó enseguida el margen nuevo: el tamaño adulto de los genomas subió a 900–1.700 células.
- La fracción de células en organismos se mantuvo (68–82 %).
- En pantalla aparecen organismos de miles de células, alargados y con brazos.
- Quedó en 3.060 en «Organismos complejos», con el deslizador «Tamaño adulto máximo».

**Y la forma, con organismos grandes:**
- En los de 300 células o más, el gen de polaridad forzado a crecer por las puntas da más borde en las dos semillas (0,25 y 0,20 contra 0,17 y 0,18): organismos más lobulados.
- Es la primera señal consistente del gen sobre la forma, pero modesta. El gen sigue apagado por defecto.

![Un organismo de 2.063 células que crece por el interior, con el techo de tamaño nuevo](docs/bitacora/29-organismo-grande.jpg)

**¿Se separan linajes de formas distintas?** Dejamos el gen de polaridad libre para evolucionar, con el techo nuevo, en 3 semillas y 8000 ticks, midiendo sólo organismos de 300 células o más:

| | Correlación gen–borde | Gen medio (ponderado por células) |
|---|---|---|
| Gen libre | +0,34 · +0,35 · +0,39 | — |
| Control (gen sin efecto) | −0,21 · −0,26 · −0,47 | — |
| Gen + exposición 0,5 | +0,23 · −0,01 · +0,02 | +0,23 · −0,24 · −0,19 |
| Gen sin exposición | +0,49 · +0,39 · −0,23 | +0,38 · −0,32 · −0,11 |

**Qué muestra:**
- Hay **episodios de divergencia**. En la semilla 3, a los 4000 ticks, convivían 29 organismos grandes que crecen por las puntas (borde 0,41, lobulados) y 20 que crecen por el interior (borde 0,13, compactos), con una correlación gen–borde de 0,79.
- **No son estables:** a los 8000 ticks los de las puntas habían desaparecido, y al repetir la corrida no volvieron a aparecer. El motor no es exactamente repetible, porque la GPU resuelve las operaciones simultáneas en distinto orden.
- **El gen deriva al azar.** La exposición, que debería premiar comer por el borde, no inclina la balanza hacia ninguna forma.
- **El control muestra correlaciones del mismo tamaño:** con pocos organismos grandes (de 11 a 87), los linajes arrastran diferencias de forma por otros motivos.

**Conclusión:** con organismos grandes, el gen ya cambia la forma, pero ninguna forma da una ventaja que la selección pueda sostener. Para que se separen linajes de formas distintas, la forma tiene que pesar en la supervivencia o en la alimentación más que la deriva. Por ejemplo, depredadores que muerden más fácil a los organismos con mucho borde, o alimento repartido de manera que convenga estirarse para alcanzarlo.

Quedaron en el motor, apagados por defecto: el gen de polaridad (`divPolarity`), la exposición en la interfaz y la prueba `polForce` del laboratorio.

## 23. Los túneles y una forma que da ventaja

**Los túneles.** En una captura aparecieron estructuras quietas, verde pálido, en filas con canales oscuros entre ellas, que no eran un organismo. Investigándolas:
- **Son soma huérfano:** células de soma que quedaron separadas de su organismo (al fragmentarse o al alejarse el resto), cada una como un «organismo» de una o dos células. En una corrida eran el 11 % de todo el soma, concentradas en algunas zonas.
- **Forman filas:** los organismos distintos se repelen (la pared entre cuerpos), así que un montón de soma suelto apretado queda espaciado como un cristal, con canales vacíos entre filas.
- **Duran quietas:** el soma no se divide, gasta poco y recibe 80 % menos daño.
- **En biología no pasa:** una célula que se despega de su tejido se suicida (anoikis). Queda como idea.

**Una forma con costo y beneficio claros: la porosidad.** El gen de polaridad cambiaba poco la forma porque la física del tejido la borraba. Buscamos un rasgo que actúe directamente sobre lo que importa: cuánto contacto hay entre las células del organismo. Comer (con exposición, el interior rodeado come menos) y defenderse (cada vecina pegada reduce el mordisco) dependen de esos contactos. El gen 15 controla la **porosidad del tejido**:
- **poroso:** menos contacto efectivo y las células algo más separadas; el alimento llega al interior, pero el organismo se defiende peor;
- **denso:** se defiende mejor, y el interior pasa hambre.

**Primero, sin control:** con el gen libre, la porosidad media no siguió lo esperado. Unos pocos linajes ganan por muchas razones a la vez (su red, sus otros genes), y el valor del gen viaja con ellos. Ese arrastre tapa la selección sobre un solo rasgo.

**Después, la prueba de competencia** (como en los experimentos de evolución en laboratorio):
- se tomaron dos genomas de una corrida evolucionada, el herbívoro más exitoso en organismos y una depredadora;
- todos los fundadores herbívoros son copias del mismo genoma, la mitad densos y la mitad porosos, idénticos en todo lo demás;
- se mide qué fracción de los herbívoros lleva la versión porosa.

Fracción porosa a los 6000 ticks, partiendo de 0,50 (semillas 1 · 3 · 7 · 5 · 9):

| | Fracción porosa | Media |
|---|---|---|
| Gen activo, sin exposición | 0,36 · 0,16 · 0,03 · 0,14 · 0,01 | **0,14** |
| Gen activo, exposición 0,8 | 0,55 · 0,90 · 0,76 · 0,67 · 0,20 | **0,61** |
| Control (gen sin efecto), sin exposición | 0,46 · 0,58 · 0,08 · 0,61 · 0,08 | 0,36 |
| Control, exposición 0,8 | 0,33 · 0,50 · 0,28 · 0,46 · 0,41 | 0,40 |

**Lo que muestra:**
- **El ambiente decide qué forma gana.** Con el gen activo, la exposición favorece lo poroso en las 5 semillas (+0,48 en promedio). En el control la diferencia entre ambientes es azar (+0,03, con signo variable).
- **Sin exposición gana lo denso:** queda por debajo del control en las 5 semillas, porque protege de la depredación.
- **Con exposición gana lo poroso:** queda por encima del control en 4 de 5, porque deja comer al interior.
- **El azar pesa:** en el control la frecuencia llegó hasta 0,08 o 0,61. Por eso hacen falta varias semillas y un control.

**Es la primera forma que da una ventaja evolutiva medible en FSim.** Quedó activada en «Organismos complejos» con exposición 0,8, con la casilla «Gen de porosidad del tejido». La tarjeta del organismo dice si su tejido es poroso, denso o intermedio.

![Organismo poroso de 1.126 células, con exposición: las células quedan separadas, como una esponja](docs/bitacora/30-tejido-poroso.jpg)
![Organismo denso de 1.659 células, sin exposición: células apretadas y mucho soma de protección (azul)](docs/bitacora/31-tejido-denso.jpg)

## 24. Nichos: luz, nutrientes y restos

**La pregunta:** ¿qué paso biológico falta para que haya organismos con estrategias, formas y comportamientos distintos? **La respuesta: nichos.**

**Por qué no aparecían.** Con un solo recurso rige la **exclusión competitiva** (Gause): dos especies que comen exactamente lo mismo no conviven, porque la mejor desplaza a la otra. En FSim pasaba eso:
- todas comían del mismo campo de nutrientes;
- las depredadoras mordían a cualquiera;
- el mundo cambiaba en cuánta comida había, no en qué convenía hacer.

Lo vimos con la porosidad: en cada ambiente ganaba una sola forma.

**El cambio: tres recursos** (casilla «Recursos múltiples», escenario «Nichos»):
- **Luz.** Llega cada tick a cada casilla y no se acumula. Se reparte entre las células que la piden ahí: eso es la sombra. Hay una franja iluminada y una oscura (`lightBands`), como aguas someras y profundas, y siguen las estaciones.
- **Nutrientes.** El campo de siempre, en manchas.
- **Restos.** Lo que deja cada célula al morir (cuerpo y energía) va a un campo de restos que se esparce poco y se mineraliza despacio, de vuelta a nutriente.

**La estrategia está en tres genes nuevos (16 a 18)**, en un cuarto bloque del genoma. Reparten el esfuerzo entre luz, nutrientes y restos, con **rendimiento convexo**: rinde = reparto². Una especialista rinde 1; una que reparte por igual, 1/3. Es la misma idea que los oficios del soma.

Además, cada célula **huele lo que come**: el sentido de «comida» y su gradiente mezclan nutrientes, restos y luz según su estrategia. Antes sólo olía nutrientes.

**Para que el mundo no se sature:**
- **Ciclo celular mínimo** (`cycleMin`): una célula espera N ticks entre divisiones.
- **Mundo de 2048 × 2048:** el mismo tope de un millón de células en cuatro veces la superficie.

Con «Equilibrado», 616.000 células cubrían el mundo a los 1.600 ticks: la **ocupación** era 0,99 (fracción de casillas de 4 × 4 con alguna célula).

**Lo que costó: las descomponedoras.** Al principio desaparecían en todas las corridas, aunque los restos se acumulaban (más que los nutrientes).
- **No era un error del motor.** Sembradas solas, crecían y después declinaban.
- **El motivo:** los restos no se renuevan en el lugar. Una colonia se come su mancha en pocos ticks, mientras que los nutrientes rebrotan.
- **Las fundadoras se morían de hambre** antes de que hubiera muertos. Lo arregló un **sedimento orgánico inicial** parejo.
- **Tampoco veían los restos.** Lo arregló el olfato del punto anterior.
- **Lo decisivo:** que el cadáver entero quede como restos y que se mineralicen despacio (0,0003 por tick). Así se forma un depósito que dura.

**Lo que también costó: las depredadoras.** Con el mordisco de siempre (0,15), las fotosintéticas eran presa fácil porque casi no se mueven. Las cazadoras llegaban al 50–87 % y la población se derrumbaba (2.561 células en una corrida). Con un mordisco de 0,08 el sistema se estabiliza.

**Resultado** (mundo 512, 60 especies × 15, 8.000 ticks; escenario «Nichos»: mordisco 0,08, ciclo celular 40, fertilidad 0,6, manchas 4, luz 0,25, mineralización 0,0003):

| Semilla | Luz | Nutrientes | Restos | Caza | Estrategias efectivas | Dónde viven las de luz / nutrientes (0 = franja oscura, 1 = iluminada) | Ocupación |
|---|---|---|---|---|---|---|---|
| 1 | 65 % | 3 % | 0,1 % | 32 % | 2,15 | 0,76 / 0,25 | 0,43 |
| 2 | 32 % | 15 % | 9 % | 44 % | 3,41 | 0,61 / 0,34 | 0,57 |
| 3 | 56 % | 1 % | 3 % | 40 % | 2,30 | 0,60 / 0,17 | 0,64 |

**Lo que muestra:**
- **Conviven tres o cuatro estrategias** de forma sostenida.
- **Cada una se va a su región:** las fotosintéticas a la franja iluminada y las de nutrientes a la oscura. Es una partición de nichos que nadie programó.
- **El mundo ya no se satura:** la ocupación es de 0,43 a 0,64, contra 0,99.
- **En la interfaz** (1024, 160 especies × 15) a los 4.000 ticks: 45 % luz, 17 % nutrientes, 6 % restos y 32 % caza; 3,3 estrategias efectivas y 21 linajes efectivos.

**Para verlo:**
- **Color «Estrategia»:** verde luz, azul nutrientes, ocre restos, rojo caza.
- **Fila «Estrategias» del panel** de indicadores.
- **La tarjeta del organismo** dice de qué come.

![Escenario «Nichos» a los 4.000 ticks: césped verde de fotosintéticas, manchas azules de consumidoras y cazadoras rojas](docs/bitacora/32-nichos.jpg)

**Lo que sigue** está esbozado en [docs/esbozo-mundo.md](docs/esbozo-mundo.md):
- un mundo con regiones distintas (aguas someras, fondo, fumarolas, arrecife, mar abierto), cada una con su propia mezcla de luz, nutrientes, restos, riesgo y costo de moverse;
- depredadoras con **preferencias heredables**: una firma de superficie en cada célula y una imagen de búsqueda en las cazadoras, con un compromiso entre especialista y generalista. Así, ser raro da ventaja («matar al ganador»).

## 25. Depredadoras con preferencias: ser raro protege

**La idea.** Hasta acá una depredadora mordía a cualquier célula ajena. Ser la presa más común no costaba nada, así que nada frenaba a la ganadora. En la naturaleza, los depredadores forman una **imagen de búsqueda** (Tinbergen) y cambian a la presa más abundante (**cambio de presa**, Murdoch). En los microbios, los virus y protistas que «matan al ganador» (Thingstad) mantienen cientos de linajes juntos.

**Lo que se agregó** (casilla «Depredadoras con preferencias»):
- **Gen 19, firma.** Cada célula tiene una firma química heredable: un ángulo de 0 a 1, neutro para ella.
- **Gen 20, imagen de búsqueda innata.** El punto de partida de cada cazadora.
- **Gen 21, especificidad.** El ancho σ de su preferencia, de 0,05 (especialista) a 0,5 (generalista).
- **El mordisco rinde** (0,2/σ)^0,5 · e^(−d²/2σ²), donde d es la distancia entre la firma de la presa y la imagen de la cazadora. La especialista rinde el doble con su presa y casi nada con las demás. La generalista muerde a todas, pero menos.

**Primer intento: imagen heredada.** No funcionó:
- El solapamiento entre lo que buscan las cazadoras y lo que hay quedó en 0 a 0,18, igual que sin preferencias.
- La diversidad de firmas no subió.
- Aun con un compromiso más fuerte (exponente 1 en lugar de 0,5), σ quedó clavada en 0,4.

Las presas escapan por mutación mucho más rápido de lo que las cazadoras las alcanzan, porque tienen muchos más nacimientos.

**Segundo intento: imagen aprendida.** Así es en la naturaleza: la imagen de búsqueda se aprende, no se hereda.
- Cada cazadora corre su imagen hacia la firma de las presas que encuentra (5 % por evaluación de la red), y sus hijas la heredan.
- Se guarda en la mitad alta del registro de daño (RSTATE.z, dos valores f16), sin agrandar la memoria.
- Al principio aprendía sólo de las mordidas que le salían bien. Entonces una especialista nunca aprendía a cazar algo distinto de lo que ya buscaba. Aprender de los encuentros lo resolvió.

**Resultado del seguimiento:** el solapamiento subió a 0,33–0,65. Las cazadoras siguen a las presas comunes.

**La prueba decisiva: ventaja de lo raro** (`FSimLab.rareTest`).
- Las presas son idénticas salvo la firma: 0,25 o 0,75, lo más lejos posible.
- Las cazadoras también son idénticas entre sí.
- Una firma empieza rara (10 %) o común (90 %).
- Se mide el cambio de su fracción entre los 1.000 y los 3.000 ticks, con y sin preferencias, en la misma semilla.

| Firma 0,75 al… | Con preferencias | Sin preferencias | Diferencia (con − sin) |
|---|---|---|---|
| 10 % (rara), semillas 1–6 | +0,05 · +0,13 · +0,58 · +0,30 · +0,03 · −0,06 | +0,04 · −0,02 · 0,00 · +0,36 · −0,05 · −0,10 | **+0,14** de media, positiva en 5 de 6 |
| 90 % (común), semillas 1–3 | −0,17 · −0,12 · +0,14 | −0,12 · +0,10 · +0,19 | **−0,11** de media, negativa en 3 de 3 |

**Lo que muestra:**
- **Con preferencias, la misma firma gana cuando es rara y pierde cuando es común.** Es **selección dependiente de la frecuencia negativa**, el mecanismo que mantiene la diversidad, y aparece en 8 de 9 comparaciones.
- **El efecto es modesto y ruidoso:** el azar mueve la fracción tanto como la selección. Por eso hace falta la comparación pareada.
- **La especificidad evoluciona hacia generalista** (σ ≈ 0,2–0,4). Todavía no aparecen especialistas.

**En el escenario «Nichos»** (3 semillas, 8.000 ticks):

| | Estrategias efectivas | Ocupación |
|---|---|---|
| Sin preferencias, mordisco 0,08 | 1,80 · 2,53 · 2,33 (media 2,22) | 0,70 · 0,45 · 0,65 (0,60) |
| Con preferencias, mordisco 0,08 | 1,71 · 2,93 · 2,54 (2,39) | 0,91 · 0,91 · 0,71 (0,84) |
| **Con preferencias, mordisco 0,10** | 2,57 · 2,24 · 2,59 (**2,47**) | 0,73 · 0,67 · 0,71 (0,70) |

Las generalistas muerden algo menos que antes y el mundo se llenaba más. Con mordisco 0,10 se compensa, y así quedó el escenario.

**Nota:** los genes nuevos usan números del sorteo inicial, así que las fundadoras de cada semilla cambiaron respecto de la etapa 24. Por eso la base sin preferencias se volvió a medir con el código nuevo.

**Para verlo:**
- **Color «Firma»:** el tono es la firma; las cazadoras, pálidas, llevan el tono de la firma que buscan.
- **Fila «Presas» del panel:** firmas efectivas, solapamiento y σ media de las cazadoras.
- **El inspector** muestra la firma y, en las cazadoras, qué buscan y si son especialistas.

![Escenario «Nichos» con el color «Firma» a los 3.500 ticks: manchas de presas con firmas distintas; las cazadoras, pálidas, del tono que buscan. Panel: 8,1 firmas efectivas y 63 % de solapamiento](docs/bitacora/33-firmas.jpg)

## 26. Un mundo con regiones

**La idea.** Hasta acá el mundo cambiaba en *cuánto* alimento había. Faltaba que cambiara *qué conviene hacer*. Ahora cada casilla pertenece, en distinta medida, a una de cinco regiones (casilla «Regiones», escenario «Regiones»):

| Región | Luz | Nutrientes | Otros |
|---|---|---|---|
| Aguas someras | ×1,3 | ×0,6 | — |
| Fondo profundo | nada | ×0,25 | caen restos desde arriba («nieve marina») |
| Fumarolas | nada | ×3,5 | agua tóxica: cuesta 0,004 de energía por tick |
| Arrecife | ×0,7 | ×1 | refugio: morder rinde un 60 % menos |
| Mar abierto | ×0,3 | ×0,45 | moverse cuesta la mitad |

**El mapa** sale de la semilla, con un sorteo aparte para no cambiar las fundadoras:
- Las fumarolas son manchas gaussianas.
- Las otras cuatro regiones se reparten con ondas lentas (periódicas, porque el mundo es un toro) y un softmax. Así las fronteras son graduales: hay **ecotonos**.
- Se guarda como 4 planos de pesos junto a los campos de nutrientes.
- El fondo de la vista lo muestra con un tinte por región, y el inspector dice en qué región está cada célula.

**El primer ajuste.** Con fronteras muy suaves y fumarolas chicas (1 % del área), a los 8.000 ticks la luz dominaba en todas partes, incluso en el fondo: una casilla «de fondo» todavía recibía luz de la vecina. Ajustes:
- fronteras más nítidas (softmax ×14 en lugar de ×6);
- fumarolas más grandes (3 % del área);
- menos luz fuera de las someras.

**Resultado** (mundo 512, 60 especies × 15, 8.000 ticks). El control es el mismo mapa, medido sin que las regiones tengan efecto. β es la diferencia media de composición de estrategias entre regiones (distancia de variación total: 0 = iguales, 1 = nada en común):

| | β | Estrategias efectivas | Ocupación |
|---|---|---|---|
| **Regiones con efecto** | 0,24 · 0,37 · 0,33 (media **0,31**) | 3,07 · 3,27 · 3,13 (**3,16**) | 0,74 · 0,94 · 0,74 |
| Control | 0,09 · 0,14 · 0,09 (0,11) | 2,07 · 2,93 · 2,80 (2,60) | 0,75 · 0,96 · 0,89 |

**Lo que muestra:**
- **Las regiones triplican la diferencia entre zonas** y suman más de media estrategia efectiva.
- **En las fumarolas dominan las consumidoras de nutrientes** en las tres semillas (55–79 %).
- **En las someras, las fotosintéticas** son la estrategia más común en dos de tres semillas (55–56 %). En la otra ganan las cazadoras (62 %).
- **Las descomponedoras están más en el fondo que en otras regiones**, pero siguen siendo pocas (4–13 %).
- **Fuente y sumidero.** Hay células de luz en el borde del fondo (peso de fondo 0,74): llegan desde las someras, tienen menos energía (0,36 contra 0,44) y casi no se dividen. Son el 6 % de las fotosintéticas.

**Para verlo:** escenario «Regiones» con el color «Estrategia». Desde la consola, `FSimLab.regionRun` da la composición de cada región.

![Escenario «Regiones» a los 4.000 ticks: un mosaico de estrategias por zonas; 3,1 estrategias efectivas](docs/bitacora/34-regiones.jpg)

## 27. Barreras entre regiones

**La idea.** Con regiones, cada zona armaba su comunidad, pero las células iban y venían libremente entre zonas. En la naturaleza, una cordillera, un istmo o un desierto separan poblaciones, que entonces divergen por su cuenta (**especiación alopátrica**). Faltaba probar si pasa lo mismo acá.

**Lo que se agregó** (control «Barreras entre regiones», de 0 a 100 %):
- **Dónde van las paredes.** Se marcan las casillas del borde entre regiones dominantes, con 2 casillas de grosor (8 unidades).
- **Los pasos.** Cada casilla del borde lleva el cuantil de un ruido suave. Con barreras = b se cierra la fracción b del borde, y los pasos quedan en tramos continuos, no salpicados.
- **Las reglas.** Una célula no puede entrar en una pared (se queda y rebota), pero sí salir si quedó adentro. Una hija nunca nace dentro de una pared: si le tocaba, nace en el lugar de la madre.
- **La vista.** Las paredes se ven grises.
- **El escenario «Regiones»** viene ahora con el 85 % del borde cerrado.

**Resultado** (mundo 512, 60 especies × 15, la misma semilla con y sin barreras, 85 % del borde cerrado):
- **F_ST** mide cuánto de la variación genética está entre regiones y no dentro de ellas: 0 = todas iguales. Se calcula sobre 64 pesos de la red.
- **β de linajes** compara qué linajes viven en cada región, por el tono heredado del genoma (16 clases).

| Semilla | F_ST a 4.000 ticks (sin → con) | F_ST a 8.000 | β de linajes a 8.000 | β de estrategias a 8.000 |
|---|---|---|---|---|
| 1 | 0,036 → 0,071 | 0,084 → 0,090 | 0,31 → 0,40 | 0,30 → 0,38 |
| 2 | 0,041 → 0,070 | 0,053 → 0,104 | 0,22 → 0,49 | 0,29 → 0,38 |
| 3 | 0,033 → 0,065 | 0,029 → 0,089 | 0,38 → 0,27 | 0,17 → 0,45 |
| **Media** | **0,037 → 0,069** | **0,055 → 0,094** | 0,30 → 0,39 | **0,25 → 0,40** |

**Lo que muestra:**
- **Con barreras, los genomas divergen entre regiones casi el doble**, en las tres semillas y en los dos momentos (6 de 6).
- **Cada región se especializa más:** la diferencia de estrategias sube en las tres semillas.
- **Los linajes se separan en dos de tres semillas.** En la tercera, a los 8.000 ticks, un linaje cruzó por los pasos y se extendió.
- **La ocupación baja un poco** (0,87 → 0,80): las paredes ocupan lugar y frenan la recolonización.
- **Todavía no hay especiación** en sentido estricto: el mundo es clonal y no hay cruzamiento que se pueda interrumpir. Lo que se ve es divergencia por aislamiento.

**Para verlo:** escenario «Regiones» con el color «Estrategia» o «Linaje»; cada compartimento toma su propio color. Desde la consola, `FSimLab.barrierRun` mide F_ST y β.

![Escenario «Regiones» con barreras, a los 3.600 ticks: cada compartimento con su propia comunidad](docs/bitacora/35-barreras.jpg)

## 28. Organismos en regiones

**La idea.** Hasta acá había dos líneas separadas. «Organismos complejos» tenía cuerpos de miles de células, pero un ambiente simple. «Nichos» y «Regiones» tenían la ecología (tres recursos, cazadoras con preferencias, regiones y barreras), pero sólo células sueltas. Ahora están juntas en un escenario nuevo, **«Organismos en regiones»**: los parámetros de «Organismos complejos» más recursos múltiples, regiones, barreras al 85 % y depredadoras con preferencias.

**El motor no necesitó cambios**: las dos partes ya funcionaban juntas. Un detalle: la luz llega igual a todas las células del cuerpo, aunque estén rodeadas, mientras que los nutrientes y los restos sólo llegan bien a las expuestas. Por eso un organismo fotosintético no paga por tener interior.

**Calibración del mordisco** (mundo 512, 60 especies, 8.000 ticks):
- Con el 0,25 de «Organismos complejos», y también con 0,10, en la semilla 2 las cazadoras se quedaron con casi todo (1,1 estrategias efectivas).
- Con 0,07 no pasó en ninguna semilla, y así quedó el escenario.

**Resultado con mordisco 0,07.** El control es «Organismos complejos» con las mismas semillas. «En organismos» es la fracción de células en cuerpos de 30 o más:

| Semilla | En organismos, control (4.000 / 8.000) | En organismos, en regiones (4.000 / 8.000) | Estrategias efectivas a 8.000 |
|---|---|---|---|
| 1 | 0,26 / 0,22 | 0,31 / 0,38 | 3,56 |
| 2 | 0,32 / 0,08 | 0,28 / 0,47 | 3,33 |
| 3 | 0,33 / 0,06 | 0,49 / 0,36 | 2,92 |
| **Media** | 0,30 / **0,12** | 0,36 / **0,40** | **3,27** |

**Lo que muestra:**
- **Los organismos se mantienen mucho mejor en un mundo variado.** En el control se van deshaciendo y a los 8.000 ticks quedan en el 12 % de las células. Con regiones siguen en el 40 %, en las tres semillas.
- **Conviven organismos con estrategias distintas:** fotosintéticos, consumidores de nutrientes, comedores de restos y cazadores, con 3,3 estrategias efectivas.
- **El reparto por región es más débil que con células sueltas.** En las fumarolas dominan los organismos que comen nutrientes en dos de tres semillas (75–89 %), pero en las otras regiones la mezcla varía de semilla en semilla.
- **La porosidad no sigue un patrón claro por región.**
- **Una salvedad de la medida:** cada organismo se asigna a la región de una de sus células, y los cuerpos grandes cruzan fronteras.

**Para verlo:** escenario «Organismos en regiones», con el color «Estrategia» (qué come cada cuerpo) o «Tipos» (germen y tejidos). Desde la consola, `FSimLab.orgRegionRun` da, por región, los organismos, su tamaño, su porosidad y su estrategia.

![«Organismos en regiones» a los 4.000 ticks: 51 % de las células en organismos y 3,3 estrategias efectivas](docs/bitacora/36-organismos-regiones.jpg)

## 29. Lo que aprendimos: principios

Las «grandes transiciones» de la evolución (Maynard Smith y Szathmáry) comparten un patrón: unidades que se reproducían solas pasan a reproducirse como parte de un todo. Esto es lo que se reprodujo en FSim y lo que no:

| Principio | Qué dice | En FSim |
|---|---|---|
| Regla de Hamilton (`r·B > C`) | Cooperar compensa si el parentesco es alto | **Sí.** Con organismos clonales (cuello de botella), compartir y defenderse en grupo se sostienen |
| Depredación por tamaño (Boraas, 1998) | Un depredador que sólo traga presas pequeñas favorece la multicelularidad | **Sí.** Del ~50 % al 70–95 % de células en organismos |
| Convexidad de Michod | La especialización compensa si el soma aumenta la viabilidad del grupo | **Sí.** El soma sólo persistió cuando cedía su excedente y dejaba de crecer |
| Secuestro de la línea germinal (Weismann, Buss) | Sólo el germen pasa a la descendencia | Implementado; quien funda un organismo es germen |
| Adhesión diferencial (Steinberg) | Las células más cohesivas quedan dentro | **Sí, si el tejido se puede reordenar.** Con contactos blandos entre tipos y más adhesión dentro de cada tipo, el soma queda fuera en todas las semillas |
| Clasificación activa por tipo (*Dictyostelium*) | Cada tipo migra a su sitio | **Sí, con tejido cohesivo** (adhesión 3, uniones 0,9): soma fuera, germen dentro |
| Información posicional (Wolpert, Turing) | Un gradiente da a cada célula su «dirección» | **Sí**, como zonas concéntricas y laberintos con la señal de quórum |
| Tamaño y complejidad (Bell y Mooers, volvocales) | Más tipos celulares en organismos más grandes | **Pasajero.** Aparece y se desvanece |
| Atractores de redes de regulación (Kauffman) | Cada tipo celular es un estado estable de la misma red | La memoria recurrente lo permite; el color «Estado» lo muestra |
| Superficie y volumen; adaptación local | La forma decide cuánto intercambia un organismo con el medio, y la mejor forma depende del ambiente | **Sí, con prueba de competencia.** El tejido denso gana sin exposición (defensa) y el poroso con exposición (alimentación), en 5 de 5 semillas |
| Exclusión competitiva y partición de nichos (Gause, Hutchinson) | Con un solo recurso gana una sola especie; con varios recursos y un compromiso entre ellos, conviven especialistas | **Sí.** Con luz, nutrientes y restos conviven 2,2–3,4 estrategias efectivas, cada una en su franja |
| Heterogeneidad ambiental y diversidad β (Whittaker) | Ambientes distintos sostienen comunidades distintas | **Sí.** Con regiones, la composición difiere el triple entre zonas (β 0,31 contra 0,11) |
| Aislamiento geográfico (alopatría, Mayr) | Poblaciones separadas por una barrera divergen | **Sí, la divergencia.** Con paredes entre regiones, F_ST casi se duplica (0,055 → 0,094, 3 de 3). Especiación no: el mundo es clonal |
| Imagen de búsqueda y cambio de presa (Tinbergen, Murdoch) | Los depredadores aprenden a buscar la presa común; ser raro protege | **Sí, si la imagen se aprende.** Heredada no hace nada; aprendida, la firma rara gana y la común pierde (8 de 9 comparaciones) |
| Anoikis | Una célula que se despega de su tejido se suicida | **No está.** Por eso aparecen los «túneles» de soma huérfano |

**Una lección general:** casi siempre que algo «no aparecía», la causa no era el parámetro sino que **faltaba una razón para que la evolución lo eligiera**. Pasó con la adhesión, que era gratis; con el soma, que no ayudaba a nadie; y con el tamaño, que no protegía. También faltaba a veces un **sustrato físico donde pudiera existir**: organismos separados, con interior.

## 30. Trampas y errores

| Qué pasó | Cómo lo vimos | Arreglo |
|---|---|---|
| El navegador usaba un motor viejo en caché | Faltaban parámetros nuevos en el motor cargado | Forzar la recarga de los scripts antes de cada prueba |
| Un escenario nuevo no aparecía en la página publicada | El menú no mostraba «Regiones», pero el archivo publicado sí lo tenía: el navegador usaba un `main.js` viejo | Los scripts y el estilo llevan una versión (`?v=…`) que cambia con cada publicación |
| Pilas de células superpuestas | 157 células en un radio de 3 | Compensar la repulsión cuando se llega al tope de vecinas |
| Células «zombi» con estado NaN (5–8 %) | Marcas de depuración por bits en los shaders | `tanh` con argumento acotado y muerte de células no finitas |
| Fragmentos con el mismo identificador de cuerpo | Un «cuerpo» de 499 células con radio 275 | Tamaño por componentes conexas en la GPU |
| Métrica engañosa | «Cuerpos» por parentesco que cruzaban medio mundo | Medir por cuerpo y por contacto, mirar en pantalla |
| Medidas de rendimiento ruidosas | El panel oculto hacía variar la GPU | Comparar configuraciones alternándolas |
| Soma gigante | Discos enormes que no se dividen | El soma deja de crecer en su masa de división |
| Fórmula de orden por tipo mal planteada | Todas las células empujaban hacia dentro | Profundidad objetivo por función |
| Organismos partidos en trozos con el mismo identificador | Identificadores de 8.766 células con trozos de 250–600 | Fragmentación: los trozos menores pasan a ser organismos nuevos |
| Con zoom, el tejido era una mancha amarilla | Captura de la versión online | De cerca, discos opacos con membrana en vez de luz sumada |
| «El más grande» no llevaba al más grande | Un organismo de 8.639 células que el botón no encontraba | La búsqueda guardaba el tamaño en 11 bits: todo lo que pasaba de 2.047 empataba. Ahora busca en dos pasadas, primero el tamaño máximo y después una de sus células |
| Los botones de la tarjeta del organismo a veces no respondían | Clics perdidos al azar | La tarjeta se rehacía cada 250 ms: ahora sólo cambian sus datos. Y la consulta periódica pisaba los pedidos del usuario: ahora tienen prioridad |
| En un celular sólo aparecían 7 escenarios | Captura del menú en Android | El navegador no tenía WebGPU y el motor CPU ocultaba los demás sin avisar. Ahora un aviso dice por qué, los escenarios aparecen deshabilitados, se reintenta pedir la GPU sin preferencia de potencia y el mundo se ajusta a lo que admite |
| Más cohesión por tipo apilaba células | Empaquetamiento 2–4 con cohesión 2,5 | Adhesión del mismo tipo sin acercarlas (`homoAdh`) |
| Intercambios que no ordenaban | Organelas igual con y sin ellos | Contarlos en la GPU (390 por tick) y ver que el peso del gen era casi cero: base de 1 |

## 31. Estado actual y próximos pasos

**Hoy FSim tiene:**
- 14 escenarios, desde «Equilibrado» hasta «Organismos complejos», que es el inicial, más «Nichos» (tres recursos), «Regiones» (con barreras) y «Organismos en regiones»;
- organismos clonales que se reproducen con propágulos, línea germinal y tipos de soma con funciones que evolucionan;
- un panel de datos, un minimapa, una interfaz para el celular y selección de organismos enteros con su composición;
- un laboratorio para repetir cada experimento.

**Lo conseguido en el último tramo:**
- Con tejido cohesivo, cada tipo ya ocupa su sitio: germen dentro, soma fuera. Aparecen anillos de soma como membranas.
- Con fragmentación y más rigidez dentro del cuerpo, los organismos duplican su tamaño (mediana 20–27) y dejan de apilarse.
- Con deslizamiento entre tipos y adhesión del mismo tipo, el soma queda hacia fuera en las tres semillas probadas (+0,11 a +0,21).
- Con intercambio de vecinas y soma que se divide sólo en su sitio, aparecen tejidos de un mismo tipo en todas las semillas probadas.
- Con el techo del tamaño adulto en 3.060, hay organismos de miles de células.
- La porosidad del tejido es la primera forma con ventaja evolutiva medible: denso sin exposición, poroso con exposición.
- Un arranque con menos células da más espacio al principio. Lo que importa es mantener muchas especies: 160 especies de 15 células llenan el mundo hacia los ~1000 ticks (antes ~750), con más linajes conviviendo y casi la misma multicelularidad. En cambio, 40 especies de 30 células llenan el mundo más tarde pero pierden los organismos complejos, porque con pocos genomas al azar es raro que alguno sepa formarlos.
- Con tres recursos (luz con sombra, nutrientes y restos) y genes de estrategia conviven fotosintéticas, consumidoras, descomponedoras y cazadoras, cada una en su franja. Con un ciclo celular mínimo y menos fertilidad, el mundo ya no se satura (ocupación de 0,43 a 0,64).
- Con depredadoras que aprenden a buscar la presa común, ser raro protege: la firma rara gana y la común pierde en 8 de 9 comparaciones pareadas.
- Con regiones (someras, fondo, fumarolas, arrecife, mar abierto), cada zona tiene su comunidad: la diferencia entre regiones se triplica (β 0,31 contra 0,11) y hay 3,2 estrategias efectivas.
- Con barreras entre regiones, los genomas divergen casi el doble entre zonas (F_ST 0,055 → 0,094, 3 de 3 semillas).
- Organismos multicelulares y ecología juntos: en un mundo con regiones, los organismos se mantienen en el 40 % de las células, contra el 12 % del ambiente simple, y conviven 3,3 estrategias.

**Lo pendiente:** que las organelas sean nítidas en todas las semillas (hoy van de 0,14 a 0,41) y que el orden no pierda fuerza al haber tanto soma.

**Ideas para el siguiente tramo** (esbozadas en [docs/esbozo-mundo.md](docs/esbozo-mundo.md)):
- que aparezcan cazadoras especialistas (hoy todas evolucionan a generalistas) y probar la toxicidad de las presas (aposematismo);
- adaptación local medida con trasplantes recíprocos entre regiones, y barreras que suban y bajen con las estaciones (migración ocasional);
- que cada región premie una forma de organismo (porosidad, tamaño, tipos de soma): hoy los organismos conviven en las regiones, pero sin una forma propia de cada una;
- anoikis: que el soma que se despega de su organismo muera, como en los tejidos reales (eliminaría los «túneles»);
- la entrada de profundidad (`depthInput`, ya en el motor) ayuda mucho en una semilla: probarla con el deslizamiento en más semillas;
- dejar que la profundidad «adecuada» de cada tipo también evolucione (hoy sale de una regla fija por función);
- más funciones posibles (sentir, transportar) para que haya más oficios entre los que repartir.

### Reproducir los experimentos

Cada escenario está en el selector «Escenario». Para repetir un barrido desde la consola del navegador:

```js
const s = document.createElement('script'); s.src = 'js/lab.js'; document.body.append(s);
FSimLab.search([['base', { bodies: true }], ['boca', { bodies: true, gape: 2, gapeCap: 100 }]], { seeds: [1, 2] });
FSimLab.table();

// Prueba de competencia: herbívoros idénticos salvo la porosidad (gen 15), con exposición 0,8.
const cfg = Object.assign({}, FSimGPU.GPU_DEFAULTS, { bodies: true, germline: true, lifeCycle: true, adultSpan: 3000, porosity: true, exposure: 0.8 });
const bases = await FSimLab.pickBases(cfg, 11);
await FSimLab.compete(cfg, bases, { seed: 3, gene: 15 });   // fracción porosa cada 2000 ticks

// Nichos: estrategias, franja donde vive cada una y ocupación, cada 4000 ticks (resultados en FSimLab.nres).
const N = { resources: true, lightFlux: 0.25, detDecay: 0.0003, bite: 0.08, cycleMin: 40, fertility: 0.6, patchPow: 4 };
FSimLab.nicheBatch([['nichos', N], ['sin frenos', { ...N, bite: 0.15, cycleMin: 0, fertility: 1, patchPow: 2 }]], { ticks: 8000, seed: 2 });

// Regiones: composición de estrategias por región y β, cada 4000 ticks.
await FSimLab.regionRun({ ...N, bite: 0.1, preyPref: true, regions: true, patchPow: 2 }, { seed: 2 });

// Barreras: F_ST (genes) y β de linajes entre regiones, con 85 % del borde cerrado.
await FSimLab.barrierRun({ ...N, bite: 0.1, preyPref: true, regions: true, patchPow: 2, barriers: 0.85 }, { seed: 2 });
```
