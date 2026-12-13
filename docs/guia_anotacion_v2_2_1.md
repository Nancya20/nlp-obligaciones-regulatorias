# Guía de anotación — versión 2.2.1

**Versión 2.2.1 (13 de noviembre de 2026, enviada durante la anotación del gold).** Esta es la guía que debe seguir para anotar. Es la versión 2.2 con **tres aclaraciones más** (destinatario cuando el sujeto es un ministerio u otro sujeto, reapertura de un documento finalizado y par con destinatario vacío; ver el historial); **no cambia el esquema ni ningún otro criterio**. La versión 2.2 es la versión 2.1 con **aclaraciones** surgidas de la sesión de calibración del 13 de noviembre (8 ejemplos de la partición de entrenamiento). **El esquema aprobado no cambia**: mismas capas, mismos valores y mismas reglas de consistencia; solo se precisan criterios que generaban dudas. Los ejemplos de las secciones 1 a 5 son fragmentos reales de otros documentos del corpus (no del que va a anotar); los de la sección 6 son inventados.
La lectura que se muestra en cada ejemplo es la que fija esta guía.

### Historial de cambios

| Versión | Fecha | Cambio |
|---|---|---|
| 2.1 | 7 nov 2026 | Se añade la sección 6 «Criterios complementarios» y tres ajustes de redacción (§2 regla 4, §5 puntos 3 y 4). |
| **2.2** | **13 nov 2026** | Solo aclaraciones, sin cambiar el esquema: (1) §2: habilitación y prohibición cuentan como «sí»; (2) §3.2: todo «sí» lleva al menos un par con tipo, un par por conducta, creado con el botón **«+»** de `ClasificacionObligacion` en el panel de metadatos (no se selecciona texto), y un «no» no lleva pares con tipo; (3) §4.3: **regla práctica nueva** para distinguir habilitación (sí) de competencia enunciada (no, constitutiva), con dos ejemplos; (4) §4.3: un verbo sin modal («notificará») puede ser mandato según su función normativa; (5) §4.4: se recuerda que la remisión que impone un deber es mandato y que no se consulta la norma citada; (6) §6, criterio 4: «cita» en observaciones; (7) §6, criterio 10: cómo se reabre un documento finalizado (Monitoring, clic izquierdo en la celda); (8) §6, criterio 11: se actualiza la referencia a la versión 2.2. |
| **2.2.1** | **13 nov 2026** | Solo tres aclaraciones, sin cambiar el esquema ni otros criterios: (1) §3.1, §3.3 y §6 criterio 8: **MINTEL, cualquier ministerio y cualquier otro sujeto que no sea la ARCOTEL llevan destinatario VACÍO, con el sujeto en `observaciones`**; «regulador» es solo la ARCOTEL; (2) §6 criterio 10: **reapertura** de un documento finalizado: el anotador entra como `admin` SOLO para cambiar el estado en Monitoring (clic izquierdo en la celda del documento y de su usuario), sin abrir ni anotar el documento como `admin`; sale, corrige con su usuario, finaliza y registra la incidencia en `dudas.md`; (3) §3.2: **un par con tipo y destinatario vacío es válido; un par sin tipo nunca es válido**. También se corrige el título del documento (decía «versión 2.1»). |

## 1. Qué se anota

**Alcance.** Los fragmentos que va a anotar son solo de la **parte dispositiva** de cada norma (el articulado que sigue a la fórmula «resuelve», «expide» o similar, y sus anexos). No se le entregan fragmentos de los considerandos (los «Que…» y las citas de otras normas que motivan la norma). Si aun así encuentra un fragmento que sea claramente un considerando o una cita, aplique la regla de la sección 6 (es motivación: `es_obligacion` = no) y anótelo en `dudas.md`.

Cada fragmento (un documento de INCEpTION = un fragmento) lleva, en este orden:

| Paso | Pregunta | Valores |
|---|---|---|
| 1. Extracción | ¿El fragmento es una obligación? | `es_obligacion` = sí / no. Si es **no**, opcional: `subtipo_no_obligacion` = constitutiva |
| 2. Clasificación | Solo si `es_obligacion` = sí: ¿de qué tipo y para quién? Una instancia **por par** | `tipo`: mandato, prohibición, habilitación. `destinatario`: operador, regulador, usuario final, **o vacío** |

Un fragmento con `es_obligacion` = no **no lleva** pares. «No es obligación» y «aún sin anotar» son cosas distintas, por eso `es_obligacion` se marca siempre.
Los spans de la Tarea B (SUJETO, ACCION, OBJETO, CONDICION, PLAZO, EXCEPCION) no cambian: siguen las reglas R1–R7 de la v1.

**No existe el valor «otro».** El destinatario es uno de los tres de arriba o queda vacío (§3.3).

## 2. Paso 1 — ¿es obligación?

**Sí**: el fragmento establece una conducta que alguien debe hacer, no puede hacer o puede hacer por habilitación de la norma. Incluye deberes, prohibiciones, permisos y potestades (lo que la v1 llamaba OBLIGACION, PROHIBICION, PERMISO y POTESTAD). **Aclaración v2.2: «sí» incluye las tres cosas: el mandato (impone hacer), la prohibición (impone no hacer) y la habilitación (concede una facultad o un derecho).**

**No**: el fragmento define, delimita, describe o no tiene contenido normativo (lo que la v1 llamaba CONSTITUTIVA y NINGUNA). Son **una sola clase negativa**.
- **Subtipo opcional `constitutiva`**: solo cuando `es_obligacion` = no y el fragmento es una definición, un ámbito, un objeto o una competencia enunciada. Sirve para analizar errores; **no entra al κ principal** y se reporta de forma descriptiva. Si no aplica (un encabezado, una numeración, texto sin contenido normativo), el subtipo se deja vacío.

Reglas para decidir:
1. Mira el **predicado principal**. Si es definitorio («es», «son», «se entiende por», «se considera», «se define») no es obligación, aunque dentro de una relativa aparezca «deberá» (regla R2 de la v1).
2. Si un artículo define y además impone un deber en otra oración, **cada oración se decide por separado**.
3. Encabezados («Capítulo…», «Sección…»), numeración y rótulos no son obligación.
4. **Todo considerando** («Que, …») **o cita de otra norma**, y los antecedentes y las actuaciones ya ejecutadas, son motivación: **no son obligación**, aunque reproduzcan, citen o describan un deber (§6, criterio 4). Solo se anotan como obligación los deberes que impone la propia norma que estás leyendo.

## 3. Paso 2 — tipo y destinatario

### 3.1 Definiciones operativas

| Tipo | Se usa cuando… | Señales típicas (no excluyentes) |
|---|---|---|
| **mandato** | el fragmento impone hacer algo | «deberá», «está obligado a», «tendrá que», futuro imperativo («entregará», «mantendrá», «se sujetará») |
| **prohibición** | el fragmento impone no hacer algo | «no podrá», «no se podrá», «se prohíbe», «no deberá» (regla R7: «no se podrá» es prohibición, nunca habilitación) |
| **habilitación** | el fragmento concede una facultad, derecho o potestad | «podrá», «tendrá derecho», «está facultado a», «le corresponde decidir» |

| Destinatario | Es… |
|---|---|
| **operador** | el prestador, concesionario o titular de un título habilitante (el regulado) a quien va dirigido el deber o la facultad |
| **regulador** | **solo la ARCOTEL** (su Dirección Ejecutiva, el Directorio) a quien va dirigido el deber o la facultad. **El MINTEL, cualquier ministerio u otra entidad NO son «regulador»: destinatario vacío** (§3.3) |
| **usuario final** | el abonado, cliente, usuario o consumidor a quien va dirigido el deber o a quien se concede el derecho |
| **vacío** | no hay ninguna parte identificable entre los tres (§3.3) |

**El destinatario es la parte a quien va dirigida la norma**: quien debe cumplir (mandato, prohibición) o quien recibe la facultad (habilitación). No es el beneficiario.
Un deber del operador «de asegurar el acceso gratuito de los usuarios» tiene por destinatario al operador; el usuario final solo es destinatario cuando la norma le concede un derecho o le impone un deber a él.

### 3.2 Pares (tipo, destinatario)

**Todo «sí» lleva al menos un par con tipo; un «no» no lleva pares con tipo** (con el subtipo `constitutiva` cuando corresponda, §2). **Aclaración v2.2: un par por conducta, y se crea con el botón «+» de `ClasificacionObligacion` en el panel de metadatos del documento** (el mismo donde se marca `es_obligacion`); **no se selecciona texto del fragmento**, porque esa capa es de metadatos del documento. Se crea **una instancia de `ClasificacionObligacion` por par**. Un fragmento con una sola conducta lleva un par; uno que faculta a una parte y obliga a otra lleva dos (§4.1). **Aclaración v2.2.1: un par con tipo y con el destinatario vacío es VÁLIDO** (el destinatario queda vacío cuando el texto no identifica a ninguno de los tres o el sujeto es otro, §3.3; si el sujeto es otro, anótalo en `observaciones`). **Un par sin tipo nunca es válido**, ni con destinatario ni sin él: todo «sí» necesita al menos un par con tipo.

### 3.3 Cuándo se deja vacío el destinatario

El destinatario se deja **vacío** (no se inventa un valor y no hay «otro») cuando:
1. **El sujeto es otro distinto de los tres**: un ministerio (**incluido el MINTEL**), un órgano judicial, una persona natural que no es usuario ni operador, etc. Se deja vacío y se **anota en `observaciones`** quién es («Ministerio de …»). **Solo la ARCOTEL es «regulador»** (aclaración v2.2.1).
2. **No hay sujeto expreso** y el contexto del fragmento no permite identificar a ninguno (sujeto una cosa, construcción impersonal: regla R5 de la v1). **No se infiere** el destinatario del contexto ni de otros fragmentos.
3. **Remisión pura sin sujeto** (§4.4).

**No** se deja vacío cuando el texto sí nombra o describe claramente a uno de los tres (por ejemplo «los prestadores», «el titular del título habilitante» → operador; «la Dirección Ejecutiva de la ARCOTEL» → regulador; «los abonados» → usuario final). En el cálculo de acuerdo, **«vacío» cuenta como una categoría más**: si una persona deja vacío y otra pone «operador», es un desacuerdo.

### 3.4 Ejemplos

| Fragmento | Lectura |
|---|---|
| **tel-5c145ce86d:00221** — «Los prestadores de servicios del régimen general de telecomunicaciones deberán mantener actualizadas las ofertas de compartición de infraestructura física y publicarlas en el sitio web del prestador.» | sí · (mandato, operador) |
| **tel-89932ff96d:00743** — «La cesión o transferencia de acciones en un poseedor de título habilitante, en cualquier caso, no podrá realizarse si los cesionarios o adquirentes se encontrasen incursos en cualquier supuesto de inhabilitación, prohibición, falta de legitimación o incapacidad para contratar con el Estado ecuatoriano.» | sí · (prohibición, vacío): el sujeto es la operación (una cosa); no se infiere el destinatario |
| **tel-5c145ce86d:00056** — «Los prestadores podrán negociar libremente las condiciones de compartición de infraestructura dentro de lo establecido en la Ley, el presente Reglamento General y las regulaciones que emita la ARCOTEL para el efecto.» | sí · (habilitación, operador) |
| **tel-3cc434a209:00198** — «Los abonados, clientes y usuarios de servicios de telecomunicaciones tendrán derecho:» | sí · (habilitación, usuario final); el fragmento es el encabezado de una lista |
| **tel-89932ff96d:00133** — «La Dirección Ejecutiva de la ARCOTEL podrá incluir en dicho anexo, condiciones específicas para el uso de una determinada banda de frecuencias, o en relación con una asignación específica de frecuencias.» | sí · (habilitación, regulador) |
| **tel-c36920a923:00130** — «Insumo e infraestructura tecnológica en desuso.- Se define el término insumo e infraestructura en desuso, a todo elemento activo o pasivo que se encuentre sin uso, inoperativo, desconectado o destruido.» | no · subtipo constitutiva (definición) |
| **tel-01a0388ea9:00173** — «ARTÍCULO 2.- Ámbito.- Esta Norma Técnica aplica a todas las personas naturales y jurídicas de derecho público o privado que brindan el servicio de radiodifusión sonora en frecuencia modulada.» | no · subtipo constitutiva (ámbito) |
| **tel-89932ff96d:00160** — «Capítulo TV Títulos habilitantes de concesión para la prestación de servicios de telecomunicaciones» | no · sin subtipo (encabezado) |

## 4. Casos límite

### 4.1 Varios destinatarios

Un fragmento puede facultar a una parte y obligar a otra: se anota **un par por cada combinación (tipo, destinatario)**, nunca dos listas independientes («{mandato, habilitación} × {operador, regulador}» no dice qué tipo corresponde a quién).

- **tel-91f029619e:00336** — «Para este cumplimiento la Dirección Ejecutiva de la ARCOTEL podrá disponer a los prestadores del Servicio Móvil Avanzado los mecanismos, condiciones operativas o demás especificaciones que considere pertinentes, las cuales deberán ser obligatoriamente implementadas por los prestadores.»
  Dos pares: (habilitación, regulador) y (mandato, operador).
- **tel-f8a31b2de6:00204** — «El empaquetamiento podrá realizarse únicamente respecto de los servicios que el prestador se encuentre facultado a brindar, de conformidad con los títulos habilitantes correspondientes; el empaquetamiento de servicios brindados por distintos prestadores, podrá realizarse previa aprobación por parte de la ARCOTEL.»
  Un par: (habilitación, operador). La aprobación de la ARCOTEL es una condición, no un segundo destinatario.

### 4.2 Potestad del regulador

«La ARCOTEL podrá…» es **habilitación con destinatario regulador**, nunca mandato (regla R6). «La ARCOTEL deberá…» es **mandato con destinatario regulador**: lo que decide es el verbo, no quién es el sujeto.

- **tel-5c145ce86d:00120** — «La ARCOTEL, en aplicación del reglamento de mercados que se emita para la aplicación de los artículos 31, 32 y 33 de la Ley Orgánica de Telecomunicaciones, podrá imponer obligaciones particulares a los prestadores declarados con poder de mercado o preponderantes.» → sí · (habilitación, regulador). Los prestadores aparecen como objeto de la potestad; no son destinatarios.

### 4.3 Disposiciones constitutivas (definiciones, ámbito, objeto, competencias)

`es_obligacion` = no, con el subtipo `constitutiva` cuando corresponda (ver los ejemplos del §3.4). Casos dudosos:
- Una **competencia enunciada** («corresponde a la ARCOTEL…») no impone ni concede una conducta concreta: **no** es obligación (subtipo constitutiva). Si el fragmento además dice «podrá…» o «deberá…» sobre una conducta, aplica el §4.2.

**Regla práctica (v2.2) para distinguir habilitación de competencia enunciada:**
- **Habilitación (sí)** = el texto **permite una acción concreta a un sujeto** («podrá requerir», «podrá suspender»).
- **Competencia enunciada (no, constitutiva)** = el texto **atribuye un ámbito general de funciones** («Corresponde a la ARCOTEL la regulación de…»).

  - **tel-89932ff96d:00577** — «Para el análisis y emisión de los informes, la Dirección Ejecutiva de la ARCOTEL, a fin de asegurar el derecho a la defensa podrá requerir al solicitante, que emita su criterio o comentarios respecto a las observaciones recibidas.» → sí · (habilitación, regulador): «podrá requerir» permite una acción concreta a la ARCOTEL.
  - **tel-2df5d0ca10:00898** — «Corresponde a la Agencia de Regulación y Control de las Telecomunicaciones iniciar de oficio o por denuncia, sustanciar y resolver el procedimiento administrativo destinado a la determinación de una infracción y, en su caso, a la imposición de las sanciones establecidas en esta Ley.» → no · subtipo constitutiva: enuncia una competencia general, sin una conducta concreta.

**Verbo sin modal.** Un verbo en futuro sin «deberá» ni «podrá» («notificará», «emitirá») **puede ser mandato según su función normativa**: si fija una actuación obligatoria de quien la realiza, es mandato; si solo describe un paso del procedimiento sin imponer nada, no.
- **tel-5803d81e0f:00114** — «Una vez finalizado el proceso de reliquidación, la ARCOTEL notificará al prestador o prestadores respecto de los cuales se haya aplicado dicho proceso, los resultados de las reliquidaciones y las disposiciones correspondientes.» → sí · (mandato, regulador): el futuro fija una actuación obligatoria de la autoridad.
- Una **disposición transitoria o plazo** («Cuarta.- La Dirección Ejecutiva dentro del término de ciento veinte días… emitirá las condiciones generales…», **tel-ad0144f947:00102**) fija un deber de la autoridad con plazo: **sí · (mandato, regulador)**.

### 4.4 Remisiones a otra norma

La remisión **no cambia el tipo**: se lee el fragmento tal como está, con su verbo y su sujeto. **Nunca se consulta la norma citada** para completar el contenido.

**Regla (aprobada, con la salvedad indicada arriba):** una remisión pura **cuenta como obligación (mandato) cuando la remisión impone un deber** («se sujetará a lo dispuesto en…», «deberá cumplir lo establecido en…»). Si **no hay sujeto expreso, el destinatario queda vacío**. *(Aclaración v2.2: una remisión que impone un deber es siempre mandato, y la norma citada no se consulta para decidir.)* Una remisión que solo informa dónde está regulada una materia, sin verbo de deber ni de facultad, no es obligación.

- **tel-89932ff96d:00213** — «En el caso de pólizas de seguro de responsabilidad civil y contra todo riesgo, el prestador de servicios de telecomunicaciones se sujetará a lo dispuesto en el presente reglamento.» → sí · (mandato, operador): hay sujeto expreso y verbo de deber.
- **tel-89932ff96d:00319** — «El pago de los derechos por el otorgamiento y tarifas por uso de frecuencias, se sujetará a lo dispuesto en el Reglamento de derechos y tarifas por uso de frecuencias vigente o la norma que lo sustituya.» → sí · (mandato, vacío): remisión pura, el sujeto es una cosa («el pago»).
- **tel-bdd2730080:07442** — «Esta utilización ha de ser conforme a la Resolución 416 (CMR-07) y no se deberá causar interferencia perjudicial a los servicios fijos.» → sí; contiene dos conductas y por tanto **dos pares**, ambos con destinatario vacío (no hay sujeto expreso): (mandato, vacío) por la remisión «ha de ser conforme a…» y (prohibición, vacío) por «no se deberá causar interferencia» (regla R7).

### 4.5 Sin destinatario expreso

Cuando el sujeto es una cosa o una construcción impersonal (regla R5 de la v1, `sujeto_implicito`), **no se infiere el destinatario**: queda vacío (§3.3). Un ministerio u otro sujeto fuera de los tres también queda vacío, con la nota en `observaciones`.

## 5. Qué hacer ante dudas

1. Decide con el **texto del fragmento**, sin buscar la norma citada y sin consultar a terceros ni usar herramientas de IA.
2. Si dos lecturas son posibles, elige la **más literal** (la que sigue el verbo y el sujeto del propio fragmento) y escribe la otra en `observaciones`.
3. Anota la duda en tu **lista de dudas** con el identificador del documento y una línea; no la comentes con otras personas del estudio (§6, criterio 11).
4. No reabras un documento ya marcado como terminado; si descubres un error, añádelo a la lista. Las únicas excepciones están en el §6, criterio 10.
5. Antes de dar un documento por terminado, comprueba que **`es_obligacion` está marcado siempre** y que, si es «sí», hay **al menos un par**. INCEpTION no lo impide (advertencia de la v1, §5); lo valida el importador. Un destinatario vacío es una decisión permitida (§3.3); un par que se olvidó no.

## 6. Criterios complementarios

Estos criterios **complementan** las secciones 1 a 5 y están **subordinados** a ellas: no cambian el esquema ni los valores, solo precisan casos frecuentes. Si alguno pareciera chocar con una regla de las secciones 1 a 5,
vale la regla de esas secciones. Los ejemplos son inventados. «sí · (tipo, destinatario)» y «no» se leen como en el §3.4.

**1. Potestades de la ARCOTEL.** La atribución expresa de una facultad (emitir, aprobar, autorizar, supervisar) es **habilitación del regulador**. Una actuación que la norma le impone como obligatoria es **mandato del regulador**.
Una mención descriptiva de competencias, sin una actuación concreta, **no** es habilitación (§4.3).
- «La ARCOTEL podrá autorizar la cesión de bandas de frecuencias.» → sí · (habilitación, regulador).
- «La ARCOTEL deberá emitir el informe técnico en diez días.» → sí · (mandato, regulador).
- «La ARCOTEL es el organismo encargado de la regulación del sector.» → no (subtipo constitutiva).

**2. Operadores.** Hay destinatario **operador** solo si el texto le atribuye una **conducta concreta** (hacer, no hacer o poder hacer algo). No presumas obligaciones por la naturaleza del servicio ni por lo que un prestador «normalmente» debe hacer.
- «Los prestadores de telefonía fija deberán publicar sus tarifas.» → sí · (mandato, operador).
- «La telefonía fija es un servicio de interés público.» → no: no atribuye ninguna conducta a nadie.

**3. Derechos de los usuarios.** «Tendrá derecho a…» es **habilitación del usuario final**. **No** crees un mandato correlativo del operador, salvo que el texto lo establezca.
- «Los abonados tendrán derecho a recibir una factura detallada.» → sí · (habilitación, usuario final). Un solo par.
- «Los abonados tendrán derecho a recibir una factura detallada, que el prestador entregará cada mes.» → dos pares: (habilitación, usuario final) y (mandato, operador), porque el texto impone la entrega.

**4. Considerandos y citas de otras normas.** **Todo** considerando o cita de otra norma, los antecedentes y las actuaciones ya ejecutadas son **motivación**: `es_obligacion` = no, **aunque reproduzcan, citen o describan un deber**. Escribe **«cita»** en `observaciones` (aclaración v2.2: sin pares y con «cita», aunque el texto diga «debe» o «deberá»).
Así, el conjunto de referencia solo recoge las obligaciones que impone la propia norma.
- «Que, el artículo 25 de la Ley establece que los prestadores deberán informar a la autoridad;» → no · observaciones: «cita».
- «Mediante oficio de 12 de marzo, la Dirección Ejecutiva remitió el informe técnico.» → no · observaciones: «cita» (actuación ya ejecutada).

**5. Prohibición con excepciones.** Anota la **prohibición**. La excepción es habilitación **solo si confiere expresamente una facultad independiente**; si es una condición de la prohibición, no crea otro par.
- «Los prestadores no podrán instalar torres en zonas protegidas, salvo autorización de la ARCOTEL.» → sí · (prohibición, operador). La autorización es una condición: un solo par.
- «Los prestadores no podrán instalar torres en zonas protegidas. La ARCOTEL podrá otorgar permisos excepcionales de hasta noventa días.» → dos pares: (prohibición, operador) y (habilitación, regulador), porque la segunda oración confiere una facultad propia.

**6. Fragmentos incompletos.** **No reconstruyas** sujetos, acciones ni condiciones que el fragmento no trae, aunque creas saber cuáles eran. Una conducta sin sujeto identificable lleva **destinatario vacío** y una nota en `observaciones`.
- «…deberá presentarse dentro de los treinta días siguientes.» → sí · (mandato, vacío); observaciones: «sujeto no identificable en el fragmento».
- **Fragmentos que anuncian un contenido que no traen** (terminan en «:» y lo que anuncian está en otro fragmento): se anotan por lo que dicen **ellos**, sin completarlos.
  - Instrucción de reforma sin el texto nuevo: «Sustituir el texto del artículo 9, por el siguiente:» → no · sin subtipo; observaciones: «reforma».
  - Introducción de una tabla o lista que solo describe: «A continuación, en la siguiente tabla se muestran los niveles de reporte:» → no · sin subtipo; observaciones: «introduce tabla».
  - Si el propio encabezado ya contiene la conducta («Los abonados tendrán derecho:»), se anota como `sí`, como en los ejemplos de la sección 4.

**7. Condiciones y plazos.** Una condición («si…», «cuando…») o un plazo **no eliminan la modalidad normativa**: el tipo lo sigue fijando el verbo.
- «Si el prestador modifica su red, deberá notificarlo en cinco días.» → sí · (mandato, operador).

**8. Otros sujetos.** Un ministerio u otra entidad distinta de los tres destinatarios lleva **destinatario vacío** y el sujeto va en `observaciones`. Una obligación sin destinatario **sigue siendo `es_obligacion` = sí**.
- «El Ministerio de Finanzas deberá transferir los recursos en el plazo fijado.» → sí · (mandato, vacío); observaciones: «Ministerio de Finanzas».

**9. Subtipos.** Solo existe **`constitutiva`**. «Descriptivo», «objeto» u otras palabras sirven para explicar tu decisión en `observaciones`, **no son etiquetas**.

**10. Reapertura de documentos.** Un documento terminado se reabre **solo** por un **error técnico** (por ejemplo, se perdió una anotación o se guardó con otro usuario) o por una **corrección que autorice la coordinadora**. Registra la incidencia (documento, fecha y motivo) en tu lista.
**Cómo se reabre (v2.2.1):** como cada anotador tiene su propia instancia, **entras como `admin` SOLO para cambiar el estado**, en **Monitoring**: **clic izquierdo sobre la celda del documento y de tu usuario** (no hay una opción con nombre). **No abras ni anotes el documento como `admin`**. Sales de `admin`, abres el documento con tu usuario, corriges solo lo indicado, lo finalizas de nuevo (candado) y **registras la incidencia en `dudas.md`**.
Es una regla de procedimiento: **no cambia las etiquetas ni los criterios**. Cambiar de criterio no es un motivo.

**11. Dudas.** Aplica la guía, **registra la duda con el nombre del documento** y **no consultes a nadie** hasta que todos hayan terminado.
Al terminar, **entrega tu lista de dudas a la coordinadora**. Las listas se revisan en la sesión de adjudicación y, si alguna cambia una regla, el cambio se registra en una versión posterior de la guía **para las etapas siguientes**; **lo ya anotado, en el piloto y en esta etapa, no se corrige hacia atrás**.
