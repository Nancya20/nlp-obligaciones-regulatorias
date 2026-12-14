# Obligaciones regulatorias en la normativa ecuatoriana de telecomunicaciones con PLN

Código, configuraciones e instrucciones de reproducción del trabajo de titulación de la Maestría en Ciencia de Datos (Universidad San Francisco de Quito, 2026):
**«Extracción automática y clasificación de obligaciones regulatorias del sector telecomunicaciones ecuatoriano mediante técnicas de Procesamiento de Lenguaje Natural»**.

- **Autora:** Nancy Altamirano.
- **Director:** E. A. Ñauñay Cantos.
- **Programa:** Maestría en Ciencia de Datos, Colegio de Posgrados, USFQ.

## Qué es

El proyecto identifica y clasifica obligaciones regulatorias (si un fragmento impone una obligación, de qué tipo y a quién) en normativa ecuatoriana de telecomunicaciones. Segmenta los documentos normativos en fragmentos y compara diez sistemas sobre la misma tarea y el mismo conjunto de referencia humano:

- un sistema basado en reglas (B1, marcadores deónticos);
- TF-IDF con SVM (B2);
- codificadores preentrenados en español con ajuste fino (BETO y RoBERTalex);
- modelos de lenguaje grandes (GPT-5.5 y Claude Opus 5) en tres modalidades: zero-shot, few-shot y recuperación aumentada (RAG).

La evaluación sigue un protocolo registrado antes de abrir el conjunto de prueba, que se abre una sola vez. La comparación usa intervalos de confianza por documento y la prueba exacta de McNemar con la corrección de Holm; el plan está en `docs/decisiones/plan_analisis_estadistico.md`.

## Instalación

Se usó **Python 3.11.14** (las versiones fijas de `requirements.txt` exigen Python 3.11 o superior).

```bash
python -m venv .venv
.venv/Scripts/activate        # en Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Para los codificadores (inferencia o ajuste fino) se necesita además PyTorch. Las versiones del estudio están fijadas en `requirements_gpu.txt`: PyTorch 2.10.0+cu130, Transformers 5.14.1, scikit-learn 1.8.0 y NumPy 2.4.2.

```bash
pip install -r requirements_gpu.txt      # índice de PyTorch para CUDA 13.0
```

Las claves de API solo se necesitan para repetir las llamadas a los modelos de lenguaje. Se leen de un archivo `.env` local que no se distribuye; `.env.example` lista solo los **nombres** de las variables, sin valores:

| Variable | Para qué |
|---|---|
| `OPENAI_API_KEY` | GPT-5.5 (zero-shot, few-shot y RAG) |
| `ANTHROPIC_API_KEY` | Claude Opus 5 (zero-shot, few-shot y RAG) |

**Costo aproximado de las llamadas:** unos USD 8,60 por una corrida de 134 fragmentos con los modelos de lenguaje. `--dry-run` usa respuestas simuladas, sin red ni costo.

## Datos

- **Corpus.** Es normativa pública de ARCOTEL y del Registro Oficial. No se redistribuye: se descarga de las fuentes oficiales con `python -m src.scraping.arcotel` y `python -m src.scraping.registro_oficial listar` (la descarga respeta `robots.txt` y es reanudable).
- **Inventario de documentos.** `inventario/inventario_documentos_publicos.csv` lista, para cada documento del corpus que tiene URL oficial pública (sitio de ARCOTEL o Registro Oficial), su identificador, la fuente, la URL, la fecha y el SHA-256 del PDF; sirve para descargar los documentos y comprobar con la huella que son los mismos. Se genera con `tools/generar_inventario_publico.py` y no incluye documentos de origen local ni sin URL pública.
- **Conjunto de referencia (gold) y conjunto de prueba.** El texto de los fragmentos y las etiquetas de los anotadores **no se distribuyen**: el conjunto de prueba se abre una sola vez por protocolo y las etiquetas pertenecen a las personas que anotaron. Para verificación académica pueden solicitarse abriendo un *issue* en este repositorio. Lo que sí es reproducible desde las fuentes públicas es el corpus y la selección de fragmentos (semilla y parámetros en `config.yaml`); las etiquetas humanas no se reconstruyen.
- Las pruebas de `tests/` usan datos sintéticos y corren sin ningún dato.

## Orden de ejecución

Sigue los bloques de la Figura 1 del artículo. Cada paso se ejecuta desde la raíz del repositorio; los pasos que necesitan datos no distribuidos están marcados.

| Paso | Bloque de la Figura 1 | Comando |
|---|---|---|
| 1 | Corpus y preprocesamiento | `python -m src.scraping.arcotel`, `python -m src.corpus.ocr`, `python -m src.run_fase1` |
| 2 | Conjunto de referencia | `python -m src.sampling.muestreo_test --version v0 --objetivo N --congelar` y `python -m src.annotation.exportar_documentos_inception` (anotación en INCEpTION), `python -m src.analysis.integracion_gold`, `python -m src.analysis.adjudicacion_experta` |
| 3 | Control de fuga | `python -m src.analysis.duplicados_entre_particiones` y `python -m src.analysis.subconjunto_anticontaminacion` (deduplicación con MinHash en `src/dedup/casi_duplicados.py`) |
| 4a | Sistemas B1 y B2 | `python -m src.train.ejecutar_baseline` |
| 4b | Codificadores (BETO, RoBERTalex) | ajuste fino en GPU y luego `python -m src.evaluacion.inferir_encoders --modelos-dir M --val V --corridas C --salida S` |
| 4c | Modelos de lenguaje (zero-shot, few-shot, RAG) | `python -m src.banco.cli correr --modelo gpt-5.5 --brazo Z --dry-run` (sin costo, con respuestas simuladas); la corrida real usa `--brazo Z`, `F` o `R` con claves propias |
| 5 | Evaluación y contrastes | `python -m src.evaluacion.seleccion_validation`, `python -m src.evaluacion.evaluacion_final --real --generar-predicciones` (abre el conjunto de prueba una sola vez), `python -m src.evaluacion.sensibilidad_contrastes`, `python -m src.evaluacion.cierre_pendientes`, `python -m src.evaluacion.completo_descriptivo`, `python -m src.evaluacion.evaluables_130` |
| 6 | Tablas del artículo | `python paper/generar_tablas_finales.py` y `python paper/generar_valores_resultados.py` (ver «Tablas y figuras») |

Cada módulo documenta sus argumentos al inicio del archivo y con `--help`. Los pasos 1 a 5 que leen el gold o el conjunto de prueba pasan por un guardián (`src/guard.py`) que registra cada acceso.

## Reproducibilidad

El script `src/evaluacion/verificar_reproducibilidad.py` recalcula, desde las predicciones guardadas y el gold congelado, los F1 con sus intervalos, las matrices de confusión y los diez contrastes con la corrección de Holm, y los compara con los valores publicados. En el artículo se comparan **4 109 valores** y la diferencia es cero.

```bash
python -m src.evaluacion.verificar_reproducibilidad \
  --gold-final GOLD --predicciones CARPETA_PREDICCIONES \
  --resultados resultados_finales.json --matrices matrices_de_confusion.json \
  --salida DIR_SALIDA --n-boot 2000 --semilla 42
```

Usa las mismas funciones de la evaluación, la misma selección de mejores sistemas y las mismas réplicas y semilla (2000 réplicas, semilla 42). Por pantalla solo imprime conteos.

**La verificación de 4 109 valores con 0 diferencias se hizo con el gold reservado, que no se redistribuye**: con los datos de este repositorio no se puede repetir esa verificación, solo las pruebas de `tests/` (datos sintéticos).

**Qué no es reproducible exactamente.** Las salidas de los modelos cerrados (GPT-5.5 y Claude Opus 5) pueden cambiar con la versión del modelo, aunque se fija el *snapshot* y cada predicción registra el modelo exacto devuelto. Los entrenamientos en GPU pueden variar en los últimos decimales con el hardware y los controladores.

## Configuraciones e hiperparámetros

| Qué | Dónde |
|---|---|
| Semilla y parámetros del corpus y las particiones | `config.yaml` |
| Modelos de lenguaje: prompts, bloques, ejemplos few-shot, recuperación (RAG) y parámetros por modelo | `configs/banco/v1/` (`sistema.md`, `plantilla_usuario.md`, `bloques.yaml`, `ejemplos_fewshot.json`, `rag.yaml`, `parametros.yaml`; `MANIFEST.json` guarda el hash de cada archivo) |
| Hiperparámetros fijos y optimizados de los sistemas | Tabla de configuración del artículo |
| Dependencias con versión fija | `requirements.txt` y `requirements_gpu.txt` |

## Tablas y figuras

| Producto del artículo | Se genera con |
|---|---|
| Tablas de resultados | `paper/generar_tablas_finales.py` (a partir de los JSON de resultados de la evaluación; ver la nota de abajo) |
| Valores citados en el texto | `paper/generar_valores_resultados.py` |
| Figuras | `paper/generar_figuras.py` |

El artículo es el trabajo de titulación de maestría presentado en la USFQ (2026); su fuente no forma parte de este repositorio.

**Nota sobre las tablas.** `generar_tablas_finales.py` necesita, entre sus entradas, `analisis_tutor.json` (opción `--bloque-a`) y otros JSON de resultados que **no están en el repositorio**, porque se derivan del conjunto de referencia y de las predicciones guardadas, que no se distribuyen. Por eso las tablas del artículo no se regeneran desde cero con este código; su exactitud se verificó con el recálculo de los 4 109 valores descrito en «Reproducibilidad».

## OCR (Tesseract)

El OCR de las páginas escaneadas usa Tesseract con el idioma español (`spa.traineddata`, de `tessdata_best`). `config.yaml` espera el ejecutable `tesseract` en el `PATH`; si está en otra ruta, defínela en la variable de entorno `TESSERACT_CMD`. Sin Tesseract, las pruebas de OCR se omiten.

## Pruebas

```bash
python -m pytest tests -q
```

En un entorno limpio (Python 3.11.14 y `requirements.txt`) la suite publicada se ejecuta sin red, sin claves y sin llamadas a ninguna API: usa datos sintéticos y clientes simulados. No necesita el corpus, el conjunto de referencia (gold) ni el conjunto de prueba. Resultado en un entorno limpio (solo `requirements.txt`): 672 pruebas aprobadas, 0 fallos, 0 errores de recolección y 5 omitidas por su propia condición: tres necesitan PyTorch (se instala con `requirements_gpu.txt`), una necesita Tesseract con el idioma español y una requiere la caché de extracción local (`data/interim`).

Las pruebas que dependen de datos que no se distribuyen (gold, conjunto de prueba, corpus local, entregas de anotadores) o de herramientas internas que tampoco se publican **no forman parte de este repositorio**: siguen existiendo en el repositorio de trabajo. Los archivos omitidos, por motivo:

- **27 archivos de prueba: requiere datos reservados (gold, prueba o corpus local) o documentos internos que no se distribuyen.** `test_acuerdo_gold.py`, `test_acuerdo_gold_contrastes.py`, `test_adjudicacion_por_anotacion.py`, `test_analisis_post_eval.py`, `test_contenedor_postcorte.py`, `test_dedup_postcorte_con_test.py`, `test_diagnostico_export.py`, `test_doc_ollama_ruta.py`, `test_ediciones_ro.py`, `test_esquema_aprobado.py`, `test_evaluacion_spans_integrada.py`, `test_gold_post_corte.py`, `test_integracion_gold.py`, `test_lectura_parquet_estatica.py`, `test_lista_verificacion_pruebas_llm.py`, `test_oe5.py`, `test_orden_codigo.py`, `test_paper_usfq_criterios.py`, `test_paper_usfq_portada.py`, `test_recoleccion_semanal.py`, `test_respaldo_pares_gold.py`, `test_rondas.py`, `test_segmentacion_arnes.py`, `test_sensibilidad_contrastes.py`, `test_sensibilidad_eval_final.py`, `test_tesis_tablas_del_paper.py`, `test_textos_del_gold.py`.
- **15 archivos de prueba: prueba de una herramienta o módulo interno que no se distribuye.** `test_app.py`, `test_bitacora.py`, `test_conteo_considerandos.py`, `test_cv_por_documento.py`, `test_ensayo_recepcion_piloto.py`, `test_generar_datos_vm.py`, `test_importar_inception_xmi.py`, `test_manifiesto_gpu.py`, `test_postcorte_en_puerta3.py`, `test_predicciones_final.py`, `test_registrar_suite.py`, `test_resumir_corridas_vm.py`, `test_segmentacion_informe.py`, `test_sensibilidad_unanimes.py`, `test_verificar_regla_ab.py`.
- **6 archivos de prueba: requiere la fuente del artículo (`paper_usfq/`), que no se distribuye.** `test_comparar_tablas.py`, `test_etiquetas_impresion.py`, `test_overleaf_condiciones.py`, `test_redondeo_unico.py`, `test_revision_independiente_paper.py`, `test_variante_sin_restauracion.py`.

## Estructura del repositorio

| Carpeta | Contenido |
|---|---|
| `src/` | Pipeline: corpus y segmentación, muestreo, líneas base, evaluación y métricas, banco de experimentos con modelos de lenguaje, análisis. |
| `tests/` | Pruebas automáticas con datos sintéticos (`pytest`). |
| `tools/` | Herramientas de apoyo reproducibles sin datos privados. |
| `configs/` | Configuración del banco de experimentos (prompts, parámetros, RAG), sin claves. |
| `docs/` | Guía de anotación vigente y plan de análisis estadístico. |

## Qué no se incluye y por qué

- **Corpus y fragmentos de texto:** se descargan de las fuentes oficiales.
- **Gold, anotaciones y entregas de los anotadores:** por confidencialidad de las personas que anotaron.
- **Textos del conjunto de prueba y predicciones:** el protocolo prevé una sola apertura del test.
- **Modelos entrenados y *checkpoints*:** son derivados de los datos y pesan demasiado.
- **Claves, credenciales y archivos de entorno.**
- **Historial de git:** esta copia empieza en un único commit.

## Cómo citar

```bibtex
@mastersthesis{altamirano2026obligaciones,
  author  = {Altamirano, Nancy},
  title   = {Extracción automática y clasificación de obligaciones regulatorias del sector telecomunicaciones ecuatoriano mediante técnicas de Procesamiento de Lenguaje Natural},
  school  = {Universidad San Francisco de Quito},
  type    = {Tesis de Maestría en Ciencia de Datos},
  year    = {2026},
  url     = {https://github.com/Nancya20/nlp-obligaciones-regulatorias}
}
```

## Licencia

El **código** se distribuye bajo licencia MIT (ver `LICENSE`). Los **datos NO se distribuyen** ni están cubiertos por esta licencia: ni el corpus, ni el gold, ni las anotaciones, ni los textos de prueba.
