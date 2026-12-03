# Ficha de datos · SMS Spam Collection (P15)

## Fuente y licencia

| Campo | Valor |
|---|---|
| Nombre | SMS Spam Collection |
| Autores | Tiago A. Almeida y José María Gómez Hidalgo (2011) |
| Repositorio | UCI Machine Learning Repository |
| DOI | [10.24432/C5CC84](https://doi.org/10.24432/C5CC84) |
| URL de descarga | https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip |
| Licencia | CC BY 4.0: permite el uso académico y la redistribución con atribución |
| Idioma | Inglés |
| Tarea | Clasificación binaria de SMS: `ham` (legítimo) o `spam` |

**Cita:** Almeida, T.A., Gómez Hidalgo, J.M.: SMS Spam Collection. UCI Machine Learning Repository (2011). https://doi.org/10.24432/C5CC84

## Obtención

`python run_all.py` (o `python -m src.datos`) descarga el `.zip` oficial en `data/raw/`, que no se versiona. Luego extrae `SMSSpamCollection`, registra su SHA256 en `data/processed/resumen_datos.json` y compara el número de registros con el tamaño documentado.

- SHA256 de `SMSSpamCollection`: `7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d`
- El formato es una línea por mensaje: `etiqueta<TAB>texto`. El lector une al mensaje anterior cualquier línea sin etiqueta; en esta versión no hay ninguna.

## Tamaño y distribución

| | Mensajes | ham | spam | % spam |
|---|---:|---:|---:|---:|
| Archivo original | 5,574 | 4,827 | 747 | 13.40 |
| Tras eliminar 403 duplicados exactos | **5,171** | **4,518** | **653** | **12.63** |

- Textos con etiquetas en conflicto (mismo texto, distinta etiqueta): 0.
- Familias de mensaje: 5,137.
- Longitud en caracteres: ham con media 70.9 y mediana 53 (máximo 910); spam con media 137.7 y mediana 148 (máximo 223).
- **Desbalance:** el spam es el 12.6% de los mensajes, por eso se reportan recall de spam, FPR y F1 macro, y no la exactitud como métrica principal.

## Anotación

Las etiquetas son las originales del corpus (ham/spam), asignadas por sus autores. En el H3 no se re-anota nada, así que el acuerdo κ no aplica todavía. La etiqueta `spam` no equivale a phishing (*smishing*): incluye promociones, concursos y servicios de tarificación adicional.

## Preprocesamiento (`src/datos.py`)

1. Lectura y unión de líneas irregulares.
2. **Deduplicación** de pares (etiqueta, texto) exactos, conservando la primera aparición. Se eliminaron 403.
3. **Familia**: texto original en minúsculas, dígitos → `0` y espacios colapsados. Así, «You have 1 new message. Please call 08718738034.» y «… call 08712400200.» quedan en la misma familia.
4. **Anonimización** con expresiones regulares: URLs → `[URL]` (91 mensajes), correos → `[EMAIL]` (7) y secuencias numéricas de 6 o más caracteres, como teléfonos → `[NUM]` (405).

## Tratamiento de datos personales

El corpus es público, pero contiene teléfonos, enlaces y nombres de pila de personas privadas. Se aplican estas medidas:

- Teléfonos, URLs y correos se sustituyen por marcadores antes de modelar y de publicar. El CSV procesado solo contiene el texto anonimizado.
- Los nombres de pila no se eliminan automáticamente, porque son parte del lenguaje natural de los mensajes. Cualquier ejemplo que se cite en el artículo o en la presentación se revisa a mano para quitar nombres.
- No se abren ni se resuelven los enlaces de los mensajes.
- Los códigos cortos de 5 dígitos o menos, como los números de servicios de SMS premium, se conservan: no identifican a personas y son una señal propia del spam.

## Particiones (`src/particiones.py`)

La partición es 70/15/15 con `StratifiedGroupKFold` (20 bloques: 14 para train, 3 para val y 3 para test), **estratificada por clase y agrupada por familia**, con semilla 42.

| Partición | Mensajes | ham | spam | % spam | Familias |
|---|---:|---:|---:|---:|---:|
| train | 3,621 | 3,164 | 457 | 12.62 | 3,595 |
| val | 775 | 677 | 98 | 12.65 | 772 |
| test | 775 | 677 | 98 | 12.65 | 770 |

- Se verifica con `assert`: 0 familias compartidas, 0 textos compartidos y 0 duplicados.
- La huella SHA256 de la asignación id→partición es `3d86042ab6bfcea96fc939f9476c7d545010cd4528b6c3913a3f14fe8a497f3b`. Si cambia, las particiones dejaron de estar congeladas.
- El conjunto de prueba se usa una sola vez, al final del proyecto.

## Archivos

`data/processed/sms_particionado.csv` (UTF-8) tiene estas columnas:

| Columna | Descripción |
|---|---|
| `id` | Posición del mensaje en el archivo original (0-based) |
| `etiqueta` | `ham` o `spam` |
| `y` | 1 = spam, 0 = ham |
| `particion` | `train`, `val` o `test` |
| `familia` | Clave de familia, usada para agrupar y para el bootstrap |
| `texto` | Mensaje anonimizado; entrada de los modelos |

`data/processed/resumen_datos.json` guarda todos los conteos anteriores, las huellas SHA256 y la verificación de las particiones.

## Variaciones controladas (H4)

Generadas por `src/variaciones.py` y `src/parafrasis.py` a partir del texto anonimizado; los marcadores `[URL]`, `[EMAIL]` y `[NUM]` nunca se modifican. Cada mensaje usa un generador aleatorio derivado de (semilla 42, variación, id), así que el resultado no depende del orden.

| Archivo | Contenido |
|---|---|
| `data/variaciones/variaciones_v1_v3.csv` | V1, V2, V3 para train, val y test; V1a, V2a, V3a (intensidad alta) para val y test. Columnas: `id`, `particion`, `variacion`, `texto_variado`, `cambiado`, `valido` |
| `data/variaciones/V4_parafrasis.csv` | Paráfrasis con Qwen2.5-1.5B-Instruct (val y test) con `valido`, `motivo_rechazo` y `similitud` |
| `data/variaciones/revision_V4_revisor_A_Saul.csv`, `..._B_Jimena.csv` | Los mismos 50 pares válidos, uno por revisor, para la revisión manual independiente (κ de Cohen) |

Las paráfrasis se derivan exclusivamente de mensajes públicos del corpus y no agregan enlaces, números, marcas ni instrucciones nuevas: no son mensajes fraudulentos utilizables. Se usan solo para evaluar la robustez de los filtros.

## Limitaciones

- Corpus de 2011, principalmente de Reino Unido y Singapur, solo en inglés: no representa el spam actual ni otros idiomas.
- Las etiquetas ham/spam no distinguen el phishing, así que no se atribuye intención de fraude a la clase positiva.
- Es posible que los modelos preentrenados (DistilBERT) hayan visto este corpus público durante su preentrenamiento.
- V3 sustituye sinónimos de WordNet sin desambiguar el sentido, por lo que algunas sustituciones alteran la gramática o el matiz; V4 depende de un LLM cuyas salidas se filtran, pero no se revisan todas a mano.
