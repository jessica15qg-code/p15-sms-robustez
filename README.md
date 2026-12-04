# P15 · Robustez de clasificadores de SMS ante variaciones lingüísticas

Proyecto final de Procesamiento de Lenguaje Natural · Licenciatura en Ciencia de Datos · UPIIT–IPN, 2026
Docente: Ricardo Ramos Aguilar

| Integrante | Rol principal |
|---|---|
| Jessica Quiroz García | Implementación: datos, particiones, modelos, experimentación y repositorio |
| Saúl Gael Espinosa Tlatelpa | Verificación de reproducibilidad: ejecución independiente de `run_all` y revisión de resultados |
| Jimena Rosete Flores | Revisión de documentación: ficha de datos, README, bitácora de IA y redacción del artículo |

Todos los integrantes deben conocer el proyecto completo (R1). Las aportaciones de cada integrante se registran en el historial de commits y en `docs/bitacora_IA.md`.

**Pregunta.** ¿Qué efecto tienen la representación (léxica de palabras, léxica de caracteres o contextual) y el entrenamiento aumentado sobre la caída de recall de spam y el cambio de FPR cuando los mensajes de prueba presentan variaciones textuales controladas?

## Estado

| Hito | Contenido | Estado |
|---|---|---|
| H1 | Ficha del problema y verificación del corpus (`notebooks/H1_Verificacion.ipynb`) | Entregado |
| H2 | Protocolo | Entregado |
| H3 | Datos preparados, ficha de datos, particiones congeladas y baseline evaluado en validación | Entregado |
| H4 | Variaciones V1–V4, M1 (TF-IDF caracteres + SVM), M2 (DistilBERT), aumento, tabla principal y pruebas en validación | Entregado |
| **H5** | **Evaluación única en prueba, análisis de 56 errores, artículo LNCS, demostración (tag v1.0)** | **Entrega final** |

## Reproducir

**Google Colab con GPU**: `notebooks/H4_Colab_GPU.ipynb` (validación, 45–75 min) y `notebooks/Final_Prueba_Colab_GPU.ipynb` (evaluación final en prueba, ~20–40 min). **Demostración en vivo:** `notebooks/Demo_en_vivo.ipynb`.

**Local, CPU** (Python 3.11 o superior, ~30 s):

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py                    # H3 + H4 + final (~2 min); M2 y V4 se leen de las salidas en caché
python run_all.py --zip RUTA.zip     # alternativa sin red, con el .zip de UCI ya descargado
python run_all.py --etapa h4 --generar-v4 --entrenar-m2   # regenera V4 y reentrena DistilBERT en validación (GPU)
python run_all.py --etapa final --entrenar-m2            # evaluación final en prueba reentrenando DistilBERT (GPU)
python -m src.demo "mensaje nuevo"                       # demostración: clasifica un SMS y sus variaciones
```

`run_all.py` ejecuta, en orden:

1. **H3.** `src/datos.py` (descarga, verificación, deduplicación, anonimización y familias), `src/particiones.py` (70/15/15 estratificada y agrupada por familia) y `src/baseline.py` (M0).
2. **H4.** `src/variaciones.py` (V1–V3 y su versión de intensidad alta), `src/parafrasis.py` (V4 con LLM; opcional), `src/experimentos.py` (M0, M1 y M2 sin/con aumento; tabla principal; pruebas de hipótesis) y `src/kappa.py` (acuerdo de la revisión manual de V4).
3. **Final.** `src/final.py` (evaluación única en prueba con la configuración congelada), `src/errores.py` (resumen del análisis manual de errores en `docs/analisis_errores.csv`), `src/figuras.py` y `src/tablas_articulo.py` (figura y tablas del artículo, generadas desde `results/final/`).

M0 y M1 son deterministas. DistilBERT y la paráfrasis con LLM se ejecutan en GPU; sus salidas (predicciones por mensaje y paráfrasis) se versionan en `results/h4/predicciones/` y `data/variaciones/`, de modo que todas las tablas y pruebas se regeneran en CPU sin reentrenar.

## Estructura

```
configs/            datos.yaml · baseline.yaml (M0) · variaciones.yaml (V1–V4) · experimentos.yaml (M1, M2, aumento, estadística)
data/README.md      ficha de datos: obtención, licencia, tamaño, distribución, datos personales y variaciones
data/processed/     sms_particionado.csv (corpus anonimizado con su partición) · resumen_datos.json
data/variaciones/   variaciones_v1_v3.csv · V4_parafrasis.csv · revision_V4_revisor_A_Saul.csv / _B_Jimena.csv (revisión manual, κ)
src/                datos · particiones · baseline · variaciones · parafrasis · modelos · experimentos · evaluacion · kappa · final · errores · figuras · tablas_articulo · demo · utils
notebooks/          H1_Verificacion · H3_Reproducir_en_Colab · H4_Colab_GPU (ejecutado) · Final_Prueba_Colab_GPU · Demo_en_vivo
results/            H3: baseline_*.json/csv · H4: results/h4/ (validación) · final: results/final/ (prueba, errores)
docs/               bitacora_IA.md · analisis_errores.csv (56 errores revisados)
articulo/           artículo LNCS (main.tex, referencias.bib, tablas_resultados.tex, figuras/)
run_all.py          pipeline completo con un comando
```

## Diseño experimental del H4

| Sistema | Representación | Clasificador | Selección en validación |
|---|---|---|---|
| M0 (baseline) | TF-IDF de palabras 1–2 | Regresión logística, `class_weight=balanced` | C = 1.0 (H3) |
| M1 | TF-IDF de caracteres 3–5 (`char_wb`) | SVM lineal, `class_weight=balanced` | C ∈ {0.1, 1, 10} por F1 macro |
| M2 | DistilBERT base uncased | Ajuste fino, 3 épocas, lote 16, long. 128 | lr ∈ {2e-5, 3e-5} (semilla 42); semillas 42, 123 y 2026 |

- **Variaciones** (solo sobre texto anonimizado; los marcadores no se tocan): V1 ortográfica, V2 ofuscación, V3 sinónimos de WordNet, V4 paráfrasis con Qwen2.5-1.5B-Instruct con control de calidad (similitud ≥ 0.70, sin enlaces ni dígitos nuevos). Extensión exploratoria: V1a–V3a con intensidad alta (40–60% de las palabras), solo para evaluar.
- **Aumento (+A)**: a una proporción p de train se agrega una copia variada. Esquema «dejar una fuera»: el modelo que se evalúa en Vk se aumenta solo con las demás familias de V1–V3; V4 nunca se usa para aumentar. p ∈ {25%, 50%} se elige en validación para M0 y M1 (menor caída media sin subir el FPR más de 1 pp); M2 usa la p de M1 por costo de cómputo (desviación documentada).
- **Métricas**: caída de recall de spam = recall(original) − recall(variado) y ΔFPR sobre los mismos mensajes, con IC 95% por bootstrap de familias; las semillas de M2 se promedian dentro de cada réplica.
- **Pruebas**: permutación pareada unilateral (10,000) con corrección de Holm sobre V1–V4. H1: caída(M2) < caída(M0). H2: caída(con A) < caída(sin A) y FPR variado +≤1 pp. En M2 se reporta el mayor p entre semillas.

## Resultados H3

**Datos** (detalle en [`data/README.md`](data/README.md)): se leyeron 5,574 mensajes, igual al tamaño documentado. Se eliminaron 403 duplicados exactos y quedan **5,171 mensajes**: 4,518 ham y 653 spam (12.63%), agrupados en 5,137 familias, sin textos con etiqueta en conflicto.

| Partición | Mensajes | ham | spam | % spam | Familias |
|---|---:|---:|---:|---:|---:|
| train | 3,621 (70%) | 3,164 | 457 | 12.62 | 3,595 |
| val | 775 (15%) | 677 | 98 | 12.65 | 772 |
| test | 775 (15%) | 677 | 98 | 12.65 | 770 |

Ninguna familia ni ningún texto aparecen en más de una partición; el código lo verifica con un `assert`.

**Baseline M0 en validación**: TF-IDF de palabras (1–2 gramos, *sublinear tf*) + regresión logística (liblinear, `class_weight="balanced"`), con C elegido en validación por F1 macro y umbral 0.5.

| Métrica (val, n = 775) | Valor | IC 95% bootstrap por familia |
|---|---:|---|
| Recall spam | 0.918 | [0.859, 0.970] |
| FPR | 0.003 | [0.000, 0.007] |
| F1 macro | 0.970 | [0.949, 0.988] |
| Precisión spam | 0.978 | |
| PR-AUC spam | 0.972 | |

Matriz de confusión: TN 675, FP 2, FN 8, TP 90. El C elegido es 1.0; C = 10 empata en F1 macro y se conserva el primero de la rejilla, el más regularizado (ver `results/baseline_rejilla_C.csv`). **El conjunto de prueba no se ha usado**: se evaluará una sola vez con la configuración congelada.

## Resultados H4 (validación)

Tabla completa e intervalos en [`results/h4/tabla_principal.md`](results/h4/tabla_principal.md), regenerada por `run_all.py`. Configuración elegida en validación: M1 con C = 0.1; M2 con lr = 2e-5 (empate en F1 macro con 3e-5, se conserva el menor); aumento p = 25% para M0 y M1 (en M1, empate exacto con 50%), y M2 usa p = 25%.

| Sistema (sin aumento) | Recall spam | Precisión spam | FPR | F1 macro |
|---|---:|---:|---:|---:|
| M0 TF-IDF palabras + RL | 91.8 | 97.8 | 0.3 | 97.0 |
| M1 TF-IDF caracteres + SVM | 90.8 | 100.0 | 0.0 | 97.3 |
| M2 DistilBERT (3 semillas) | 95.9 | 100.0 | 0.0 | 98.8 |

Hallazgos preliminares en validación (el conjunto de prueba no se ha usado):

- Con la intensidad del protocolo (10–20% de las palabras), ninguna variación reduce el recall en más de 2 pp, y no se rechaza H0 para H1 ni para H2 (p de Holm = 1.0).
- Con intensidad alta (exploratorio), M2 pierde más recall que los modelos léxicos ante errores ortográficos y ofuscación: 6.1 y 6.8 pp, frente a 2.0–4.1 pp.
- La paráfrasis con LLM (V4) eleva el FPR de M2 sobre ham parafraseado: +3.2 pp sin aumento y +5.5 pp con aumento.
- V4 aceptó 411 de 1,550 paráfrasis (26.5%; en validación, 218 pares: 49 spam y 169 ham). Por eso sus intervalos son amplios.

## Decisiones de preprocesamiento

- **Deduplicación**: se eliminan los pares (etiqueta, texto) repetidos y se conserva la primera aparición, para cumplir E4.
- **Familias**: los textos idénticos tras pasar a minúsculas, reemplazar dígitos por 0 y colapsar espacios forman una familia. La partición agrupa por familia, de modo que las variantes con distinto número o premio no se filtran entre particiones.
- **Anonimización**: URLs, correos y secuencias numéricas de 6 o más caracteres se sustituyen por `[URL]`, `[EMAIL]` y `[NUM]`. Los modelos se entrenan con el texto anonimizado, y las variaciones V1–V4 conservan esos marcadores.
- La métrica principal no es la exactitud, por el desbalance de clases (12.6% spam).

## Datos y licencia

SMS Spam Collection (Almeida y Gómez Hidalgo, 2011), UCI Machine Learning Repository, [doi:10.24432/C5CC84](https://doi.org/10.24432/C5CC84), licencia CC BY 4.0. El corpus procesado se redistribuye anonimizado y con atribución, como permite la licencia.

## Uso de IA

Registrado en [`docs/bitacora_IA.md`](docs/bitacora_IA.md).

## Resultados finales (prueba, evaluación única)

| Sistema (sin aumento) | Recall spam | Precisión | FPR | F1 macro [IC 95%] |
|---|---:|---:|---:|---|
| M0 TF-IDF palabras + RL | 91.8 | 95.7 | 0.6 | 96.4 [94.3, 98.3] |
| M1 TF-IDF caracteres + SVM | 91.8 | 97.8 | 0.3 | 97.0 [95.0, 98.6] |
| M2 DistilBERT (3 semillas) | 94.2 | 97.6 | 0.3 | 97.6 ± 0.6 [95.8, 99.1] |

- Con la intensidad del protocolo (V1–V4), ningún sistema pierde más de 3.1 pp de recall y ningún intervalo excluye el 0: **no se confirman H1 ni H2** (p de Holm ≥ 0.75).
- Con intensidad alta (exploratorio), **DistilBERT es el más frágil** ante la ofuscación y los errores de caracteres: 7.1 pp en V2a y 5.4 pp en V1a, frente a 3.1–4.1 pp de M0 y M1.
- Las paráfrasis con LLM (V4) elevan el FPR sobre ham de M0 (+2.0 pp) y de M2 (+1.1 pp; +3.8 pp con aumento). La revisión manual de 50 paráfrasis dio κ = 0.61.
- Análisis de errores: 56 errores revisados en 8 categorías ([`results/final/errores_taxonomia.md`](results/final/errores_taxonomia.md)). La más frecuente es «variación que rompe palabras gancho» (20 casos, 13 de DistilBERT).

Detalle completo en [`results/final/tabla_prueba.md`](results/final/tabla_prueba.md) y en el artículo (`articulo/`).
