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
| **H3** | **Datos preparados, ficha de datos, particiones congeladas y baseline evaluado en validación** | **Este repositorio** |
| H4 | Variaciones V1–V4, M1 (TF-IDF caracteres + SVM), M2 (DistilBERT), aumento y pruebas estadísticas | En desarrollo |

## Reproducir

**Google Colab** (recomendado): abrir `notebooks/H3_Reproducir_en_Colab.ipynb` y ejecutar todas las celdas.

**Local** (Python 3.11 o superior):

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py                    # descarga el corpus desde UCI y ejecuta todo (~30 s en CPU)
python run_all.py --zip RUTA.zip     # alternativa sin red, con el .zip de UCI ya descargado
```

`run_all.py` ejecuta, en orden:

1. `src/datos.py`: descarga y verificación (SHA256 y tamaño documentado), deduplicación, anonimización y familias.
2. `src/particiones.py`: partición 70/15/15 estratificada y agrupada por familia, con semilla 42, y verificación de que no hay fuga.
3. `src/baseline.py`: baseline M0 con selección de C en validación, métricas e IC 95% por bootstrap.

Todo es determinista: dos ejecuciones producen archivos idénticos, salvo las marcas de tiempo de `results/entorno.json` y de `results/baseline_validacion.json`.

## Estructura

```
configs/            datos.yaml (fuente, limpieza, partición) · baseline.yaml (M0)
data/README.md      ficha de datos: obtención, licencia, tamaño, distribución y tratamiento de datos personales
data/processed/     sms_particionado.csv (corpus anonimizado con su partición) · resumen_datos.json
src/                datos.py · particiones.py · evaluacion.py · baseline.py · utils.py
notebooks/          H1_Verificacion.ipynb · H3_Reproducir_en_Colab.ipynb
results/            baseline_validacion.json · baseline_rejilla_C.csv · baseline_predicciones_validacion.csv · entorno.json
docs/               bitacora_IA.md
run_all.py          pipeline completo con un comando
```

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

## Decisiones de preprocesamiento

- **Deduplicación**: se eliminan los pares (etiqueta, texto) repetidos y se conserva la primera aparición, para cumplir E4.
- **Familias**: los textos idénticos tras pasar a minúsculas, reemplazar dígitos por 0 y colapsar espacios forman una familia. La partición agrupa por familia, de modo que las variantes con distinto número o premio no se filtran entre particiones.
- **Anonimización**: URLs, correos y secuencias numéricas de 6 o más caracteres se sustituyen por `[URL]`, `[EMAIL]` y `[NUM]`. Los modelos se entrenan con el texto anonimizado, y las variaciones V1–V4 conservan esos marcadores.
- La métrica principal no es la exactitud, por el desbalance de clases (12.6% spam).

## Datos y licencia

SMS Spam Collection (Almeida y Gómez Hidalgo, 2011), UCI Machine Learning Repository, [doi:10.24432/C5CC84](https://doi.org/10.24432/C5CC84), licencia CC BY 4.0. El corpus procesado se redistribuye anonimizado y con atribución, como permite la licencia.

## Uso de IA

Registrado en [`docs/bitacora_IA.md`](docs/bitacora_IA.md).
