# Progreso

## Estado

- Módulo 3 **cerrado** (10/12/2026): máscara, multi-head, positional encoding, layer norm + residual, feed-forward y el bloque del codificador (`03-codificador/bloque.py`). Hoja para imprimir: `notas/transformer-en-2-carillas.pdf`.
- Próximo (replanificado el 10/12): los módulos 4 y 5 se unen en uno, **un mini GPT a nivel de caracteres en PyTorch**, en un solo archivo, los viernes. Foco: ciclo de entrenamiento, loss y sampling (temperature, top-k). Hito: 15/01/2027. El módulo 6 sale.
- Última sesión: 10/12/2026

## Ya entendido (de la lectura)

- Q, K y V salen de `x · WQ`, `x · WK` y `x · WV`. Las matrices W se aprenden en el entrenamiento.
- Atención: `softmax(Q·Kᵀ / √d_k) · V`.
- Multi-head: 8 cabezas de 64 dimensiones, concatenadas y multiplicadas por `WO`.
- La máscara del decodificador pone `-∞` en las posiciones futuras.

## Ya entendido (del código)

- Módulo 0: `.venv` creado con Python 3.14.3 y pytest 9.2.0. Se activa con `source .venv/Scripts/activate`.
- `test_estoy_en_el_venv` verifica que pytest corre con el Python del entorno.
- Recorrer valores en vez de índices (`for fila in m`) y usar `zip(u, v, strict=True)`: sin `strict`, `zip` corta en la lista más corta sin avisar.
- `list.append` es O(1) amortizado, como `List<T>.Add`. La comprehension es más idiomática y algo más rápida, pero tiene la misma complejidad.
- Expresión generadora `sum(x * y for ...)`: no arma la lista intermedia y se consume una sola vez. Hay ejemplos comentados en `01-python/matmul.py`.
- `[[0] * p] * m` repite la misma fila m veces (son referencias); hay que usar una comprehension anidada.
- En Python todo es objeto y las listas guardan referencias, incluso a `0`. Lo que importa es **mutar contra reasignar**: `int`, `float`, `str` y `tuple` son inmutables, así que compartirlos no hace daño (como `string` en C#); `list` y `dict` son mutables. `x[i] = …` reasigna un casillero, y si la lista está compartida, el cambio se ve desde todas las referencias. `*` copia superficialmente; `copy.deepcopy` copia en profundidad. `==` es como `Equals` e `is` es como `ReferenceEquals`.
- `matmul` = `[[dot(r, c) for c in bt] for r in a]` con `bt = transponer(b)` calculada afuera: en una comprehension anidada, la de adentro se evalúa entera por cada vuelta de la de afuera. `matmul` = `dot(fila i de a, fila j de bᵀ)`. Si se transpone `b` una vez antes de los bucles, no se recalcula cada columna por fila: la 200×200 bajó de 1,85 s a 1,05 s. Es la misma idea que `Q·Kᵀ`.
- NumPy: las operaciones son elemento a elemento (`np.exp`, `*`, `/`), así que no hacen falta `for` ni `if x.ndim`. Una reducción (`sum`, `max`, `mean`) colapsa el eje que se le indica; `axis=-1` es siempre el último eje, y `keepdims=True` lo conserva con tamaño 1. No es `flatten`: es como `reduce` en JS.
- Broadcasting: las shapes se comparan desde la derecha, y una dimensión de tamaño 1 se estira. `(2,2) / (2,1)` divide cada fila por su propio valor.
- `np.exp(a, b)` no es `pow`: el segundo argumento es `out`, y pisa `b` sin dar error.
- Softmax estable: `softmax(x − c) = softmax(x)`, porque `e^(−c)` se cancela arriba y abajo. Con `c` = máximo **por fila**, el mayor exponente es 0, así que no hay overflow, y el término máximo vale exactamente 1, así que el denominador es ≥ 1 aunque los demás términos den 0 por underflow. Con el máximo de toda la matriz, una fila lejana da 0/0 = nan. `float64` desborda en `e^709,78`.
- Self-attention: `softmax(Q·Kᵀ / √d_k) · V`, con `d_k = Q.shape[-1]` (el último eje, como `axis=-1`; con un batch, `shape[1]` serían los tokens). Q (n×d_k), K (m×d_k), V (m×d_v) → Z (n×d_v).
- Cada fila de pesos suma 1, así que `z_i` es un promedio ponderado de los `v`. Si todos los `v` son iguales, `z_i = (Σ pesos)·v = v`.
- `X (m×512) · WQ (512×64) = Q (m×64)`: Q tiene una fila por token. Las cabezas se reparten **columnas** (dimensiones), no tokens: 8 × 64 = 512, más o menos el mismo costo que una cabeza de 512.
- Máscara causal: se suma `-∞` arriba de la diagonal **antes** del softmax. `e^-∞ = 0.0` exacto, así que el peso del futuro es exactamente 0. La diagonal vale 0, así que cada token se ve por lo menos a sí mismo y ninguna fila queda toda en `-∞` (eso daría `-∞ - (-∞) = nan`).
- Indeterminaciones en float (IEEE 754, igual en C# y JS): `0·∞`, `∞−∞`, `∞/∞` y `0/0` dan `nan`. Por eso la máscara se arma con `np.where`, y no multiplicando por `-∞`.
- En NumPy, `*` y `/` son siempre elemento a elemento (con broadcasting); el producto matricial es `@`. `M / √d_k` divide por un escalar. La "división" de matrices del álgebra sería `np.linalg.solve` / `inv`.
- `Q·Kᵀ` se calcula completo aunque la máscara tire casi la mitad: con 512 tokens, completo tarda 2,9 ms y solo el triángulo, fila por fila, 20,9 ms. FlashAttention saltea bloques enteros, y en la inferencia con KV cache se calcula una sola fila nueva.
- La matriz de pesos `softmax(Q·Kᵀ/√d_k)` (n×n) es la que dice cuánto mira cada token (fila) a cada otro (columna). `Z = pesos · V` ya no son probabilidades.
- `WQ`, `WK` y `WV` son las mismas para todos los tokens. Cada columna de `WQ` es una "receta" (producto punto con el embedding); proyectar es describir el token con otras preguntas. `q` no nombra tokens: dice qué *tipo* de información busca, y la relación aparece recién en `q·k`. Ejemplo de *Thinking Machines* en `notas/illustrated-transformer.md` §6.
- Multi-head: por más dimensiones que tenga `q`, `q·k` es **un** número y hay **un** softmax por token. Una cabeza de 4 con `q = [1 0 | 0 1]` reparte `[0,5 0,5]` (mezcla); dos cabezas de 2 dan `[0,67 0,33]` y `[0,33 0,67]`: cada una se decide por algo distinto. En la práctica, `WQ (512×512)` se parte en 8 bloques de 64 columnas. Da lo mismo proyectar y después cortar `Q` que usar cada `WQ_i (512×64)`: la columna j de `Q` depende solo de la columna j de `WQ` (con sus 512 filas). Cortar por filas cambiaría la cuenta y dejaría de leer el token entero. Se parten `Q`, `K` y `V`, no `X`.
- Multi-head en código: `Q = dividir_cabezas(X @ WQ, h)` → `(h, n, d_head)` con `reshape(n, h, d_head)` + `swapaxes(0, 1)`; `unir_cabezas` es la inversa en orden inverso (swap y después reshape a `(n, h·d_head)`). X **nunca** se parte: cada cabeza ve el token entero; lo que se reparte son las columnas de la proyección (de `Q` en el código, de `WQ_i` en el paper: da lo mismo).
- Con 3D, `@` multiplica cabeza por cabeza (como un batch). `.transpose()` sin argumentos invierte **todos** los ejes (`(2,3,4)` → `(4,3,2)`); para `Kᵀ` por cabeza va `np.swapaxes(K, -1, -2)`, que sirve en 2D y 3D. Ojo: `swapaxes` recibe números de eje (`-1`), no tamaños (`K.shape[-1]`).
- Sin máscara alcanza sumar el escalar `0` (broadcasting): `0 if mascara is None else mascara`. Python no tiene `??`; `x is not None` es la forma idiomática.
- La atención es **equivariante a permutaciones**: si permutás los tokens, la salida sale con la misma permutación. Sin posiciones, una frase es una bolsa de palabras ("el perro es rojo y el gallo es azul" = "el perro es azul y el gallo es rojo" para cada `z`). Aliasing en NumPy: `X[0]` es una *view*; para un swap, `.copy()` o fancy indexing `X[[2, 0, 1]]`, que siempre copia. `X[0], X[2] = X[2], X[0]` **no** sirve con arrays.
- Positional encoding: `x' = x + PE[pos]`, con `PE[pos, 2k] = sin(pos/10000^(2k/d))` y `PE[pos, 2k+1] = cos(...)`. `k` recorre **pares de columnas**; la frecuencia depende solo de `k` (no de la posición) y baja exponencialmente. Como un reloj: las rápidas distinguen vecinos, las lentas desempatan posiciones lejanas que la rápida confunde por periódica; el par `sin`+`cos` evita la ambigüedad dentro de una vuelta; y todo está acotado en [−1, 1]. `p_i = i` crece sin límite, y normalizar con softmax no sirve: es invariante a sumar una constante (borra la posición) y cualquier "suma 1" pierde información.
- Vectorizar: `(n, 1) / (d/2,)` → `(n, d/2)` con todos los ángulos, y `PE[:, ::2]` / `PE[:, 1::2]` para pares e impares. 5 s → 28 ms con `(2048, 512)`. `f(*X.shape)` desparrama la tupla como el spread de TS.
- Conexión residual `x + f(x)`: `z` es un promedio de los `v` de otros tokens (`z_rojo ≈ v_perro`), así que sin residual se pierde "qué token era y en qué posición". Cada capa **agrega** contexto, no lo reemplaza. Cada uno de los 6 bloques tiene sus propias W. (La otra razón, el atajo para el gradiente, va en el módulo 4.) La salida de `multihead` **no** suma 1: el softmax es solo de la matriz de pesos.
- Layer norm, por fila: `γ·(x − μ)/√(σ² + ε) + β`. Ignora sumar **y** multiplicar por una constante (`[1,2,3]`, `[11,12,13]` y `[1000,2000,3000]` dan `[−1,22, 0, 1,22]`); el softmax solo ignora sumar. Media (no mediana, no máximo: dependen de un valor). `ε` evita `0/0` en filas constantes, pero con varianzas chicas corre un poco el desvío. `γ` y `β` se aprenden y devuelven la escala. `keepdims=True` en vez de `reshape` sirve para 1D, 2D y 3D. Pre-norm: `x + f(LN(x))`; `f` se pasa como función (`Callable`, como `Func<T,R>`).
- Feed-forward: `ReLU(x·W1 + b1)·W2 + b2`, expande a `d_ff = 4·d_model` y vuelve. Sin ReLU, `W1·W2` es una sola matriz `(d×d)`: apilar capas lineales no suma nada, porque una matriz no puede expresar un "si". Vocabulario: `W1` = pesos (cada columna, una neurona/detector), ReLU = función de activación (fija), `ReLU(x·W1 + b1)` = activaciones; `b1` corre el umbral de cada neurona. La ReLU va sobre la capa oculta, no sobre el embedding. La FFN procesa cada token por separado (la atención mezcla; la FFN "piensa"). `np.maximum` compara elemento a elemento; `np.max` reduce.
- Bloque del codificador: `x = subcapa_residual(x, lambda z: multihead(z, …), γ1, β1)` y lo mismo con la FFN. La lambda es un **closure** (captura `p`, `h` y `mascara`); `lambda` admite una sola expresión. `@dataclass` ≈ `record` de C#; `dataclasses.replace(p, WO=…)` ≈ `p with { WO = … }`. Sin PE, el bloque entero sigue siendo equivariante.
- En `(m×n)·(n×q)` con `bᵀ` de `(q×n)`, `dot` siempre recibe dos vectores de largo `n`, así que `strict=True` solo verifica `n`. `m` y `q` son la cantidad de vueltas de cada `for`, o sea, la shape del resultado `(m×q)`; nunca se comparan entre sí.

## Dudas abiertas

- Del curso *How Transformer LLMs Work* (marcadas con `*` en las notas): peak learning rate, SwiGLU y RoPE (*rotary embeddings*).

## Registro de sesiones

| Fecha | Módulo | Qué hice | Qué quedó pendiente |
|---|---|---|---|
| 30/10/2026 | 0 y 1 | Armé el `.venv` e instalé pytest; `00-entorno` pasa (2 tests). Vimos módulos, imports y cómo pytest descubre tests. Implementé `dot`, `columna`, `transponer` y `matmul` en `01-python/matmul.py`: pasan los 15 tests. | Módulo 1 cerrado. Próximo: módulo 2 (agregar NumPy a `requirements.txt`, `softmax` estable). |
| 02/11/2026 | 2 | Instalé NumPy 2.5.4. `A @ A` de 200×200: 0,5 ms contra 1,13 s con listas (~2.300 veces más rápido), y da el mismo resultado. Vimos `shape`, operaciones elemento a elemento, `axis`, `keepdims` y broadcasting. | — |
| 03/11/2026 | 2 | Saqué las rutas locales de la historia del repo y copié las notas a `notas/`. Implementé `softmax` estable (8 tests, sin warnings) y `puntajes` + `atencion`, que reproducen `z1 = [0,27 1,46 1,46 0,54]` de la sección 6. Módulo 2 cerrado. | Módulo 3: máscara, multi-head (y `K.T` con batch). |
| 04/11/2026 | 3 | Terminé el curso *How Transformer LLMs Work* (DeepLearning.AI): notas reescritas en `notas/how-transformer-llms-work.md`. `pyproject.toml` con `pythonpath` para importar `02-numpy`. Implementé `mascara_causal` y `atencion_enmascarada`: pasan los 6 tests. | Pregunta pendiente: ¿cada token tiene su propio `WQ`? Repasar cabezas. Después, multi-head. |
| 10–11/11/2026 | 3 | Repasé `WQ` (compartida por todos los tokens; cada columna es una "receta") y por qué hay varias cabezas (ejemplos en las notas §6 y §7). `puntajes` ahora anda con 3D (`swapaxes(K, -1, -2)`). Implementé `dividir_cabezas`, `unir_cabezas` y `multihead`: 44 tests en verde. | Módulo 3: positional encoding, layer norm (pre-norm) y feed-forward. |
| 09/12/2026 | 3 | Experimento: permutar `X` solo permuta la salida de `multihead` (tras arreglar un swap con views). Positional encoding sinusoidal, primero con `for` y después vectorizado: 52 tests en verde. | Módulo 3: layer norm (pre-norm) + residual y feed-forward. |
| 10/12/2026 | 3 | Residual (por qué `x + f(x)`) y layer norm: `layer_norm` y `subcapa_residual` (pre-norm), con `keepdims` para cualquier cantidad de ejes. 60 tests en verde. | — |
| 10/12/2026 | 3 | Feed-forward con ReLU y sesgos (por qué hace falta la no linealidad). 68 tests en verde. | Módulo 3: armar el bloque del codificador (pasar `multihead` como `f` con una lambda/closure). |
| 10/12/2026 | 3 | Bloque del codificador con `ParametrosBloque` (dataclass) y closures: 75 tests en verde. Hoja de 2 carillas con diagramas y código. Módulo 3 cerrado. | Mini GPT en PyTorch (módulos 4 + 5), hito 15/01. |
