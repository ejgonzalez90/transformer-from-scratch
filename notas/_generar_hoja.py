"""Genera notas/transformer-en-2-carillas.html (A4, 2 páginas) con diagramas SVG propios + el código del repo."""

import html
import re
import sys

import numpy as np

OUT = sys.argv[1]

# ---------- colores (estilo Illustrated Transformer) ----------
C = {
    "x": "#7fbf7f", "q": "#b48ede", "k": "#f5a65b", "v": "#6fa8dc",
    "s": "#e9e3c9", "w": "#f4d35e", "z": "#e57373", "g": "#cfd8dc",
    "pe": "#9ccc65", "ln": "#90a4ae", "ffn": "#4db6ac", "txt": "#263238",
}


def grid(x, y, r, c, color, cell=9, label=None, sub=None, op=1.0, cols=None, txt=None):
    out = []
    for i in range(r):
        for j in range(c):
            col = cols[j] if cols else color
            t = ""
            if txt is not None:
                t = txt[i][j]
                cl = col if t not in ("-∞",) else "#eceff1"
                out.append(f'<rect x="{x+j*cell}" y="{y+i*cell}" width="{cell-1}" height="{cell-1}" fill="{cl}" rx="1.5"/>')
                out.append(f'<text x="{x+j*cell+cell/2-0.5}" y="{y+i*cell+cell/2+2.6}" font-size="{cell*0.42}" text-anchor="middle" fill="#37474f">{t}</text>')
                continue
            out.append(f'<rect x="{x+j*cell}" y="{y+i*cell}" width="{cell-1}" height="{cell-1}" fill="{col}" opacity="{op}" rx="1.5"/>')
    if label:
        out.append(f'<text x="{x+c*cell/2}" y="{y-3}" font-size="9" font-weight="600" text-anchor="middle">{label}</text>')
    if sub:
        out.append(f'<text x="{x+c*cell/2}" y="{y+r*cell+9}" font-size="7.5" text-anchor="middle" fill="#607d8b">{sub}</text>')
    return "".join(out)


def t(x, y, s, size=9, anchor="middle", w="400", fill=C["txt"]):
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{w}" fill="{fill}">{s}</text>'


def box(x, y, w, h, color, label, size=9, rx=5, fill_txt=C["txt"]):
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{color}"/>'
            + t(x + w / 2, y + h / 2 + size * 0.35, label, size, w="600", fill=fill_txt))


def arrow(x1, y1, x2, y2):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#546e7a" stroke-width="1.2" marker-end="url(#ah)"/>'


DEFS = ('<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
        '<path d="M0,0 L10,5 L0,10 z" fill="#546e7a"/></marker></defs>')


def svg(w, h, body, width=None):
    st = f' style="width:{width};margin:0 auto"' if width else ""
    return f'<svg{st} viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, sans-serif">{DEFS}{body}</svg>'


# ---------- 0. pipeline ----------
def pipeline():
    b = []
    y = 40
    b.append(t(30, 26, "tokens", 9, w="600"))
    for i, w in enumerate(["el", "perro", "es", "rojo"]):
        b.append(box(4, y + i * 17, 52, 14, "#eceff1", w, 8, 3))
    b.append(arrow(58, 72, 76, 72))
    b.append(grid(80, 52, 4, 6, C["x"], 10, "embedding", "X (n×d)"))
    b.append(arrow(142, 72, 160, 72))
    b.append(f'<circle cx="172" cy="72" r="10" fill="{C["pe"]}"/>' + t(172, 76, "+", 13, w="700"))
    b.append(t(172, 98, "PE (n×d)", 7.5, fill="#607d8b"))
    b.append(arrow(183, 72, 205, 72))
    # bloque
    b.append('<rect x="208" y="18" width="560" height="118" rx="10" fill="none" stroke="#90a4ae" stroke-dasharray="5,4" stroke-width="1.3"/>')
    b.append(t(488, 13, "bloque del codificador  × N   (pre-norm)", 9.5, w="700", fill="#455a64"))
    # sub1
    xs = 228
    b.append(box(xs + 20, 56, 40, 32, C["ln"], "LN", 9, fill_txt="#fff"))
    b.append(arrow(xs + 62, 72, xs + 82, 72))
    b.append(box(xs + 84, 50, 96, 44, C["q"], "multi-head", 9.5))
    b.append(t(xs + 132, 104, "los tokens se mezclan", 7.5, fill="#607d8b"))
    b.append(arrow(xs + 182, 72, xs + 208, 72))
    b.append(f'<circle cx="{xs+220}" cy="72" r="10" fill="#fff" stroke="#546e7a"/>' + t(xs + 220, 76.5, "+", 13, w="700"))
    b.append(f'<path d="M{xs},72 L{xs+8},72 L{xs+8},36 L{xs+220},36 L{xs+220},60" fill="none" stroke="#546e7a" stroke-width="1.2" marker-end="url(#ah)"/>')
    b.append(t(xs + 114, 32, "residual: x + multihead(LN(x))", 7.5, fill="#607d8b"))
    b.append(f'<line x1="208" y1="72" x2="{xs+8}" y2="72" stroke="#546e7a" stroke-width="1.2"/>')
    b.append(f'<line x1="{xs+8}" y1="72" x2="{xs+18}" y2="72" stroke="#546e7a" stroke-width="1.2" marker-end="url(#ah)"/>')
    # sub2
    xs2 = xs + 232
    b.append(arrow(xs + 231, 72, xs2 + 18, 72))
    b.append(box(xs2 + 20, 56, 40, 32, C["ln"], "LN", 9, fill_txt="#fff"))
    b.append(arrow(xs2 + 62, 72, xs2 + 82, 72))
    b.append(box(xs2 + 84, 50, 96, 44, C["ffn"], "FFN", 10, fill_txt="#fff"))
    b.append(t(xs2 + 132, 104, "cada token por separado", 7.5, fill="#607d8b"))
    b.append(arrow(xs2 + 182, 72, xs2 + 208, 72))
    b.append(f'<circle cx="{xs2+220}" cy="72" r="10" fill="#fff" stroke="#546e7a"/>' + t(xs2 + 220, 76.5, "+", 13, w="700"))
    b.append(f'<path d="M{xs2+8},72 L{xs2+8},36 L{xs2+220},36 L{xs2+220},60" fill="none" stroke="#546e7a" stroke-width="1.2" marker-end="url(#ah)"/>')
    b.append(t(xs2 + 114, 32, "residual: x + FFN(LN(x))", 7.5, fill="#607d8b"))
    b.append(t(488, 126, "entra (n×d) y sale (n×d): por eso los bloques se apilan · cada bloque tiene sus propias W", 7.5, fill="#607d8b"))
    b.append(arrow(xs2 + 231, 72, 800, 72))
    b.append(box(803, 56, 40, 32, C["ln"], "LN", 9, fill_txt="#fff"))
    b.append(arrow(845, 72, 863, 72))
    b.append(grid(866, 52, 4, 6, C["z"], 10, "salida", "(n×d)"))
    return svg(935, 140, "".join(b))


# ---------- 1. atención ----------
def atencion_svg():
    b = []
    b.append(grid(4, 30, 4, 3, C["q"], 10, "Q", "n×d_k"))
    b.append(t(42, 52, "·", 16, w="700"))
    b.append(grid(50, 35, 3, 4, C["k"], 10, "Kᵀ", "d_k×n"))
    b.append(t(100, 52, "/√d_k", 8.5, w="600"))
    b.append(arrow(124, 48, 140, 48))
    sc = [["2.1", "0.3", "1.0", "0.2"], ["0.4", "1.9", "0.6", "0.1"], ["1.2", "0.5", "2.2", "0.7"], ["0.1", "0.3", "0.9", "1.6"]]
    b.append(grid(144, 30, 4, 4, C["s"], 13, "puntajes", "n×n", txt=sc))
    b.append(arrow(200, 48, 226, 48))
    b.append(t(213, 42, "softmax", 6.8, fill="#607d8b"))
    b.append(t(213, 60, "por fila", 6.8, fill="#607d8b"))
    pw = [[".55", ".09", ".18", ".08"], [".14", ".62", ".17", ".07"], [".27", ".13", ".75", ".16"], [".06", ".07", ".13", ".69"]]
    b.append(grid(230, 30, 4, 4, "#f6e7a8", 13, "pesos", "cada fila suma 1", txt=pw))
    b.append(t(291, 52, "·", 16, w="700"))
    b.append(grid(299, 30, 4, 3, C["v"], 10, "V", "n×d_v"))
    b.append(t(338, 52, "=", 12, w="700"))
    b.append(grid(348, 30, 4, 3, C["z"], 10, "Z", "n×d_v"))
    b.append(t(196, 107, "Q = X·WQ, K = X·WK, V = X·WV  ·  las W son las mismas para todos los tokens", 7.5, fill="#607d8b"))
    return svg(382, 112, "".join(b))


def mascara_svg():
    m = [["0", "-∞", "-∞", "-∞"], ["0", "0", "-∞", "-∞"], ["0", "0", "0", "-∞"], ["0", "0", "0", "0"]]
    b = [grid(10, 22, 4, 4, "#c5e1a5", 15, "máscara (n×n)", txt=m)]
    b.append(t(130, 40, "se suma a los puntajes", 8, anchor="middle"))
    b.append(t(130, 52, "ANTES del softmax:", 8, anchor="middle"))
    b.append(t(130, 66, "e^−∞ = 0 → el futuro pesa 0", 8, anchor="middle", w="600"))
    b.append(t(130, 80, "la diagonal en 0 evita filas", 7.5, anchor="middle", fill="#607d8b"))
    b.append(t(130, 90, "todas −∞ (= nan)", 7.5, anchor="middle", fill="#607d8b"))
    return svg(200, 100, "".join(b), "62mm")


def multihead_svg():
    b = []
    cols = [C["q"]] * 2 + ["#ce93d8"] * 2 + ["#9575cd"] * 2
    b.append(grid(4, 22, 3, 6, None, 11, "Q = X·WQ", "n×d_model", cols=cols))
    b.append(arrow(74, 38, 98, 38))
    b.append(t(86, 31, "dividir", 7.5, fill="#607d8b"))
    for i, cl in enumerate([C["q"], "#ce93d8", "#9575cd"]):
        b.append(grid(104 + i * 8, 14 + i * 8, 3, 2, cl, 11))
    b.append(t(134, 76, "h×n×d_head", 7.5, fill="#607d8b"))
    b.append(t(130, 10, "cabezas", 8.5, w="600"))
    b.append(arrow(150, 38, 172, 38))
    b.append(t(214, 30, "atención en cada", 7.5, fill="#607d8b"))
    b.append(t(214, 40, "cabeza a la vez", 7.5, fill="#607d8b"))
    b.append(t(214, 50, "(@ con 3D = batch)", 7.5, fill="#607d8b"))
    b.append(arrow(254, 38, 274, 38))
    zc = [C["z"]] * 2 + ["#ef9a9a"] * 2 + ["#e53935"] * 2
    b.append(grid(278, 22, 3, 6, None, 11, "unir (Concat)", "n×d_model", cols=zc))
    b.append(t(354, 42, "· WO", 9, w="700"))
    b.append(t(190, 92, "X nunca se parte: cada cabeza ve el token entero; se reparten las columnas de la proyección", 7.5, fill="#607d8b"))
    return svg(380, 98, "".join(b))


def pe_svg():
    n, d = 48, 32
    pos = np.arange(n)[:, None]
    ang = pos / np.power(10000, np.arange(0, d, 2) / d)
    PE = np.empty((n, d))
    PE[:, ::2], PE[:, 1::2] = np.sin(ang), np.cos(ang)
    cw, ch = 4.2, 2.0
    b = []
    x0, y0 = 26, 14
    for i in range(n):
        for j in range(d):
            v = PE[i, j]
            if v >= 0:
                r, g, bb = 255 - int(80 * v), 255 - int(160 * v), 255 - int(200 * v)
            else:
                r, g, bb = 255 + int(200 * v), 255 + int(130 * v), 255 + int(40 * v)
            b.append(f'<rect x="{x0+j*cw:.1f}" y="{y0+i*ch:.1f}" width="{cw:.1f}" height="{ch:.1f}" fill="rgb({r},{g},{bb})"/>')
    b.append(t(x0 + d * cw / 2, 9, "PE: 48 posiciones × 32 dims", 8, w="600"))
    b.append(t(x0 - 4, y0 + 4, "pos 0", 6.5, anchor="end", fill="#607d8b"))
    b.append(t(x0 - 4, y0 + n * ch, "pos 47", 6.5, anchor="end", fill="#607d8b"))
    b.append(t(x0 + 10, y0 + n * ch + 9, "rápidas", 7, fill="#607d8b"))
    b.append(t(x0 + d * cw - 10, y0 + n * ch + 9, "lentas", 7, fill="#607d8b"))
    b.append(t(x0 + d * cw / 2, y0 + n * ch + 9, "k →", 7, fill="#607d8b"))
    tx = x0 + d * cw + 10
    lines = [("Como un reloj:", "600"), ("rápidas = segundos", "400"), ("→ distinguen vecinos", "400"),
             ("lentas = horas", "400"), ("→ desempatan lo lejano", "400"), ("par sin+cos: sin", "400"),
             ("ambigüedad en una vuelta", "400"), ("todo en [−1, 1]", "600"), ("rojo +1 · azul −1", "400")]
    for i, (s, w) in enumerate(lines):
        b.append(t(tx, 22 + i * 11.5, s, 7.8, anchor="start", w=w))
    return svg(275, 136, "".join(b))


def residual_svg():
    b = []
    b.append(t(12, 48, "x", 11, w="700"))
    b.append(arrow(20, 44, 44, 44))
    b.append(box(46, 30, 34, 28, C["ln"], "LN", 9, fill_txt="#fff"))
    b.append(arrow(82, 44, 98, 44))
    b.append(box(100, 30, 34, 28, "#b0bec5", "f", 11))
    b.append(arrow(136, 44, 154, 44))
    b.append(f'<circle cx="164" cy="44" r="9" fill="#fff" stroke="#546e7a"/>' + t(164, 48, "+", 12, w="700"))
    b.append(f'<path d="M30,44 L30,14 L164,14 L164,33" fill="none" stroke="#546e7a" stroke-width="1.2" marker-end="url(#ah)"/>')
    b.append(t(97, 10, "x pasa intacta: cada capa AGREGA, no reemplaza", 7.3, fill="#607d8b"))
    b.append(arrow(174, 44, 192, 44))
    b.append(t(98, 76, "[1,2,3], [11,12,13] y [1000,2000,3000]", 7.5, fill="#607d8b"))
    b.append(t(98, 87, "→ LN → [−1.22, 0, 1.22]  (media 0, desvío 1)", 7.5, w="600"))
    return svg(198, 92, "".join(b), "70mm")


def ffn_svg():
    b = []
    def col(x, k, color, r=5.2, gap=13, top=12):
        ys = [top + i * gap + (6 - k) * gap / 2 for i in range(k)]
        return [(x, y) for y in ys], "".join(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}"/>' for y in ys)
    p1, s1 = col(22, 3, C["x"])
    p2, s2 = col(96, 7, C["ffn"], gap=11, top=8)
    p3, s3 = col(170, 3, C["z"])
    for a in p1:
        for c in p2:
            b.append(f'<line x1="{a[0]}" y1="{a[1]}" x2="{c[0]}" y2="{c[1]}" stroke="#cfd8dc" stroke-width="0.6"/>')
    for a in p2:
        for c in p3:
            b.append(f'<line x1="{a[0]}" y1="{a[1]}" x2="{c[0]}" y2="{c[1]}" stroke="#cfd8dc" stroke-width="0.6"/>')
    b += [s1, s2, s3]
    for i in (1, 4, 5):   # neuronas apagadas
        x, y = p2[i]
        b.append(f'<circle cx="{x}" cy="{y}" r="5.2" fill="#eceff1" stroke="#b0bec5"/>')
    b.append(t(22, 96, "d", 8, fill="#607d8b"))
    b.append(t(59, 96, "·W1 + b1", 7.5, fill="#607d8b"))
    b.append(t(96, 96, "ReLU", 8, w="700"))
    b.append(t(133, 96, "·W2 + b2", 7.5, fill="#607d8b"))
    b.append(t(170, 96, "d", 8, fill="#607d8b"))
    b.append(t(96, 106, "d_ff = 4·d · las grises dieron < 0 → apagadas", 7.3, fill="#607d8b"))
    return svg(196, 110, "".join(b), "58mm")


# ---------- código ----------
KW = r"\b(def|return|if|raise|lambda|for|in|import|from|not|is|None|else)\b"


def code(src: str) -> str:
    out = []
    for line in src.strip("\n").split("\n"):
        e = html.escape(line)
        m = re.search(r"#.*$", e)
        com = ""
        if m:
            com = f'<span class="c">{m.group(0)}</span>'
            e = e[: m.start()]
        e = re.sub(r"(&quot;.*?&quot;)", r'<span class="s">\1</span>', e)
        e = re.sub(KW, r'<span class="k">\1</span>', e)
        e = re.sub(r"(?<=def )(\w+)", r'<span class="f">\1</span>', e)
        out.append(e + com)
    return '<pre>' + "\n".join(out) + "</pre>"


SOFTMAX = """
def softmax(x):           # estable: restar el máx. POR FILA → e^0 = 1, sin overflow
    exps = np.exp(x - x.max(axis=-1, keepdims=True))
    return exps / exps.sum(axis=-1, keepdims=True)

def puntajes(Q, K):       # swapaxes(-1,-2) = Kᵀ en 2D y en 3D (por cabeza)
    return (Q @ np.swapaxes(K, -1, -2)) / np.sqrt(Q.shape[-1])

def atencion(Q, K, V):
    return softmax(puntajes(Q, K)) @ V
"""

MASCARA = """
def mascara_causal(n):
    arriba = np.triu(np.ones((n, n)), k=1) > 0
    return np.where(arriba, -np.inf, 0)

def atencion_enmascarada(Q, K, V, mascara):
    return softmax(puntajes(Q, K) + mascara) @ V
"""

MULTIHEAD = """
def dividir_cabezas(M, h):          # (n, d) → (h, n, d_head)
    n, d_model = M.shape
    if d_model % h != 0:
        raise ValueError(f"d_model = {d_model} no se divide en {h} cabezas")
    return np.swapaxes(M.reshape(n, h, d_model // h), 0, 1)

def unir_cabezas(Z):                # (h, n, d_head) → (n, h·d_head)
    h, n, d_head = Z.shape
    return np.swapaxes(Z, 0, 1).reshape(n, h * d_head)

def multihead(X, WQ, WK, WV, WO, h, mascara=None):
    Q = dividir_cabezas(X @ WQ, h)  # proyectar con la W entera, después partir
    K = dividir_cabezas(X @ WK, h)
    V = dividir_cabezas(X @ WV, h)
    Z = atencion_enmascarada(Q, K, V, 0 if mascara is None else mascara)
    return unir_cabezas(Z) @ WO
"""

POSICIONAL = """
def codificacion_posicional(n, d_model):
    if d_model % 2 != 0:
        raise ValueError("d_model es impar (cada sin necesita su cos)")
    PE = np.empty((n, d_model))
    # (n, 1) / (d_model/2,) → (n, d_model/2): todos los ángulos de una
    pos = np.arange(0, n).reshape((n, 1))
    angulos = pos / np.power(10000, np.arange(0, d_model, 2) / d_model)
    PE[:, ::2] = np.sin(angulos)    # columnas pares
    PE[:, 1::2] = np.cos(angulos)   # columnas impares
    return PE                       # con for: 5 s · vectorizada: 28 ms

def sumar_posiciones(X):
    return X + codificacion_posicional(*X.shape)
"""

NORM = """
def layer_norm(x, gamma, beta, eps=1e-5):   # γ·(x − μ)/√(σ² + ε) + β, por fila
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return gamma * (x - mu) / np.sqrt(var + eps) + beta

def subcapa_residual(x, f, gamma, beta):    # pre-norm
    return x + f(layer_norm(x, gamma, beta))
"""

FFN = """
def relu(x):
    return np.maximum(0, x)     # por elemento (np.max reduce)

def feed_forward(x, W1, b1, W2, b2):
    return relu(x @ W1 + b1) @ W2 + b2
"""

BLOQUE = """
def bloque_codificador(x, p: ParametrosBloque, h, mascara=None):
    # flujo residual: un solo x · z = LN(x) · cada lambda captura p, h y mascara
    x = subcapa_residual(x, lambda z: multihead(z, p.WQ, p.WK, p.WV, p.WO, h, mascara), p.gamma1, p.beta1)
    return subcapa_residual(x, lambda z: feed_forward(z, p.W1, p.b1, p.W2, p.b2), p.gamma2, p.beta2)
"""

SHAPES = [
    ("X, salida de cada bloque", "n × d_model"),
    ("WQ, WK, WV, WO", "d_model × d_model"),
    ("Q, K, V (por cabeza)", "h × n × d_head"),
    ("puntajes, pesos", "h × n × n"),
    ("máscara", "n × n  (broadcast a h)"),
    ("PE", "n × d_model"),
    ("γ, β, b2", "(d_model,)"),
    ("W1 · W2", "d_model×d_ff · d_ff×d_model"),
]

IDEAS = [
    "<b>√d_k</b>: con números grandes el softmax se satura (uno se lleva todo).",
    "<b>Softmax estable</b>: softmax(x − c) = softmax(x); c = máximo <i>por fila</i>.",
    "<b>Una cabeza = un softmax</b> por token: varias cabezas, varias distribuciones.",
    "<b>Equivariante</b>: permutar los tokens solo permuta la salida → hace falta PE.",
    "<b>Residual</b>: sin él, z_rojo ≈ v_perro y se pierde qué token era.",
    "<b>LN</b> ignora sumar y multiplicar; el softmax solo sumar. γ y β recuperan la escala.",
    "<b>Sin ReLU</b>, W1·W2 es una sola matriz: una matriz no puede decir \"si\".",
    "<b>Atención</b> mezcla tokens; la <b>FFN</b> \"piensa\" cada token por separado.",
]

CSS = """
@page { size: A4; margin: 8mm 9mm; }
* { box-sizing: border-box; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font-family: "Segoe UI", sans-serif; font-size: 8.3pt; color: #263238; margin: 0; line-height: 1.28; background: #fff; }
.page { width: 192mm; height: 280mm; overflow: hidden; page-break-after: always; display: flex; flex-direction: column; gap: 2.2mm; }
.page:last-child { page-break-after: auto; }
header { display: flex; justify-content: space-between; align-items: baseline; border-bottom: 2px solid #263238; padding-bottom: 1mm; }
h1 { font-size: 15pt; margin: 0; letter-spacing: -0.3px; }
header span { font-size: 7.3pt; color: #607d8b; }
h2 { font-size: 9.8pt; margin: 0 0 1mm; display: flex; gap: 2mm; align-items: baseline; }
h2 .n { background: #263238; color: #fff; border-radius: 3px; padding: 0 1.6mm; font-size: 8.5pt; }
h2 small { font-weight: 400; color: #607d8b; font-size: 7.4pt; }
section { border: 1px solid #cfd8dc; border-radius: 2.5mm; padding: 1.8mm 2.4mm; break-inside: avoid; }
.row { display: grid; gap: 2.2mm; }
.r2 { grid-template-columns: minmax(0,1fr) minmax(0,1fr); }
.r21 { grid-template-columns: minmax(0,1.45fr) minmax(0,1fr); }
.r12 { grid-template-columns: minmax(0,1fr) minmax(0,1.25fr); }
svg { width: 100%; height: auto; display: block; }
pre { font-family: Consolas, "Cascadia Mono", monospace; font-size: 6.9pt; line-height: 1.3; background: #f7f9fa; border-left: 2px solid #90a4ae; padding: 1.2mm 1.8mm; margin: 1mm 0 0; white-space: pre; overflow: hidden; }
.k { color: #6a1b9a; font-weight: 600; } .s { color: #2e7d32; } .c { color: #78909c; font-style: italic; } .f { color: #1565c0; font-weight: 600; }
p { margin: 0.6mm 0; }
.f-math { font-family: "Cambria Math", Cambria, serif; font-size: 9pt; background: #fffde7; padding: 0.6mm 1.6mm; border-radius: 1.5mm; display: inline-block; }
table { border-collapse: collapse; width: 100%; font-size: 7.6pt; }
td { padding: 0.5mm 1mm; border-bottom: 1px solid #eceff1; }
td:last-child { font-family: Consolas, monospace; text-align: right; }
ul { margin: 0; padding-left: 4mm; } li { margin: 0.45mm 0; }
footer { margin-top: auto; font-size: 6.8pt; color: #78909c; text-align: center; }
.legend span { display: inline-block; width: 2.6mm; height: 2.6mm; border-radius: 0.6mm; vertical-align: -0.4mm; margin: 0 0.6mm 0 1.6mm; }
"""

legend = ('<p class="legend" style="font-size:7.2pt;color:#607d8b">'
          f'<span style="background:{C["x"]}"></span>X / embedding'
          f'<span style="background:{C["q"]}"></span>Q'
          f'<span style="background:{C["k"]}"></span>K'
          f'<span style="background:{C["v"]}"></span>V'
          f'<span style="background:{C["z"]}"></span>Z / salida'
          f'<span style="background:{C["pe"]}"></span>posiciones'
          f'<span style="background:{C["ffn"]}"></span>FFN</p>')

p1 = f"""
<div class="page">
<header><h1>El Transformer en 2 carillas · el codificador</h1>
<span>transformer-from-scratch · NumPy · módulos 2 y 3</span></header>
<section><h2><span class="n">0</span> La arquitectura <small>todo lo de abajo, en una línea</small></h2>{pipeline()}{legend}</section>
<section><h2><span class="n">1</span> Self-attention <small>02-numpy/softmax.py · atencion.py</small></h2>
<div class="row r21"><div>{atencion_svg()}</div>
<div><p class="f-math">Z = softmax(Q·Kᵀ / √d_k) · V</p>
<p>Fila <i>i</i> de los pesos = cuánto mira el token <i>i</i> a cada otro. <b>q·k es un número</b>: un softmax por token.
<b>Z</b> es un promedio ponderado de los <i>v</i>: ya no son probabilidades.</p></div></div>
{code(SOFTMAX)}</section>
<div class="row r12">
<section><h2><span class="n">2</span> Máscara causal <small>mascara.py</small></h2>{mascara_svg()}{code(MASCARA)}</section>
<section><h2><span class="n">3</span> Multi-head <small>multihead.py</small></h2>{multihead_svg()}
<p>Paper: 8 cabezas de 64 = 512. Cuesta lo mismo que una de 512, pero cada cabeza se decide por algo distinto.</p></section>
</div>
<section style="padding-top:1.2mm">{code(MULTIHEAD)}</section>
<footer>Diagramas propios, inspirados en <i>The Illustrated Transformer</i> (Jay Alammar, jalammar.github.io/illustrated-transformer) · notas en notas/illustrated-transformer.md</footer>
</div>
"""

p2 = f"""
<div class="page">
<section><h2><span class="n">4</span> Positional encoding <small>posicional.py</small></h2>
<div class="row r12"><div>{pe_svg()}</div>
<div><p class="f-math">PE[pos, 2k] = sin(pos / 10000<sup>2k/d</sup>) · PE[pos, 2k+1] = cos(…)</p>
<p><b>Por qué</b>: la atención es una bolsa de palabras. "El perro es rojo y el gallo es azul" da el mismo <i>z</i> de "rojo"
que "…es azul y el gallo es rojo". Se <b>suma</b> PE al embedding antes del primer bloque.</p>
<p><b>pos</b> = fila (qué token), <b>k</b> = par de columnas. La frecuencia depende solo de <i>k</i> y baja exponencialmente.
<i>p = i</i> no sirve (crece sin límite) y normalizar con softmax tampoco (borra la constante).</p></div></div>
{code(POSICIONAL)}</section>
<div class="row r2">
<section><h2><span class="n">5</span> Residual + layer norm <small>normalizacion.py</small></h2>{residual_svg()}{code(NORM)}</section>
<section><h2><span class="n">6</span> Feed-forward <small>feedforward.py</small></h2>{ffn_svg()}
<p>Cada columna de W1 = una neurona ("detector"). La ReLU es la <b>función de activación</b> (fija); W y b se aprenden.</p>{code(FFN)}</section>
</div>
<section><h2><span class="n">7</span> El bloque completo <small>bloque.py · lambda = closure (como x =&gt; … en TS)</small></h2>{code(BLOQUE)}</section>
<div class="row r2">
<section><h2><span class="n">8</span> Shapes <small>n tokens · h cabezas · d_head = d_model / h</small></h2>
<table>{"".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in SHAPES)}</table></section>
<section><h2><span class="n">9</span> Ideas clave</h2><ul>{"".join(f"<li>{i}</li>" for i in IDEAS)}</ul></section>
</div>
<footer>Sigue: módulo 4 (PyTorch y entrenamiento) · github.com/ejgonzalez90/transformer-from-scratch</footer>
</div>
"""

doc = f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><title>Transformer en 2 carillas</title>
<meta name="viewport" content="width=device-width, initial-scale=1"><style>{CSS}</style></head>
<body>{p1}{p2}</body></html>"""

open(OUT, "w", encoding="utf-8").write(doc)
print("ok", len(doc))
