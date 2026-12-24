import json
import re
import urllib.error
import urllib.parse
import urllib.request

import mpmath as mp
import numpy as np
import plotly.graph_objects as go
import streamlit as st
import sympy as sp
from plotly.subplots import make_subplots
from sympy.parsing.sympy_parser import (
    convert_xor, implicit_multiplication, parse_expr, standard_transformations,
)

st.set_page_config(page_title="Sequences and Series Tutor", page_icon="♾️", layout="wide")

n = sp.Symbol("n", integer=True, positive=True)
m = sp.Symbol("m", integer=True, positive=True)
t = sp.Symbol("t", positive=True)
NAMES = {"n": n, "pi": sp.pi, "e": sp.E, "sin": sp.sin, "cos": sp.cos,
         "atan": sp.atan, "exp": sp.exp, "log": sp.log, "ln": sp.log,
         "sqrt": sp.sqrt, "factorial": sp.factorial}


def parse(text):
    """Read a formula in n, allowing only known names (the parser uses eval)."""
    if (not text.strip() or len(text) > 100
            or not re.fullmatch(r"[A-Za-z0-9+\-*/^()!. ]+", text)
            or re.search(r"\.\s*[A-Za-z]", text)
            or set(re.findall(r"[A-Za-z]+", text)) - set(NAMES)):
        raise ValueError("Use n, numbers, + - * / ^ ! and sqrt, ln, exp, sin, cos, atan, factorial.")
    rules = standard_transformations + (implicit_multiplication, convert_xor)
    return parse_expr(text, local_dict=NAMES, transformations=rules)


@st.cache_data
def terms(_expr, key, start, count):
    f = sp.lambdify(n, _expr, "mpmath")
    out = []
    for k in range(start, start + count):
        try:
            v = f(mp.mpf(k))
            out.append(float(v) if mp.im(v) == 0 else np.nan)
        except Exception:
            out.append(np.nan)
    return np.array(out)


def known(v):
    """A finite real number or +-infinity that SymPy actually determined."""
    return (v is not None and not v.has(sp.Limit, sp.AccumBounds, sp.nan, sp.zoo, sp.I)
            and not v.free_symbols)


def limit_of(expr):
    """Limit as n -> infinity, comparing even and odd terms when signs oscillate."""
    try:
        # SymPy gets n-th roots of factorials wrong, so apply Stirling's formula inside them.
        expr = expr.replace(
            lambda e: e.is_Pow and e.base.has(sp.factorial) and e.exp.has(n)
            and sp.denom(sp.together(e.exp)).has(n),
            lambda e: e.base.replace(
                sp.factorial, lambda x: sp.sqrt(2 * sp.pi * x) * (x / sp.E) ** x) ** e.exp)
        if expr.has((-1) ** n) or any(p.base.is_negative for p in expr.atoms(sp.Pow)):
            even = sp.limit(sp.powsimp(expr.subs(n, 2 * m)), m, sp.oo)
            odd = sp.limit(sp.powsimp(expr.subs(n, 2 * m + 1)), m, sp.oo)
            if known(even) and known(odd):
                return (even, None) if even == odd else (None, (even, odd))
            return None, None
        value = sp.limit(expr, n, sp.oo)
        return (value, None) if known(value) else (None, None)
    except Exception:
        return None, None


PHONE = {"responsive": True, "displayModeBar": False, "scrollZoom": False}


def graph(x, series):
    fig = go.Figure()
    for (name, y), color in zip(series, ["#E4572E", "#1F77D0"]):
        fig.add_trace(go.Scatter(x=x, y=y, name=name, mode="markers",
                                 marker=dict(color=color, size=7)))
    fig.update_layout(xaxis_title="n", height=420, legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch", config=PHONE)


PROVIDERS = {
    "Groq (free plan)": ("https://api.groq.com/openai/v1/chat/completions",
                         "openai/gpt-oss-20b", "GROQ_API_KEY"),
    "OpenRouter (free models)": ("https://openrouter.ai/api/v1/chat/completions",
                                 "openrouter/free", "OPENROUTER_API_KEY"),
}


def secret(name):
    """Read a key from Streamlit secrets. Returns "" if none is set."""
    try:
        return st.secrets.get(name, "")
    except Exception:
        return ""


def llm_explain(provider, api_key, model, prompt, system, timeout=120):
    url, default_model, key_name = PROVIDERS[provider]
    key = (api_key or secret(key_name)).strip()
    if not key:
        return f"__LLM_ERR__:Add {key_name} in Streamlit secrets, or type a key in the sidebar."
    payload = {"model": model.strip() or default_model,
               "messages": [{"role": "system", "content": system},
                            {"role": "user", "content": prompt}]}
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}",
               "User-Agent": "sequences-series-tutor/1.0"}
    try:
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                     headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return (data["choices"][0]["message"]["content"] or "").strip() or None
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError,
            KeyError, IndexError) as err:
        return f"__LLM_ERR__:{err}"


def render_llm_reply(reply):
    if reply and not reply.startswith("__LLM_ERR__:"):
        st.markdown(reply)
    else:
        st.warning("The AI model did not respond.")
        if reply:
            st.caption(reply.removeprefix("__LLM_ERR__:"))


def verdict_card(headline, detail, color):
    st.markdown(f'<div class="defcard" style="--c:{color}; text-align:center">'
                f'<b style="font-size:1.6rem">{headline}</b><br>{detail}</div>',
                unsafe_allow_html=True)


def plottable(y, start):
    """Indices and values that can be drawn (undefined and astronomically large ones are left out)."""
    keep = np.isfinite(y) & (np.abs(y) < 1e100)
    return np.arange(start, start + len(y))[keep], y[keep]


def sequence_page(a, start, count):
    y = terms(a, sp.srepr(a), start, count)
    value, split = limit_of(a)
    limits = list(split) if split else ([value] if value is not None else [])
    unbounded = any(v.is_infinite for v in limits)
    converges = value is not None and value.is_finite

    if split:
        verdict_card("The limit does not exist",
                     f"Even terms tend to {split[0]} and odd terms tend to {split[1]}.", "#b71c1c")
    elif value is None:
        verdict_card("I could not decide the limit",
                     "This does not mean that there is no limit. Study the animation.", "#8a5300")
    elif converges:
        verdict_card("The limit exists", "The sequence converges.", "#1b5e20")
        st.latex(r"\lim_{n\to\infty} a_n = " + sp.latex(value)
                 + ("" if value.is_integer else r" \approx " + f"{float(value):.6g}"))
    else:
        verdict_card("No finite limit", f"The sequence diverges to {value}.", "#b71c1c")

    x, shown = plottable(y, start)
    if x.size:
        play([curve("aₙ", shown, BLUE, x=x)],
             "do the points settle at one level?" if converges else
             "the points do not settle at any single level." if limits else
             "look for one level, several levels, or unbounded growth.",
             hlines=[(float(v), f"{float(v):.5g}") for v in limits if v.is_finite], key="seqplot")

    st.subheader("Monotone and bounded")
    d = np.diff(y[np.isfinite(y)])
    if d.size:
        if np.all(d == 0):
            st.write("The computed terms are constant.")
        elif np.all(d >= 0):
            st.write("The computed terms are increasing (non-decreasing).")
        elif np.all(d <= 0):
            st.write("The computed terms are decreasing (non-increasing).")
        else:
            st.write("The computed terms are not monotone.")
    if unbounded:
        st.write("The sequence is **unbounded**.")
    elif converges:
        st.write("The sequence is **bounded**, since every convergent sequence is bounded.")
    elif x.size:
        st.write(f"The computed terms lie between {shown.min():.5g} and {shown.max():.5g}.")

    st.subheader("Cauchy criterion")
    st.latex(r"\forall\varepsilon>0\ \exists N:\ |a_m-a_n|<\varepsilon\ \text{for all } m,n\ge N")
    if split or unbounded:
        st.write("**Not a Cauchy sequence.** It diverges, so for small ε no such N exists.")
        return
    if converges:
        st.write("**A Cauchy sequence**, because it converges.")
    eps = st.select_slider("ε", [0.5, 0.1, 0.05, 0.01, 0.005, 0.001], 0.05)
    good = next((i for i in range(count // 2) if np.isfinite(y[i:]).all()
                 and np.ptp(y[i:]) < eps), None)
    if good is None:
        st.write("No suitable N appears in the first half of the computed terms. Try more terms.")
    else:
        st.write(f"Among the computed terms, N = {good + start} works.")
    st.caption("A finite list of terms illustrates the definition but cannot prove it.")


def trig_bound(a):
    """If a_n has sine or cosine factors, return g_n >= |a_n| with them replaced by 1."""
    rest, found = [], False
    for factor in sp.Mul.make_args(a):
        base, power = factor.as_base_exp()
        if base.func in (sp.sin, sp.cos) and power.is_positive:
            found = True
        elif base != -1:
            rest.append(factor)
    return sp.Abs(sp.Mul(*rest)) if found else None


def series_page(a, start, count):
    y = terms(a, sp.srepr(a), start, count)
    if np.isnan(y).any():
        raise ValueError("Some terms are undefined. Change the starting n.")
    top = st.empty()  # the verdict is filled in here once the tests have run
    total = np.cumsum(y)
    x, shown = plottable(y, start)
    xs, sums = plottable(total, start)
    if x.size and xs.size:
        play([curve("terms aₙ", shown, ORANGE, x=x, symbol="diamond"),
              curve("partial sums S_N", sums, BLUE, x=xs)],
             "the series converges only if the blue partial sums settle at one level.",
             key="serplot")

    def announce(headline, detail, color):
        with top.container():
            verdict_card(headline, detail, color)

    tail = y[count // 2:]
    positive = np.all(tail >= 0)
    alternating = np.all(tail[1:] * tail[:-1] < 0)
    b = sp.powsimp(sp.Abs(a), force=False)
    st.write("**Type:** " + ("positive series" if positive else
                             "alternating series" if alternating else "mixed signs"))

    st.subheader("1. nth-term test")
    value, split = limit_of(b)
    if split or (value is not None and value != 0):
        st.error("a_n does not tend to 0, so the series DIVERGES.")
        announce("The series diverges", "Its terms do not tend to 0.", "#b71c1c")
        return
    st.write("a_n → 0, so this test is inconclusive." if value == 0
             else "The limit of a_n could not be found.")

    absolute = None  # does the series of |a_n| converge?
    st.subheader("2. Ratio and root tests on |a_n|")
    ratio = None
    # With sin n or cos n the ratio keeps oscillating, and SymPy can report a false limit.
    oscillating = any(limit_of(f.args[0])[0] in (sp.oo, -sp.oo, None)
                      for f in a.atoms(sp.sin, sp.cos))
    if oscillating:
        st.write("Not used: sine or cosine makes these expressions oscillate.")
    tests = [] if oscillating else [("Ratio", sp.combsimp(b.subs(n, n + 1) / b)),
                                    ("Root", b ** (1 / n))]
    for label, expr in tests:
        if label == "Root" and b.has(sp.factorial) and ratio is not None:
            L = ratio  # Cauchy's second theorem: the root has the same limit as the ratio
        else:
            L, _ = limit_of(expr)
        if label == "Ratio":
            ratio = L
        if L is None:
            st.write(f"{label} test: limit not found.")
            continue
        verdict = "inconclusive" if L == 1 else "converges" if L < 1 else "diverges"
        st.write(f"{label} test: L = {L}, {verdict}.")
        if L != 1:
            absolute = bool(L < 1)

    st.subheader("3. Limit comparison with 1/nᵖ")
    for p in [sp.Rational(1, 2), 1, sp.Rational(3, 2), 2, 3, 4]:
        c, _ = limit_of(b * n ** p)
        if c is not None and c.is_finite and c != 0:
            absolute = bool(p > 1)
            st.write(f"|a_n|·n^{p} → {c}. Since p = {p}, the series of |a_n| "
                     + ("converges." if absolute else "diverges."))
            break
    else:
        st.write("No matching p-series found.")

    g = trig_bound(a)
    if absolute is None and g is not None:
        for p in [sp.Rational(3, 2), 2, 3]:
            c, _ = limit_of(g * n ** p)
            if c is not None and c.is_finite:
                absolute = True
                st.write("**Comparison test:** since |sin| ≤ 1 and |cos| ≤ 1,")
                st.latex(r"|a_n| \le " + sp.latex(g))
                st.write("and the series of the right side converges, so the series of |a_n| converges.")
                break

    st.subheader("4. Integral test on |a_n|")
    by = np.abs(y)
    decreasing = np.all(np.diff(by[count // 4:]) <= 0)
    if not decreasing or a.has(sp.factorial):
        st.write("Not applied: it needs a positive, continuous, decreasing function.")
    else:
        f = b.subs(n, t)
        lower = start + count // 4
        area = sp.integrate(f, (t, lower, sp.oo))
        st.latex(sp.latex(sp.Integral(f, (t, lower, sp.oo))))
        if area == sp.oo:
            absolute = False
            st.write("The integral diverges, so the series of |a_n| diverges.")
        elif known(area) and area.is_finite:
            absolute = True
            st.write(f"The integral is finite (≈ {float(area):.5g}), so the series of |a_n| converges.")
        else:
            st.write("The integral could not be evaluated.")

    leibniz = False
    if alternating:
        st.subheader("5. Leibniz test")
        st.write(f"bₙ = |aₙ| decreasing (computed terms): {'yes' if decreasing else 'no'}")
        st.write(f"bₙ → 0: {'yes' if value == 0 else 'not established'}")
        leibniz = bool(decreasing and value == 0)

    st.subheader("Conclusion")
    if absolute:
        result = ("The series converges absolutely", "#1b5e20")
    elif positive and absolute is False:
        result = ("The series diverges", "#b71c1c")
    elif leibniz and absolute is False:
        result = ("The series converges conditionally", "#1b5e20")
    elif leibniz:
        result = ("The series converges (Leibniz test)", "#1b5e20")
    else:
        result = ("These tests could not decide", "#8a5300")
    st.write(f"**{result[0]}.**")
    detail = ""
    if result[1] == "#1b5e20" and np.isfinite(total[-1]):
        detail = (f"Partial sum up to n = {start + count - 1}: {total[-1]:.6g} "
                  "(an approximation, not the exact sum)")
    announce(result[0], detail, result[1])
    st.caption("Signs and decrease are checked on computed terms only. Prove them in your answer.")


BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"


def curve(name, y, color, x=None, symbol="circle", mode="markers", static=False, kind="scatter"):
    return dict(name=name, y=np.asarray(y, float), color=color, x=x, symbol=symbol,
                mode=mode, static=static, kind=kind)


def play(curves, watch, hlines=(), band=None, xtitle="n", key="th"):
    """Animated plot: the points (or bars) appear from left to right."""
    for c in curves:
        if c["x"] is None:
            c["x"] = np.arange(1, len(c["y"]) + 1)
    first = min(c["x"][0] for c in curves)
    last = max(c["x"][-1] for c in curves)

    def trace(c, upto):
        keep = np.ones(len(c["x"]), bool) if c["static"] else c["x"] <= upto
        if c["kind"] == "bar":
            return go.Bar(x=c["x"][keep], y=c["y"][keep], name=c["name"], width=1,
                          offset=0, marker=dict(color=c["color"], opacity=0.45,
                                                line=dict(color="white", width=1)))
        return go.Scatter(x=c["x"][keep], y=c["y"][keep], name=c["name"], mode=c["mode"],
                          marker=dict(color=c["color"], symbol=c["symbol"], size=8),
                          line=dict(color=c["color"], width=2))

    ends = np.linspace(first, last, int(min(60, last - first + 1)))
    fig = go.Figure([trace(c, last) for c in curves],
                    frames=[go.Frame(data=[trace(c, u) for c in curves]) for u in ends])

    heights = np.concatenate([c["y"] for c in curves] + [[h for h, _ in hlines]])
    if band:
        heights = np.r_[heights, band[0], band[1]]
        fig.add_hrect(y0=band[0], y1=band[1], fillcolor=AQUA, opacity=0.14, line_width=0)
    for value, label in hlines:
        fig.add_hline(y=value, line_dash="dash", line_color="#4b5563", line_width=1.5,
                      annotation_text=label, annotation_position="top right")
    low, high = heights.min(), heights.max()
    if any(c["kind"] == "bar" for c in curves):
        low = min(low, 0)
    pad = 0.12 * (high - low or 1)
    step = dict(frame=dict(duration=110, redraw=True), transition=dict(duration=0),
                fromcurrent=False)
    fig.update_layout(
        height=430, paper_bgcolor="white", plot_bgcolor="white", font=dict(color="#14213d"),
        margin=dict(l=35, r=8, t=55, b=110), showlegend=True,
        legend=dict(orientation="h", x=0, xanchor="left", y=-0.22, yanchor="top"),
        xaxis=dict(title=xtitle, range=[first - 1, last + 1.5], gridcolor="#e5e7eb", fixedrange=True),
        yaxis=dict(range=[low - pad, high + pad], gridcolor="#e5e7eb", zeroline=False, fixedrange=True),
        updatemenus=[dict(type="buttons", direction="left", x=0, y=1.18, xanchor="left",
                          buttons=[
                              dict(label="▶ Play", method="animate", args=[None, step]),
                              dict(label="⏸ Pause", method="animate",
                                   args=[[None], dict(mode="immediate",
                                                      frame=dict(duration=0))])])])
    st.plotly_chart(fig, width="stretch", theme=None, key=key, config=PHONE)
    st.info("**What to watch:** " + watch)


def box(text):
    """Definition / theorem card, in the same style as the Dashboard cards."""
    with st.container(key="defcard"):
        st.markdown(f'<b class="cardtitle">{st.session_state["card_title"]}</b>',
                    unsafe_allow_html=True)
        st.markdown(text)


def proof(text):
    with st.expander("Proof idea"):
        st.markdown(text)


def nat(count):
    return np.arange(1, count + 1, dtype=float)


# ---------------------------------------------------------------- Sequences
def seq_limit():
    box(r"""**Definition (sequence).** A function $a:\mathbb{N}\to\mathbb{R}$, written $(a_n)$.

**Definition (convergent).** $(a_n)$ converges to $L$ if for every $\varepsilon>0$ there is
$N\in\mathbb{N}$ such that $|a_n-L|<\varepsilon$ for all $n\ge N$. We write $a_n\to L$.

**Divergent to $+\infty$:** for every $M>0$ there is $N$ with $a_n>M$ for all $n\ge N$
(similarly for $-\infty$).

**Oscillatory:** neither convergent nor divergent to $\pm\infty$. It oscillates *finitely* if bounded,
and *infinitely* if unbounded.""")
    st.markdown(r"**Example.** $2+\frac{(-1)^n}{n}\to 2$. Given $\varepsilon$, take $N>1/\varepsilon$.")
    k = nat(30)
    play([curve("2 + (−1)ⁿ/n (convergent)", 2 + (-1) ** k / k, BLUE),
          curve("(−1)ⁿ (oscillatory)", (-1) ** k, ORANGE, symbol="diamond"),
          curve("√n (divergent)", np.sqrt(k), AQUA, symbol="square")],
         "only the blue points settle inside the band around 2.",
         hlines=[(2, "L = 2")], band=(1.75, 2.25))


def seq_unique():
    box(r"""**Theorem (uniqueness).** A convergent sequence has exactly one limit.""")
    proof(r"""Suppose $a_n\to L$ and $a_n\to M$ with $L\ne M$. Take $\varepsilon=|L-M|/2$. For large $n$,
$$|L-M|\le|L-a_n|+|a_n-M|<2\varepsilon=|L-M|,$$ a contradiction.""")
    k = nat(30)
    play([curve("aₙ = 1 + (−1)ⁿ/n", 1 + (-1) ** k / k, BLUE)],
         "the tail enters the band about L = 1 and can never also be near M = 1.6.",
         hlines=[(1, "L = 1"), (1.6, "M = 1.6 (not a limit)")], band=(0.75, 1.25))


def seq_bounded():
    box(r"""**Definitions.** $(a_n)$ is *bounded above* if $a_n\le M$ for all $n$, *bounded below* if
$a_n\ge m$ for all $n$, and **bounded** if both hold, i.e. $|a_n|\le K$ for all $n$.
The least upper bound is $\sup a_n$ and the greatest lower bound is $\inf a_n$.

**Theorem.** Every convergent sequence is bounded.

**Caution.** The converse is false: $(-1)^n$ is bounded but not convergent.
An unbounded sequence is never convergent.""")
    proof(r"""Take $\varepsilon=1$. For $n\ge N$, $|a_n|<|L|+1$. The finitely many earlier terms have a
largest absolute value. So $K=\max\{|a_1|,\dots,|a_{N-1}|,|L|+1\}$ bounds every term.""")
    k = nat(30)
    play([curve("1 + 3(−1)ⁿ/n (convergent)", 1 + 3 * (-1) ** k / k, BLUE),
          curve("(−1)ⁿ (bounded only)", (-1) ** k, ORANGE, symbol="diamond")],
         "no point ever crosses the two dashed bounds, but the orange points never settle.",
         hlines=[(2.5, "sup = 2.5"), (-2, "inf = −2")])


def seq_algebra():
    box(r"""**Algebra of limits.** If $a_n\to L$ and $b_n\to M$, then
- $a_n\pm b_n\to L\pm M$ and $k\,a_n\to kL$
- $a_nb_n\to LM$
- $\dfrac{a_n}{b_n}\to\dfrac{L}{M}$, provided $M\ne0$ and $b_n\ne0$
- $|a_n|\to|L|$, and $\sqrt{a_n}\to\sqrt{L}$ when $a_n\ge0$

**Order property.** If $a_n\le b_n$ for all large $n$, then $L\le M$.
(Strict inequality need not survive: $0<1/n$ but the limit is $0$.)""")
    proof(r"""For the sum, make $|a_n-L|<\varepsilon/2$ and $|b_n-M|<\varepsilon/2$, then use the triangle
inequality. For the product, write $a_nb_n-LM=a_n(b_n-M)+M(a_n-L)$ and use that $(a_n)$ is bounded.""")
    op = st.radio("Operation", ["aₙ + bₙ", "aₙ − bₙ", "aₙ bₙ", "aₙ / bₙ"], horizontal=True)
    k = nat(40)
    a, b = 2 + 1 / k, 3 - 2 / k
    c, lim = {"aₙ + bₙ": (a + b, 5), "aₙ − bₙ": (a - b, -1),
              "aₙ bₙ": (a * b, 6), "aₙ / bₙ": (a / b, 2 / 3)}[op]
    play([curve("aₙ = 2 + 1/n → 2", a, BLUE), curve("bₙ = 3 − 2/n → 3", b, ORANGE, symbol="diamond"),
          curve(op, c, AQUA, symbol="square")],
         "the green sequence approaches the same operation applied to the limits 2 and 3.",
         hlines=[(lim, f"limit = {lim:.4g}")])


def seq_bounded_algebra():
    box(r"""**Algebra of bounded sequences.** If $|a_n|\le A$ and $|b_n|\le B$ for all $n$, then
- $|a_n\pm b_n|\le A+B$
- $|k\,a_n|\le |k|A$
- $|a_nb_n|\le AB$
- $a_n/b_n$ is bounded if also $|b_n|\ge\delta>0$ for all $n$

**Theorem (bounded × null).** If $(a_n)$ is bounded and $b_n\to0$, then $a_nb_n\to0$.

**Caution.** $1/n$ is bounded and never zero, yet $1\big/(1/n)=n$ is unbounded.""")
    proof(r"$|a_n\pm b_n|\le|a_n|+|b_n|\le A+B$. For bounded × null, $|a_nb_n|\le A|b_n|\to0$.")
    op = st.radio("Show", ["Sum", "Product", "Bounded × null"], horizontal=True)
    k = nat(60)
    a, b = np.sin(k), np.cos(2 * k)
    c, label, bound = {"Sum": (a + b, "sin n + cos 2n", 2),
                       "Product": (a * b, "sin n · cos 2n", 1),
                       "Bounded × null": (a / k, "sin n · (1/n)", 1)}[op]
    play([curve(label, c, BLUE)], "every point stays between the dashed bounds"
         + (" and is squeezed to 0." if op == "Bounded × null" else "."),
         hlines=[(bound, f"{bound}"), (-bound, f"−{bound}")])


def seq_squeeze():
    box(r"""**Squeeze (sandwich) theorem.** If $a_n\le c_n\le b_n$ for all large $n$ and
$a_n\to L$, $b_n\to L$, then $c_n\to L$.""")
    proof(r"For large $n$, $L-\varepsilon<a_n\le c_n\le b_n<L+\varepsilon$.")
    st.markdown(r"**Example.** $-\frac1n\le\frac{\sin n}{n}\le\frac1n$, so $\frac{\sin n}{n}\to0$.")
    k = nat(50)
    play([curve("1/n", 1 / k, ORANGE, mode="lines"), curve("sin n / n", np.sin(k) / k, BLUE),
          curve("−1/n", -1 / k, AQUA, mode="lines")],
         "the two curves close together and trap the blue points.", hlines=[(0, "L = 0")])


def seq_monotone():
    box(r"""**Definitions.** *Increasing:* $a_{n+1}\ge a_n$. *Decreasing:* $a_{n+1}\le a_n$.
*Monotone:* either of the two.

**Monotone convergence theorem.**
- Increasing and bounded above $\Rightarrow$ converges to $\sup a_n$.
- Decreasing and bounded below $\Rightarrow$ converges to $\inf a_n$.
- Increasing and unbounded $\Rightarrow$ diverges to $+\infty$ (decreasing: to $-\infty$).

So a monotone sequence converges **if and only if** it is bounded.

**How to check monotonicity:** sign of $a_{n+1}-a_n$; or, for positive terms, compare $a_{n+1}/a_n$ with 1;
or the sign of $f'(x)$ where $a_n=f(n)$.""")
    proof(r"""Let $L=\sup a_n$. For $\varepsilon>0$ some $a_N>L-\varepsilon$. Since the sequence increases,
$L-\varepsilon<a_N\le a_n\le L$ for all $n\ge N$.""")
    choice = st.radio("Example", ["aₙ₊₁ = √(2 + aₙ)", "(1 + 1/n)ⁿ", "1/n (decreasing)"], horizontal=True)
    k = nat(30)
    if choice.startswith("aₙ"):
        y = [np.sqrt(2)]
        for _ in range(29):
            y.append(np.sqrt(2 + y[-1]))
        lim, label = 2, "sup = 2"
    elif choice.startswith("("):
        y, lim, label = (1 + 1 / k) ** k, np.e, "sup = e"
    else:
        y, lim, label = 1 / k, 0, "inf = 0"
    play([curve(choice, y, BLUE, mode="lines+markers")],
         "the terms move in one direction only and cannot pass the bound.", hlines=[(lim, label)])


def seq_sub():
    box(r"""**Subsequence.** $(a_{n_k})$ where $n_1<n_2<n_3<\dots$

**Theorems.**
1. If $a_n\to L$, then every subsequence converges to $L$.
2. If two subsequences have different limits, then $(a_n)$ does not converge.
3. If $a_{2n}\to L$ and $a_{2n-1}\to L$, then $a_n\to L$.
4. Every sequence has a monotone subsequence.
5. **Bolzano–Weierstrass:** every bounded sequence has a convergent subsequence.""")
    proof(r"""For 5: by 4 pick a monotone subsequence. It is bounded, so the monotone convergence theorem
applies.""")
    k = nat(40)
    y = (-1) ** k * (1 + 1 / k)
    play([curve("even terms → 1", y[1::2], BLUE, x=k[1::2]),
          curve("odd terms → −1", y[0::2], ORANGE, x=k[0::2], symbol="diamond")],
         "two subsequences head to different limits, so the whole sequence diverges.",
         hlines=[(1, "1"), (-1, "−1")])


def seq_cauchy():
    box(r"""**Definition (Cauchy sequence).** For every $\varepsilon>0$ there is $N$ such that
$|a_m-a_n|<\varepsilon$ for all $m,n\ge N$.

**Theorems.**
1. Every convergent sequence is Cauchy.
2. Every Cauchy sequence is bounded.
3. **Cauchy's general principle:** in $\mathbb{R}$, $(a_n)$ converges $\iff$ it is Cauchy.

The advantage: we can prove convergence **without knowing the limit**.

**Caution.** $a_{n+1}-a_n\to0$ is not enough: $\sqrt n$ satisfies it and diverges.""")
    proof(r"""(1) $|a_m-a_n|\le|a_m-L|+|a_n-L|<\varepsilon$. For the converse: a Cauchy sequence is bounded, so
by Bolzano–Weierstrass a subsequence tends to some $L$, and the Cauchy property pulls all terms to $L$.""")
    k = nat(60)
    H = np.cumsum(1 / np.arange(1, 121.0))
    Q = np.cumsum(1 / np.arange(1, 121.0) ** 2)
    idx = np.arange(1, 61)
    play([curve("aₙ = Σ1/k²  (Cauchy)", Q[2 * idx - 1] - Q[idx - 1], BLUE, x=k),
          curve("aₙ = Σ1/k  (not Cauchy)", H[2 * idx - 1] - H[idx - 1], ORANGE, x=k, symbol="diamond")],
         "the gap |a₂ₙ − aₙ| dies out for Σ1/k² but never drops below 1/2 for the harmonic sums.",
         hlines=[(0.5, "1/2")])


def seq_cauchy_limits():
    box(r"""**Cauchy's first theorem (arithmetic means).** If $a_n\to L$, then
$\dfrac{a_1+a_2+\dots+a_n}{n}\to L$.

**Cauchy's theorem on geometric means.** If $a_n>0$ and $a_n\to L$, then $(a_1a_2\cdots a_n)^{1/n}\to L$.

**Cauchy's second theorem.** If $a_n>0$ and $\dfrac{a_{n+1}}{a_n}\to l$, then $a_n^{1/n}\to l$.

The converses are false: the means of $(-1)^n$ tend to $0$.""")
    proof(r"""Put $b_n=a_n-L\to0$. Split the average of the $b_k$ into a fixed number of early terms
(divided by $n$, so tending to 0) and late terms (each smaller than $\varepsilon$).""")
    k = nat(60)
    a = 2 + 3 * (-1) ** k / np.sqrt(k)
    play([curve("aₙ = 2 + 3(−1)ⁿ/√n", a, BLUE), curve("average of first n terms", np.cumsum(a) / k, ORANGE,
                                                      symbol="diamond")],
         "averaging smooths the oscillation, and both head to 2.", hlines=[(2, "L = 2")])


def seq_tests():
    box(r"""**Ratio test for sequences.** Let $a_n\ne0$ and $\left|\dfrac{a_{n+1}}{a_n}\right|\to l$.
- $l<1 \Rightarrow a_n\to0$
- $l>1 \Rightarrow |a_n|\to\infty$
- $l=1$: no conclusion

**Standard limits**

| Sequence | Limit |
|---|---|
| $r^n,\ \lvert r\rvert<1$ | $0$ |
| $n^{1/n}$ | $1$ |
| $a^{1/n},\ a>0$ | $1$ |
| $(\ln n)/n$ | $0$ |
| $x^n/n!$ | $0$ |
| $(1+x/n)^n$ | $e^x$ |""")
    x = st.slider("x in xⁿ/n!", 1.0, 8.0, 5.0, 0.5)
    k = nat(30)
    play([curve("xⁿ/n!", np.cumprod(x / k), BLUE, mode="lines+markers"),
          curve("ratio x/(n+1)", x / (k + 1), ORANGE, symbol="diamond")],
         "once the ratio falls below 1, the terms start falling towards 0.",
         hlines=[(1, "ratio = 1")] if x < 3 else [])


# ---------------------------------------------------------------- Series
def ser_basic():
    box(r"""**Infinite series.** $\displaystyle\sum_{n=1}^{\infty}a_n=a_1+a_2+a_3+\cdots$,
with partial sums $S_N=a_1+\dots+a_N$.

- **Convergent:** $S_N\to S$ (finite). $S$ is the *sum*.
- **Divergent:** $S_N\to+\infty$ or $-\infty$.
- **Oscillatory:** $S_N$ has no limit and does not tend to $\pm\infty$.""")
    st.markdown(r"**Example.** $\sum \left(\tfrac12\right)^n$: $S_N=1-\left(\tfrac12\right)^N\to1$.")
    k = nat(20)
    a = 0.5 ** k
    play([curve("term aₙ", a, ORANGE, x=k - 0.5, kind="bar"),
          curve("partial sum S_N", np.cumsum(a), BLUE, mode="lines+markers")],
         "each new bar is added to the total, and the total levels off at 1.", hlines=[(1, "S = 1")])


def ser_algebra():
    box(r"""**Algebra of series.** If $\sum a_n=A$ and $\sum b_n=B$, then
$\sum(a_n\pm b_n)=A\pm B$ and $\sum k\,a_n=kA$.

**General properties**
- Adding, removing or changing **finitely many** terms does not affect convergence (the sum may change).
- Convergent $+$ divergent $=$ divergent.
- Divergent $+$ divergent may converge: $a_n=1,\ b_n=-1$.
- In general $\sum a_nb_n\ne AB$.
- A convergent series may be bracketed without changing its sum. Removing brackets is not always safe.

**Cauchy criterion for series:** $\sum a_n$ converges $\iff$ for every $\varepsilon>0$ there is $N$ with
$|a_{m+1}+\dots+a_n|<\varepsilon$ for all $n>m\ge N$.""")
    proof(r"The partial sums of $\sum(a_n+b_n)$ are $A_N+B_N$. Apply the algebra of limits for sequences.")
    k = nat(20)
    A, B = np.cumsum(0.5 ** k), np.cumsum((1 / 3) ** k)
    play([curve("Σ(1/2)ⁿ → 1", A, BLUE), curve("Σ(1/3)ⁿ → 1/2", B, ORANGE, symbol="diamond"),
          curve("Σ[(1/2)ⁿ + (1/3)ⁿ] → 3/2", A + B, AQUA, symbol="square")],
         "the green sums are always blue plus orange.", hlines=[(1.5, "A + B = 3/2")])


def ser_nth():
    box(r"""**Theorem.** If $\sum a_n$ converges, then $a_n\to0$.

**nth-term test for divergence.** If $a_n\not\to0$, then $\sum a_n$ diverges.

**Caution.** $a_n\to0$ does **not** prove convergence: $\sum \frac1n$ diverges.""")
    proof(r"$a_n=S_n-S_{n-1}\to S-S=0$.")
    k = nat(40)
    a = k / (2 * k + 1)
    play([curve("term n/(2n+1)", a, ORANGE, symbol="diamond"),
          curve("partial sum S_N", np.cumsum(a), BLUE)],
         "the terms approach 1/2, not 0, so the sums keep climbing.", hlines=[(0.5, "1/2")])


def ser_standard():
    box(r"""**Geometric series.** $\displaystyle\sum_{n=0}^{\infty}r^n=\frac{1}{1-r}$ if $|r|<1$;
divergent or oscillatory if $|r|\ge1$.

**p-series.** $\displaystyle\sum\frac1{n^p}$ converges $\iff p>1$.

**Cauchy condensation test.** If $a_n\ge0$ is decreasing, then $\sum a_n$ and $\sum 2^ka_{2^k}$
converge or diverge together.""")
    proof(r"""Condensing $1/n^p$ gives $\sum 2^k\cdot 2^{-kp}=\sum\left(2^{1-p}\right)^k$, a geometric series that
converges exactly when $p>1$.""")
    kind = st.radio("Series", ["Geometric", "p-series"], horizontal=True)
    if kind == "Geometric":
        r = st.slider("r", -1.2, 1.2, 0.6, 0.1)
        y = np.cumsum(r ** np.arange(0, 30.0))
        hl = [(1 / (1 - r), "1/(1−r)")] if abs(r) < 0.999 else []
        play([curve("partial sums", y, BLUE, mode="lines+markers")],
             "the sums settle only when |r| < 1.", hlines=hl)
    else:
        p = st.slider("p", 0.5, 3.0, 2.0, 0.1)
        play([curve("partial sums", np.cumsum(1 / nat(60) ** p), BLUE),
              curve("harmonic sums (p = 1)", np.cumsum(1 / nat(60)), ORANGE, symbol="diamond")],
             "compare your p with the slowly diverging harmonic case.")


def ser_positive():
    box(r"""**Positive series:** $a_n\ge0$ for all $n$. Then $(S_N)$ is increasing.

**Fundamental theorem.** A positive series converges $\iff$ its partial sums are bounded above.
Otherwise it diverges to $+\infty$. So it can never oscillate.""")
    proof("Apply the monotone convergence theorem to the increasing sequence of partial sums.")
    k = nat(60)
    play([curve("Σ1/n² (bounded)", np.cumsum(1 / k ** 2), BLUE),
          curve("Σ1/n (unbounded)", np.cumsum(1 / k), ORANGE, symbol="diamond")],
         "the blue sums never pass 2; the orange sums pass every level eventually.",
         hlines=[(2, "bound 2")])


def ser_compare():
    box(r"""**Comparison test.** Let $0\le a_n\le b_n$ for all large $n$.
- $\sum b_n$ converges $\Rightarrow$ $\sum a_n$ converges.
- $\sum a_n$ diverges $\Rightarrow$ $\sum b_n$ diverges.""")
    proof(r"The partial sums of $a_n$ are bounded by those of $b_n$ (plus a constant for the early terms).")
    st.markdown(r"**Example.** $\dfrac1{n^2+1}<\dfrac1{n^2}$, so $\sum\dfrac1{n^2+1}$ converges.")
    k = nat(40)
    play([curve("Σ1/n²  (bigger)", np.cumsum(1 / k ** 2), ORANGE, symbol="diamond"),
          curve("Σ1/(n²+1)  (smaller)", np.cumsum(1 / (k ** 2 + 1)), BLUE)],
         "the smaller series stays under the bigger, convergent one.",
         hlines=[(np.pi ** 2 / 6, "π²/6")])


def ser_limit_compare():
    box(r"""**Limit comparison test.** Let $a_n,b_n>0$ and $\dfrac{a_n}{b_n}\to l$.
- $0<l<\infty$: both converge or both diverge.
- $l=0$ and $\sum b_n$ converges $\Rightarrow$ $\sum a_n$ converges.
- $l=\infty$ and $\sum b_n$ diverges $\Rightarrow$ $\sum a_n$ diverges.""")
    proof(r"For $0<l<\infty$ and large $n$, $\frac l2 b_n<a_n<\frac{3l}2 b_n$. Use the comparison test.")
    st.markdown(r"**Example.** $a_n=\dfrac{2n+1}{n^3+n+3}$, $b_n=\dfrac1{n^2}$. The ratio tends to $2$, so "
                r"$\sum a_n$ converges.")
    k = nat(60)
    play([curve("aₙ / bₙ", (2 * k + 1) * k ** 2 / (k ** 3 + k + 3), BLUE)],
         "the ratio levels off at a finite non-zero number.", hlines=[(2, "l = 2")])


def ser_ratio():
    box(r"""**D'Alembert's ratio test.** Let $a_n>0$ and $\dfrac{a_{n+1}}{a_n}\to l$.
- $l<1$: converges
- $l>1$ (or $\infty$): diverges
- $l=1$: the test fails""")
    proof(r"""If $l<r<1$, then $a_{n+1}<r\,a_n$ for $n\ge N$, so the tail is dominated by a geometric series.""")
    choice = st.radio("Term", ["n/2ⁿ", "2ⁿ/n²", "1/n² (test fails)"], horizontal=True)
    k = nat(40)
    ratio, l = {"n/2ⁿ": ((k + 1) / (2 * k), 0.5), "2ⁿ/n²": (2 * k ** 2 / (k + 1) ** 2, 2),
                "1/n² (test fails)": (k ** 2 / (k + 1) ** 2, 1)}[choice]
    play([curve("aₙ₊₁ / aₙ", ratio, BLUE)], "on which side of 1 does the ratio settle?",
         hlines=[(1, "1")] + ([(l, f"l = {l}")] if l != 1 else []))


def ser_root():
    box(r"""**Cauchy's root test.** Let $a_n\ge0$ and $a_n^{1/n}\to l$.
- $l<1$: converges
- $l>1$: diverges
- $l=1$: the test fails

Use it when $a_n$ is an $n$-th power. It is at least as strong as the ratio test.""")
    proof(r"If $l<r<1$, then $a_n<r^n$ for large $n$. Compare with the geometric series.")
    st.markdown(r"**Example.** $\sum\left(\dfrac{n}{2n+1}\right)^n$: $a_n^{1/n}=\dfrac{n}{2n+1}\to\dfrac12$.")
    k = nat(40)
    play([curve("aₙ^(1/n)", k / (2 * k + 1), BLUE),
          curve("partial sum S_N", np.cumsum((k / (2 * k + 1)) ** k), ORANGE, symbol="diamond")],
         "the root stays below 1 and the sums level off.", hlines=[(0.5, "l = 1/2"), (1, "1")])


def ser_raabe():
    box(r"""**Raabe's test** (when the ratio test gives 1). Let $a_n>0$ and
$n\left(\dfrac{a_n}{a_{n+1}}-1\right)\to l$. Converges if $l>1$, diverges if $l<1$.

**Logarithmic test.** Let $n\ln\dfrac{a_n}{a_{n+1}}\to l$. Converges if $l>1$, diverges if $l<1$.

Both tests fail when $l=1$.""")
    proof(r"Compare $a_n$ with a p-series $1/n^p$, where $p$ lies between $1$ and $l$.")
    st.markdown(r"**Example.** $a_n=\dfrac{1\cdot3\cdots(2n-1)}{2\cdot4\cdots(2n)}\cdot\dfrac1{2n+1}$. "
                r"The ratio tends to 1, but Raabe's limit is $\tfrac32>1$, so the series converges.")
    k = nat(60)
    play([curve("n(aₙ/aₙ₊₁ − 1)", k * (6 * k + 5) / (2 * k + 1) ** 2, BLUE),
          curve("aₙ₊₁/aₙ", (2 * k + 1) ** 2 / ((2 * k + 2) * (2 * k + 3)), ORANGE, symbol="diamond")],
         "the plain ratio creeps to 1, while Raabe's expression settles above 1.",
         hlines=[(1, "1"), (1.5, "3/2")])


def ser_integral():
    box(r"""**Integral test (Cauchy–Maclaurin).** Let $f$ be positive, continuous and decreasing on
$[1,\infty)$ with $a_n=f(n)$. Then
$$\sum_{n=1}^{\infty}a_n \text{ converges} \iff \int_1^{\infty}f(x)\,dx \text{ is finite.}$$""")
    proof(r"""Since $f$ decreases, $f(n+1)\le\int_n^{n+1}f\le f(n)$. Adding,
$$\sum_{n=2}^{N}a_n\le\int_1^N f(x)\,dx\le\sum_{n=1}^{N-1}a_n.$$""")
    choice = st.radio("f(x)", ["1/x²", "1/x", "1/(x ln² x)"], horizontal=True)
    f, start, note = {
        "1/x²": (lambda x: 1 / x ** 2, 1, "the area is finite (= 1), so Σ1/n² converges."),
        "1/x": (lambda x: 1 / x, 1, "the area is ln N, which is unbounded, so Σ1/n diverges."),
        "1/(x ln² x)": (lambda x: 1 / (x * np.log(x) ** 2), 2,
                        "the area from 2 is finite (= 1/ln 2), so the series converges."),
    }[choice]
    k = np.arange(start, start + 15.0)
    x = np.linspace(start, start + 15, 400)
    play([curve("rectangles of height aₙ", f(k), BLUE, x=k, kind="bar"),
          curve("y = f(x)", f(x), ORANGE, x=x, mode="lines", static=True)],
         "the rectangles cover the area under the curve; " + note, xtitle="x")


def ser_leibniz():
    box(r"""**Alternating series:** $\displaystyle\sum(-1)^{n+1}b_n=b_1-b_2+b_3-\cdots,\quad b_n>0$.

**Leibnitz test.** If (i) $b_{n+1}\le b_n$ and (ii) $b_n\to0$, the series converges.

**Error estimate.** $|S-S_N|\le b_{N+1}$.""")
    proof(r"""The even sums $S_{2m}$ increase, the odd sums $S_{2m+1}$ decrease, and
$S_{2m+1}-S_{2m}=b_{2m+1}\to0$. Both reach the same limit.""")
    k = nat(40)
    S = np.cumsum((-1) ** (k + 1) / k)
    play([curve("odd sums (decreasing)", S[0::2], ORANGE, x=k[0::2], symbol="diamond", mode="lines+markers"),
          curve("even sums (increasing)", S[1::2], BLUE, x=k[1::2], mode="lines+markers")],
         "for 1 − 1/2 + 1/3 − … the two sides close in on ln 2.", hlines=[(np.log(2), "ln 2")])


def ser_absolute():
    box(r"""**Absolutely convergent:** $\sum|a_n|$ converges.

**Conditionally convergent:** $\sum a_n$ converges but $\sum|a_n|$ diverges.

**Theorem.** Absolute convergence $\Rightarrow$ convergence. The converse is false.

**Algebra**

| $\sum a_n$ | $\sum b_n$ | $\sum(a_n+b_n)$ |
|---|---|---|
| absolute | absolute | absolute |
| absolute | conditional | conditional |
| conditional | conditional | convergent (absolute or conditional) |

A non-zero multiple $k\sum a_n$ keeps the same type.

**Products.** If $\sum a_n=A$, $\sum b_n=B$ and at least one converges absolutely, the Cauchy product
converges to $AB$ (Mertens).

**Rearrangements.** An absolutely convergent series keeps its sum under any rearrangement (Dirichlet).
A conditionally convergent series can be rearranged to give any real number, or to diverge (Riemann).""")
    proof(r"$0\le a_n+|a_n|\le 2|a_n|$, so $\sum(a_n+|a_n|)$ converges. Subtract $\sum|a_n|$.")
    k = nat(60)
    usual = np.cumsum((-1) ** (k + 1) / k)
    terms_new = []
    for j in range(20):   # two positive terms, then one negative
        terms_new += [1 / (4 * j + 1), 1 / (4 * j + 3), -1 / (2 * j + 2)]
    play([curve("usual order → ln 2", usual, BLUE),
          curve("rearranged → (3/2) ln 2", np.cumsum(terms_new), ORANGE, symbol="diamond")],
         "the same terms in a different order give a different sum.",
         hlines=[(np.log(2), "ln 2"), (1.5 * np.log(2), "1.5 ln 2")])


def ser_dirichlet():
    box(r"""**Dirichlet's test.** $\sum a_nb_n$ converges if the partial sums of $\sum a_n$ are bounded and
$b_n$ decreases to $0$.

**Abel's test.** $\sum a_nb_n$ converges if $\sum a_n$ converges and $(b_n)$ is monotone and bounded.

The Leibnitz test is the case $a_n=(-1)^{n+1}$ of Dirichlet's test.""")
    proof("Use summation by parts (Abel's lemma) and apply the Cauchy criterion.")
    st.markdown(r"**Example.** $\sum\dfrac{\sin n}{n}$ converges (to $\frac{\pi-1}{2}$).")
    k = nat(120)
    play([curve("Σ sin n (bounded)", np.cumsum(np.sin(k)), ORANGE, symbol="diamond"),
          curve("Σ sin n / n", np.cumsum(np.sin(k) / k), BLUE)],
         "bounded sums, damped by 1/n, settle down.", hlines=[((np.pi - 1) / 2, "(π−1)/2")])


def ser_guide():
    box(r"""**Which test should I try?**

| If you see | Try |
|---|---|
| $a_n\not\to0$ | nth-term test (diverges) |
| $r^n$ or $1/n^p$ | geometric or p-series |
| rational or algebraic in $n$ | limit comparison with $1/n^p$ |
| factorials, $c^n$ | ratio test |
| $(\ldots)^n$ | root test |
| ratio gives 1 | Raabe or logarithmic test |
| $\ln n$, easy to integrate | integral test |
| alternating signs | test $\sum\lvert a_n\rvert$ first, then Leibnitz |
| irregular signs | absolute convergence, then Dirichlet or Abel |""")
    k = nat(30)
    play([curve("Σ1/n!", np.cumsum(np.cumprod(1 / k)), BLUE),
          curve("Σ1/n²", np.cumsum(1 / k ** 2), AQUA, symbol="square"),
          curve("Σ1/n", np.cumsum(1 / k), ORANGE, symbol="diamond")],
         "speed matters: 1/n! settles at once, 1/n² slowly, 1/n never.")


SEQ_TOPICS = {
    "1. Sequence, limit, convergent and divergent": seq_limit,
    "2. Uniqueness of the limit": seq_unique,
    "3. Bounded sequences": seq_bounded,
    "4. Algebra of convergent sequences": seq_algebra,
    "5. Algebra of bounded sequences": seq_bounded_algebra,
    "6. Squeeze theorem": seq_squeeze,
    "7. Monotone sequences": seq_monotone,
    "8. Subsequences and Bolzano–Weierstrass": seq_sub,
    "9. Cauchy sequences": seq_cauchy,
    "10. Cauchy's theorems on limits": seq_cauchy_limits,
    "11. Ratio test and standard limits": seq_tests,
}
SER_TOPICS = {
    "1. Infinite series and partial sums": ser_basic,
    "2. Algebra and properties of series": ser_algebra,
    "3. nth-term test": ser_nth,
    "4. Geometric series and p-series": ser_standard,
    "5. Positive term series": ser_positive,
    "6. Comparison test": ser_compare,
    "7. Limit comparison test": ser_limit_compare,
    "8. D'Alembert's ratio test": ser_ratio,
    "9. Cauchy's root test": ser_root,
    "10. Raabe's and logarithmic tests": ser_raabe,
    "11. Integral test": ser_integral,
    "12. Alternating series and Leibnitz test": ser_leibniz,
    "13. Absolute and conditional convergence": ser_absolute,
    "14. Dirichlet's and Abel's tests": ser_dirichlet,
    "15. Which test to use": ser_guide,
}


def theory_page():
    symbols = "".join(f'<span class="sym" style="animation-delay:{i * .18:.2f}s">{x}</span>'
                      for i, x in enumerate(["(aₙ)", "→", "L", "∑", "aₙ", "∫", "sup",
                                             "inf", "|r|", "&lt;", "1", "∎"]))
    st.markdown('<div class="plate"><h1>The Road to Convergence</h1>'
                f'<p>Theory of Sequences and Series</p><div>{symbols}</div></div>',
                unsafe_allow_html=True)

    section = st.radio("Part", ["📈 Sequences", "➕ Series"], horizontal=True)
    is_seq = section.endswith("Sequences")
    color = "#6a1b9a" if is_seq else "#00695c"
    st.markdown(f"""<style>
    .st-key-defcard {{background:rgba(255,255,255,.85); border-radius:14px; padding:.9rem 1.1rem;
      border-top:5px solid {color}; box-shadow:0 6px 20px rgba(15,23,42,.08);}}
    [data-testid="stMain"] .cardtitle {{color:{color}; font-size:1.2rem;}}
    [data-testid="stMain"] :is(td, th, summary) {{color:#14213d;}}
    [data-testid="stExpander"] details {{background:rgba(255,255,255,.7); border-radius:12px;}}
    </style>""", unsafe_allow_html=True)

    topics = SEQ_TOPICS if is_seq else SER_TOPICS
    name = st.selectbox("Topic", list(topics), key="topic" + section)
    st.session_state["card_title"] = name.split(". ", 1)[1]
    topics[name]()


if st.session_state.get("page", "Dashboard") == "AI tutor":
    st.markdown("""
<style>
.banner {background:linear-gradient(270deg,#6A1B9A,#1565C0,#00796B,#C2410C);
  background-size:400% 400%; animation:flow 10s ease infinite; padding:1.2rem;
  border-radius:16px; text-align:center; color:white; margin-bottom:1rem;}
.banner h1 {color:white; margin:0; padding:0;}
.term {display:inline-block; margin:0 .5rem; font-size:1.3rem; animation:wave 2s ease-in-out infinite;}
@keyframes flow {0%,100% {background-position:0% 50%} 50% {background-position:100% 50%}}
@keyframes wave {0%,100% {transform:translateY(0)} 50% {transform:translateY(-8px)}}
</style>
<div class="banner"><h1>∑ Sequences and Series Tutor</h1>
<span class="term">1</span>+<span class="term" style="animation-delay:.2s">½</span>+
<span class="term" style="animation-delay:.4s">¼</span>+<span class="term" style="animation-delay:.6s">⅛</span>+
<span class="term" style="animation-delay:.8s">⋯</span>= <span class="term" style="animation-delay:1s">2</span></div>
""", unsafe_allow_html=True)


DASH_STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Dancing+Script:wght@700&display=swap');
[data-testid="stAppViewContainer"] {
  background-color:#fbfcff;
  background-image:url("MATH_BG"),
    linear-gradient(rgba(37,99,235,.10) 1px,transparent 1px),
    linear-gradient(90deg,rgba(37,99,235,.10) 1px,transparent 1px);
  background-size:360px 360px,24px 24px,24px 24px;}
[data-testid="stHeader"] {background:transparent;}
[data-testid="stMain"] :is(h1,h2,h3,h4,p,li,label,.katex,[data-testid="stMetricValue"]) {color:#14213d;}
[data-testid="stMain"] button[role="tab"] p {font-weight:600;}
.plate {position:relative; overflow:hidden; border-radius:18px; padding:1.4rem 1rem 1.2rem;
  margin-bottom:1rem; text-align:center; background-size:400% 400%;
  background-image:linear-gradient(270deg,#4a148c,#0d47a1,#00695c,#ad1457);
  animation:dashbg 12s ease infinite; box-shadow:0 10px 30px rgba(49,27,146,.3);}
[data-testid="stMain"] .plate :is(h1,p,span) {color:#fff;}
.plate h1 {margin:0; padding:0 0 .4rem;}
.plate p {font-size:1.15rem; margin:.2rem 0;}
.sym {display:inline-block; margin:0 .65rem; font-size:1.7rem; animation:bob 2.4s ease-in-out infinite;}
.defcard {background:rgba(255,255,255,.85); border-radius:14px; padding:.8rem 1.1rem;
  margin-bottom:.5rem; border-top:5px solid var(--c);}
.defcard b {color:var(--c); font-size:1.1rem;}
@keyframes dashbg {0%,100% {background-position:0% 50%} 50% {background-position:100% 50%}}
@keyframes bob {0%,100% {transform:translateY(0)} 50% {transform:translateY(-7px)}}
@media (prefers-reduced-motion: reduce) {
  .sym, .plate, .banner, .term {animation:none !important;}}
[data-testid="stMainBlockContainer"] {background:rgba(255,255,255,.72);}
[data-testid="stMain"] .banner :is(h1,span) {color:#fff;}
.katex-display {overflow-x:auto; overflow-y:hidden; padding:.35rem 0;}
.katex-display > .katex {white-space:nowrap;}
[data-testid="stMarkdownContainer"] {overflow-wrap:anywhere;}
[data-testid="stMarkdownContainer"] table {display:block; max-width:100%; overflow-x:auto;}
[data-testid="stMarkdownContainer"] .katex {max-width:100%; overflow-x:auto; overflow-y:hidden;
  vertical-align:middle;}
@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"] {padding:3.5rem .7rem 2rem;}
  .plate {padding:1rem .5rem;}
  .plate h1, .banner h1 {font-size:1.5rem;}
  .plate p {font-size:.95rem;}
  .sym {font-size:1.2rem; margin:0 .3rem;}
  .term {font-size:1rem; margin:0 .15rem;}
  .defcard {padding:.7rem .8rem;}
  [data-testid="stMain"] .katex {font-size:1em;}}
.credit {text-align:center; margin:2rem 0 .5rem; font-family:'Dancing Script',cursive;
  font-size:1.6rem; line-height:1.5; color:#4a148c;}
</style>
"""

# name: (n-th term as a function of the array k, limit or None, explanation)
SEQUENCES = {
    "aₙ = 1/n": (lambda k: 1 / k, 0.0, "The terms shrink towards 0."),
    "aₙ = n/(n+1)": (lambda k: k / (k + 1), 1.0, "The terms increase towards 1."),
    "aₙ = 1 + (−1)ⁿ/n": (lambda k: 1 + (-1.0) ** k / k, 1.0,
                         "The terms jump on both sides of 1, closer each time."),
    "aₙ = sin(n)/n": (lambda k: np.sin(k) / k, 0.0, "Squeeze theorem: |aₙ| ≤ 1/n."),
    "aₙ = (1 + 1/n)ⁿ": (lambda k: (1 + 1 / k) ** k, np.e, "The limit is the number e."),
    "aₙ = n^(1/n)": (lambda k: k ** (1 / k), 1.0, "The terms rise at first, then fall slowly to 1."),
    "aₙ = (2n² + 1)/(n² + 3)": (lambda k: (2 * k ** 2 + 1) / (k ** 2 + 3), 2.0,
                                "The ratio of the leading coefficients is 2."),
    "aₙ = (−1)ⁿ": (lambda k: (-1.0) ** k, None,
                   "The terms gather at TWO points, −1 and 1, so there is no single limit."),
    "aₙ = √n": (np.sqrt, None, "The terms grow without bound."),
}

# name: (n-th term, sum or None, explanation)
SERIES = {
    "Σ (1/2)ⁿ (geometric)": (lambda k: 0.5 ** k, 1.0, "Geometric series with |r| < 1."),
    "Σ 1/(n(n+1)) (telescoping)": (lambda k: 1 / (k * (k + 1)), 1.0, "Here S_N = 1 − 1/(N+1)."),
    "Σ 1/n² (p-series)": (lambda k: 1 / k ** 2, np.pi ** 2 / 6, "p = 2 > 1. The sum is π²/6."),
    "Σ 1/(n−1)!": (lambda k: np.cumprod(np.r_[1.0, 1 / k[:-1]]), np.e, "The sum is e."),
    "Σ n/2ⁿ": (lambda k: k * 0.5 ** k, 2.0, "The ratio test gives 1/2 < 1."),
    "Σ (−1)ⁿ⁺¹/n (alternating)": (lambda k: (-1.0) ** (k + 1) / k, np.log(2),
                                  "Converges conditionally to ln 2."),
    "Σ (−1)ⁿ⁺¹/(2n−1) (Leibniz)": (lambda k: (-1.0) ** (k + 1) / (2 * k - 1), np.pi / 4,
                                   "The sum is π/4."),
    "Σ 1/n (harmonic)": (lambda k: 1 / k, None,
                         "aₙ → 0, yet S_N grows without bound. aₙ → 0 is necessary, not sufficient."),
    "Σ (−1)ⁿ⁺¹ (Grandi)": (lambda k: (-1.0) ** (k + 1), None,
                           "S_N switches between 1 and 0 for ever."),
}

INSIDE, OUTSIDE = "#2a78d6", "#eb6834"


def animate(y, limit, eps, symbol):
    """Left: points against n. Right: the same points dropped onto one vertical line."""
    count = len(y)
    x = np.arange(1, count + 1)
    inside = np.zeros(count, bool) if limit is None else np.abs(y - limit) < eps - 1e-12
    colors = np.where(inside, INSIDE, OUTSIDE if limit is not None else INSIDE)
    shapes = np.where(inside | (limit is None), "circle", "diamond")

    def traces(k):
        hover = "n=%{customdata}<br>value=%{y:.6g}<extra></extra>"
        marker = dict(color=colors[:k], symbol=shapes[:k], size=8)
        return [go.Scatter(x=x[:k], y=y[:k], customdata=x[:k], mode="markers",
                           marker=marker, hovertemplate=hover),
                go.Scatter(x=np.zeros(k), y=y[:k], customdata=x[:k], mode="markers",
                           marker=dict(marker, size=12, opacity=0.35), hovertemplate=hover)]

    ends = list(range(1, 11)) + list(range(10 + max(1, count // 60), count, max(1, count // 60)))
    ends.append(count)
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, column_widths=[0.82, 0.18],
                        horizontal_spacing=0.03,
                        subplot_titles=(f"{symbol} against n", "Cluster"))
    for col, trace in enumerate(traces(count), start=1):
        fig.add_trace(trace, row=1, col=col)
    fig.frames = [go.Frame(data=traces(k), traces=[0, 1], name=str(k)) for k in ends]

    low, high = y.min(), y.max()
    if limit is not None:
        low, high = min(low, limit - eps), max(high, limit + eps)
        fig.add_hrect(y0=limit - eps, y1=limit + eps, fillcolor="#1baf7a", opacity=0.14,
                      line_width=0, row="all", col="all")
        fig.add_hline(y=limit, line_color="#14213d", line_width=1.5, row="all", col="all")
    pad = 0.08 * (high - low or 1)
    fig.update_yaxes(range=[low - pad, high + pad], gridcolor="#e5e7eb", zeroline=False)
    fig.update_xaxes(range=[0, count + 1], title="n", gridcolor="#e5e7eb", row=1, col=1)
    fig.update_xaxes(range=[-1, 1], showticklabels=False, showgrid=False, zeroline=False,
                     row=1, col=2)

    play = dict(frame=dict(duration=90, redraw=False), transition=dict(duration=0),
                fromcurrent=False)
    fig.update_layout(
        height=470, showlegend=False, paper_bgcolor="white", plot_bgcolor="white",
        font=dict(color="#14213d"), margin=dict(l=35, r=8, t=90, b=45),
        updatemenus=[dict(type="buttons", direction="left", x=0, y=1.27, xanchor="left",
                          buttons=[
                              dict(label="▶ Play", method="animate", args=[None, play]),
                              dict(label="⏸ Pause", method="animate",
                                   args=[[None], dict(mode="immediate",
                                                      frame=dict(duration=0))])])])
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    st.plotly_chart(fig, width="stretch", theme=None, config=PHONE)


def explore(table, key, is_series):
    choice = st.selectbox("Choose an example", list(table), key=key)
    term, limit, note = table[choice]
    c1, c2 = st.columns(2)
    eps = c1.slider("ε (half-width of the green band)", 0.01, 0.5, 0.1, 0.01, key=key + "eps")
    count = c2.slider("Number of terms shown", 20, 500, 100, 10, key=key + "count")

    # Search far beyond the plot, so that the reported N does not depend on the slider.
    k = np.arange(1, 100001, dtype=float)
    values = np.cumsum(term(k)) if is_series else term(k)
    symbol, name = ("S<sub>N</sub>", "sum S") if is_series else ("aₙ", "limit L")

    if limit is None:
        st.error(f"**Divergent.** {note}")
    else:
        st.success(f"**Convergent**, {name} = {limit:.6g}. {note}")
        outside = np.nonzero(np.abs(values - limit) >= eps - 1e-12)[0]
        N = int(outside[-1]) + 2 if outside.size else 1
        st.markdown(f"**For ε = {eps:g}:** every {'$S_N$' if is_series else symbol} from **{'N' if is_series else 'n'} = {N}** "
                    f"onwards lies inside the band. Only **{N - 1}** points lie outside it."
                    + (" Increase the number of terms to see them settle." if N > count else ""))
    animate(values[:count], limit, eps, symbol)
    if limit is not None:
        st.caption("Orange diamonds are outside the band, blue circles are inside it. "
                   "Press ▶ Play, then make ε smaller: N becomes larger, but it always exists.")


def dashboard():
    symbols = "".join(f'<span class="sym" style="animation-delay:{i * .18:.2f}s">{s}</span>'
                      for i, s in enumerate(["∀", "ε", "&gt;", "0", "∃", "N", "∈", "ℕ",
                                             "∑", "∞", "→", "lim"]))
    st.markdown(f'<div class="plate"><h1>Sequences and Series</h1><div>{symbols}</div>'
                '<p>∀ε &gt; 0 ∃N ∈ ℕ : n ≥ N ⇒ |aₙ − L| &lt; ε</p>'
                '<p>∑ₙ₌₁<sup>∞</sup> aₙ = lim<sub>N→∞</sub> S<sub>N</sub></p></div>',
                unsafe_allow_html=True)

    left, right = st.columns(2)
    with left:
        st.markdown('<div class="defcard" style="--c:#6a1b9a"><b>Sequence</b><br>'
                    'An ordered list of numbers, one for each natural number n. '
                    'Formally, it is a function a : ℕ → ℝ, and aₙ is its n-th term.</div>',
                    unsafe_allow_html=True)
        st.latex(r"(a_n) = a_1,\ a_2,\ a_3,\ \dots,\ a_n,\ \dots")
    with right:
        st.markdown('<div class="defcard" style="--c:#00695c"><b>Series</b><br>'
                    'The sum of the terms of a sequence, taken in order. '
                    'Its meaning is given by the partial sums S<sub>N</sub>.</div>',
                    unsafe_allow_html=True)
        st.latex(r"\sum_{n=1}^{\infty} a_n, \qquad S_N = a_1 + a_2 + \dots + a_N")

    st.markdown("### What does *convergent* mean?")
    st.markdown("Choose a small distance ε around a number L. If, **after some stage N, all the "
                "remaining terms stay within ε of L**, and this can be done for every ε > 0, "
                "the sequence **converges** to L. In the graph, the points accumulate at one level.")
    st.latex(r"\lim_{n\to\infty} a_n = L \iff \forall\varepsilon>0\ \exists N\in\mathbb{N}:"
             r"\ n\ge N \implies |a_n-L|<\varepsilon")
    st.markdown("A series **converges** to S when its **partial sums** $S_N$, as a sequence, "
                "converge to S. So watch the partial sums, not the individual terms.")

    tab1, tab2 = st.tabs(["🎯 Sequences", "🪜 Series (partial sums)"])
    with tab1:
        explore(SEQUENCES, "seq", False)
    with tab2:
        explore(SERIES, "ser", True)


def ai_tutor_page(provider, api_key, model):
    st.subheader("AI analysis tutor (any formula)")
    mode = st.radio("Mode", ["Sequence (a_n)", "Infinite series (Σ a_n)"], horizontal=True)
    formula = st.text_input("Enter any formula in n", value="(n**2 + 1) / (2*n**2 - n + 3)")
    question = st.text_area(
        "Ask anything (proof sketch, right convergence test, ε-N bound, edge cases)",
        value="Which convergence test is cleanest here, and what are the main pitfalls?",
    )
    if st.button("Ask AI", type="primary"):
        system = (
            "You are a clear calculus and real analysis tutor. Use LaTeX math ($...$ and $$...$$). "
            "Handle any expression in n generally; note any domain or edge-case assumptions explicitly."
        )
        prompt = f"Mode: {mode}\nFormula: a_n = {formula}\nQuestion: {question}"
        with st.spinner(f"Querying {provider}..."):
            reply = llm_explain(provider, api_key, model, prompt, system)
        render_llm_reply(reply)


def math_background():
    """A repeating SVG tile of coloured maths symbols."""
    items = [("∑", 30, 60, 46, "#6a1b9a", -12), ("π", 150, 40, 36, "#00695c", 10),
             ("∫", 270, 75, 54, "#c2410c", 8), ("∞", 70, 160, 44, "#1565c0", -8),
             ("√x", 200, 140, 32, "#ad1457", 12), ("lim", 300, 190, 28, "#2e7d32", -10),
             ("ε", 25, 265, 40, "#c2410c", 14), ("∀", 130, 240, 34, "#1565c0", -15),
             ("aₙ", 235, 265, 34, "#6a1b9a", 6), ("∂", 320, 310, 40, "#00695c", -6),
             ("Δ", 80, 335, 32, "#ad1457", 9), ("∃", 180, 345, 30, "#2e7d32", -9)]
    text = "".join(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" opacity=".22" '
                   f'font-family="serif" transform="rotate({r} {x} {y})">{ch}</text>'
                   for ch, x, y, size, c, r in items)
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="360" height="360">{text}</svg>'
    return "data:image/svg+xml," + urllib.parse.quote(svg)


st.markdown(DASH_STYLE.replace("MATH_BG", math_background()), unsafe_allow_html=True)

with st.sidebar:
    page = st.radio("Section", ["Dashboard", "Theory", "Sequences", "Infinite series", "AI tutor"], key="page")
    st.divider()
    llm_provider = st.selectbox("AI provider (open-weight models)", list(PROVIDERS))
    llm_model = st.text_input("Model", PROVIDERS[llm_provider][1], key="model" + llm_provider)
    llm_api_key = st.text_input("API key (optional if saved in secrets)", type="password",
                                key="key" + llm_provider)

if page == "Dashboard":
    dashboard()
elif page == "Theory":
    theory_page()
elif page == "AI tutor":
    ai_tutor_page(llm_provider, llm_api_key, llm_model)
else:
    is_seq = page == "Sequences"
    tint = "#fff8f3" if is_seq else "#f2fbfc"
    plate = "#bf360c,#ad1457,#6a1b9a" if is_seq else "#01579b,#00695c,#283593"
    st.markdown(f"""<style>
    [data-testid="stAppViewContainer"] {{background-color:{tint};}}
    .plate {{background-image:linear-gradient(270deg,{plate});}}
    </style>""", unsafe_allow_html=True)
    title, subtitle = (("Give me a sequence",
                        "and I will find its limit, if it exists") if is_seq else
                       ("Give me a series",
                        "and I will tell you whether it converges"))
    st.markdown(f'<div class="plate"><h1>{title}</h1><p>{subtitle}</p></div>',
                unsafe_allow_html=True)

    if is_seq:
        examples = ["(1+1/n)^n", "n^(1/n)", "sin(n)/n", "(-1)^n", "factorial(n)/n^n", "sqrt(n)"]
    else:
        examples = ["1/n^2", "1/n", "(-1)^(n+1)/n", "n/2^n", "sin(n)/n^2", "1/(n*ln(n)^2)"]
    box_key, pick_key = page + "formula", page + "pick"

    def use_example():
        if st.session_state[pick_key]:
            st.session_state[box_key] = st.session_state[pick_key]

    text = st.text_input("Type your aₙ here", key=box_key,
                         placeholder="for example (2n^2+1)/(n^2+3), then press Enter")
    st.pills("Or try one of these", examples, key=pick_key, on_change=use_example)
    first = 2 if re.search(r"ln|log", text) else 1
    start = st.sidebar.number_input("Start at n =", 1, 100, first, key=f"{page}start{first}")
    count = st.sidebar.slider("Number of terms", 50, 500, 200)
    if text.strip():
        try:
            a = parse(text)
            st.latex("a_n = " + sp.latex(a))
            with st.spinner("Working..."):
                (sequence_page if is_seq else series_page)(a, int(start), count)
            if st.button("Explain this formula with AI"):
                sym_lim, _ = limit_of(a)
                prompt = (
                    f"Analyze {'sequence' if is_seq else 'series'} with general term a_n = {text} "
                    f"(SymPy LaTeX: {sp.latex(a)}, starting at n={int(start)}, symbolic limit hint: {sym_lim}). "
                    "Give a concise, rigorous explanation with LaTeX symbols."
                )
                with st.spinner(f"Asking {llm_provider}..."):
                    reply = llm_explain(
                        llm_provider,
                        llm_api_key,
                        llm_model,
                        prompt,
                        "You are a precise real analysis tutor. Use LaTeX symbols clearly.",
                    )
                render_llm_reply(reply)
        except Exception as err:
            st.error("This could not be calculated.")
            st.caption(str(err))

if page == "Dashboard":
    st.markdown('<div class="credit">✨ Imagined by Dr. Wajid Shaikh ✨<br>'
                'where one idea and a helping hand from AI converge ∎</div>',
                unsafe_allow_html=True)
