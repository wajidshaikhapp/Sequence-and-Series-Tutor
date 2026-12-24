import json
import re
import urllib.error
import urllib.request

import mpmath as mp
import numpy as np
import plotly.graph_objects as go
import streamlit as st
import sympy as sp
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


def graph(x, series):
    fig = go.Figure()
    for (name, y), color in zip(series, ["#E4572E", "#1F77D0"]):
        fig.add_trace(go.Scatter(x=x, y=y, name=name, mode="markers",
                                 marker=dict(color=color, size=7)))
    fig.update_layout(xaxis_title="n", height=420, legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")


def llm_explain(provider, base_url, api_key, model, prompt, system, timeout=120):
    provider = (provider or "Ollama (local)").strip()
    try:
        if provider == "Ollama (local)":
            url = base_url.rstrip("/") + "/api/chat"
            payload = {
                "model": model,
                "stream": False,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
            }
            headers = {"Content-Type": "application/json"}
        elif provider == "Google AI Studio (Gemini API)":
            if not api_key.strip():
                return "__LLM_ERR__:Enter a Gemini API key from Google AI Studio."
            model_name = (model or "gemini-3.8-flash").strip()
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model_name}:generateContent"
            )
            payload = {
                "system_instruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            }
            headers = {
                "Content-Type": "application/json",
                "x-goog-api-key": api_key.strip(),
            }
        else:
            if not api_key.strip():
                return "__LLM_ERR__:Enter an API key in the sidebar for cloud providers."
            endpoint_map = {
                "Groq (free tier)": "https://api.groq.com/openai/v1/chat/completions",
                "OpenRouter (free)": "https://openrouter.ai/api/v1/chat/completions",
            }
            url = (
                base_url.strip().rstrip("/")
                if base_url.strip() and "localhost" not in base_url
                else endpoint_map[provider]
            )
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
            }
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key.strip()}",
            }

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        if provider == "Ollama (local)":
            text_out = data.get("message", {}).get("content", "").strip()
        elif provider == "Google AI Studio (Gemini API)":
            candidates = data.get("candidates") or []
            parts = (
                (candidates[0].get("content") or {}).get("parts") or []
                if candidates
                else []
            )
            text_out = "".join(p.get("text", "") for p in parts).strip()
        else:
            choices = data.get("choices") or []
            text_out = (choices[0].get("message", {}).get("content", "") if choices else "").strip()
        return text_out or None
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError, KeyError) as err:
        return f"__LLM_ERR__:{err}"


def render_llm_reply(reply):
    if reply and not reply.startswith(("__OLLAMA_ERR__:", "__LLM_ERR__:")):
        st.markdown(reply)
    else:
        st.warning("LLM did not respond.")
        if reply:
            detail = reply.removeprefix("__OLLAMA_ERR__:").removeprefix("__LLM_ERR__:")
            st.caption(detail)


def sequence_page(a, start, count):
    y = terms(a, sp.srepr(a), start, count)
    x = np.arange(start, start + count)
    value, split = limit_of(a)
    st.subheader("Limit")
    if split:
        st.error(f"Diverges: even terms tend to {split[0]}, odd terms tend to {split[1]}.")
    elif value is None:
        st.warning("The limit could not be decided symbolically. Study the graph.")
    elif value.is_finite:
        st.success("The sequence converges.")
        st.latex(r"\lim_{n\to\infty} a_n = " + sp.latex(value))
    else:
        st.error(f"The sequence diverges to {value}.")
    graph(x, [("a_n", y)])

    st.subheader("Monotone and bounded (numerical evidence)")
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
        st.write(f"They lie between {np.nanmin(y):.5g} and {np.nanmax(y):.5g}.")

    st.subheader("Cauchy criterion")
    st.latex(r"\forall\varepsilon>0\ \exists N:\ |a_m-a_n|<\varepsilon\ \text{for all } m,n\ge N")
    eps = st.select_slider("ε", [0.5, 0.1, 0.05, 0.01, 0.005, 0.001], 0.05)
    good = next((i for i in range(count // 2) if np.isfinite(y[i:]).all()
                 and np.ptp(y[i:]) < eps), None)
    if good is None:
        st.write("No suitable N appears in the first half of the computed terms. Try more terms.")
    else:
        st.write(f"Among the computed terms, N = {good + start} works.")
    st.caption("A finite list of terms illustrates the definition but cannot prove it.")


def series_page(a, start, count):
    y = terms(a, sp.srepr(a), start, count)
    x = np.arange(start, start + count)
    if not np.isfinite(y).all():
        raise ValueError("Some terms are undefined or too large. Change the starting n.")
    graph(x, [("terms a_n", y), ("partial sums S_n", np.cumsum(y))])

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
        return
    st.write("a_n → 0, so this test is inconclusive." if value == 0
             else "The limit of a_n could not be found.")

    absolute = None  # does the series of |a_n| converge?
    st.subheader("2. Ratio and root tests on |a_n|")
    for label, expr in [("Ratio", sp.combsimp(b.subs(n, n + 1) / b)), ("Root", b ** (1 / n))]:
        L, _ = limit_of(expr)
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
        st.success("The series converges absolutely.")
    elif positive and absolute is False:
        st.error("The series diverges.")
    elif leibniz and absolute is False:
        st.success("The series converges conditionally.")
    elif leibniz:
        st.success("The series converges by the Leibniz test. Absolute convergence is undecided.")
    else:
        st.warning("These tests could not decide.")
    st.caption("Signs and decrease are checked on computed terms only. Prove them in your answer.")


THEORY_CARDS = [
    (
        "Definition — Limit of a sequence",
        r"\lim_{n\to\infty} a_n = L \iff \forall \varepsilon > 0,\; \exists N \in \mathbb{N} \text{ such that } \forall n \ge N,\; |a_n - L| < \varepsilon",
        "Every ε-neighbourhood of L eventually traps the tail of (a_n).",
        "#1565C0",
    ),
    (
        "Uniqueness, boundedness & arithmetic",
        r"\lim_{n\to\infty}(a_n + b_n) = L + M, \quad \lim_{n\to\infty}(a_n b_n) = LM, \quad \lim_{n\to\infty}\frac{a_n}{b_n} = \frac{L}{M}\;(M\neq 0)",
        "Limits are unique, convergent sequences are bounded, and subsequences share the same limit.",
        "#00796B",
    ),
    (
        "Squeeze theorem",
        r"a_n \le c_n \le b_n \text{ and } \lim_{n\to\infty} a_n = \lim_{n\to\infty} b_n = L \implies \lim_{n\to\infty} c_n = L",
        "Bounding a sequence between two sequences with a common limit forces convergence.",
        "#6A1B9A",
    ),
    (
        "Monotone convergence & Cauchy criterion",
        r"(a_n)\text{ monotone and bounded} \iff \text{convergent} \iff \forall\varepsilon>0\;\exists N:\; m,n\ge N \implies |a_m-a_n|<\varepsilon",
        "Completeness of ℝ: Cauchy sequences converge without needing L in advance.",
        "#C2410C",
    ),
    (
        "Series, geometric & p-series",
        r"S_N = \sum_{n=1}^{N} a_n, \quad \sum_{n=0}^{\infty} r^n = \frac{1}{1-r}\;(|r|<1), \quad \sum_{n=1}^{\infty} \frac{1}{n^p} < \infty \iff p > 1",
        "A series converges iff its partial sum sequence (S_N) converges.",
        "#0277BD",
    ),
    (
        "Comparison, ratio, root & Leibniz tests",
        r"0 \le a_n \le b_n,\; \sum b_n < \infty \implies \sum a_n < \infty; \qquad \sum_{n=1}^{\infty}(-1)^{n-1}b_n \text{ converges if } b_n \downarrow 0",
        "Use direct/limit comparison when ratio or root tests give L = 1; check absolute vs. conditional convergence.",
        "#2E7D32",
    ),
]


def theory_page():
    st.markdown(
        """
        <style>
        .math-card {
            background: rgba(255,255,255,0.88);
            border-radius: 14px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 6px 20px rgba(15,23,42,0.06);
            animation: cardFloat 4.5s ease-in-out infinite;
        }
        .math-card-title { font-weight: 700; font-size: 1.02rem; margin-bottom: 0.35rem; }
        .math-card-note { color: #334155; font-size: 0.92rem; }
        @keyframes cardFloat {
            0%, 100% { transform: translateY(0px); }
            50% { transform: translateY(-3px); }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    for title, eq, note, accent in THEORY_CARDS:
        st.markdown(
            f'<div class="math-card" style="border-left:5px solid {accent};">'
            f'<div class="math-card-title" style="color:{accent};">{title}</div>'
            f'<div class="math-card-note">{note}</div></div>',
            unsafe_allow_html=True,
        )
        st.latex(eq)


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


def animate(x, y, color, name, yrange, hlines):
    """Reveal the points one step at a time when Play is pressed."""
    def trace(k):
        return go.Scatter(x=x[:k], y=y[:k], mode="lines+markers", name=name,
                          line=dict(color=color, width=2), marker=dict(size=9))
    fig = go.Figure([trace(len(x))], frames=[go.Frame(data=[trace(k)])
                                           for k in range(1, len(x) + 1)])
    for value, dash, label in hlines:
        fig.add_hline(y=value, line_dash=dash, annotation_text=label)
    step = dict(frame=dict(duration=120, redraw=False), transition=dict(duration=0))
    fig.update_layout(height=430, xaxis=dict(title="n", range=[0, len(x) + 1]),
                      yaxis=dict(range=yrange), updatemenus=[dict(
                          type="buttons", direction="left", x=0, y=1.15, buttons=[
                              dict(label="▶ Play", method="animate", args=[None, step]),
                              dict(label="⏸ Pause", method="animate",
                                   args=[[None], dict(mode="immediate")])])])
    st.plotly_chart(fig, width="stretch")


def dashboard():
    k = np.arange(1, 61)
    tab1, tab2 = st.tabs(["🎯 Sequence convergence", "🪜 Partial sums"])
    with tab1:
        choice = st.selectbox("Sequence", ["1 + (-1)ⁿ/n", "n/(n+1)", "(1 + 1/n)ⁿ", "sin(n)/n"])
        eps = st.slider("ε (half-width of the band)", 0.02, 0.5, 0.1, 0.01)
        y, L = {"1 + (-1)ⁿ/n": (1 + (-1.0) ** k / k, 1.0),
                "n/(n+1)": (k / (k + 1), 1.0),
                "(1 + 1/n)ⁿ": ((1 + 1 / k) ** k, np.e),
                "sin(n)/n": (np.sin(k) / k, 0.0)}[choice]
        outside = np.nonzero(np.abs(y - L) >= eps)[0]
        N = int(outside[-1]) + 2 if outside.size else 1
        c1, c2 = st.columns(2)
        c1.metric("Limit L", f"{L:.5g}")
        c2.metric("Stays in the band from N =", N if N <= 60 else "beyond 60")
        animate(k, y, "#E4572E", "aₙ", [min(y.min(), L - eps) - 0.1, max(y.max(), L + eps) + 0.1],
                [(L, "solid", "L"), (L + eps, "dash", "L+ε"), (L - eps, "dash", "L−ε")])
    with tab2:
        kind = st.radio("Series", ["Geometric Σrⁿ⁻¹", "p-series Σ1/nᵖ", "Alternating Σ(−1)ⁿ⁺¹/n"],
                        horizontal=True)
        total, note = None, ""
        if kind.startswith("Geometric"):
            r = st.slider("Ratio r", -1.2, 1.2, 0.5, 0.05)
            a_n = r ** (k - 1.0)
            if abs(r) < 0.999:
                total, note = 1 / (1 - r), "Converges, since |r| < 1."
            else:
                note = "Diverges, since |r| ≥ 1."
        elif kind.startswith("p-series"):
            power = st.slider("Power p", 0.2, 4.0, 2.0, 0.1)
            a_n = 1 / k ** power
            note = "Converges, since p > 1." if power > 1.001 else "Diverges, since p ≤ 1."
        else:
            a_n = (-1.0) ** (k + 1) / k
            total, note = np.log(2), "Converges conditionally (Leibniz test)."
        S = np.cumsum(a_n)
        st.info(note)
        c1, c2 = st.columns(2)
        c1.metric("Partial sum S₆₀", f"{S[-1]:.5g}")
        c2.metric("Exact sum", "—" if total is None else f"{total:.5g}")
        low, high = min(0, S.min()), S.max() if total is None else max(S.max(), total)
        pad = 0.1 * (high - low)
        animate(k, S, "#1F77D0", "Sₙ", [low - pad, high + pad],
                [] if total is None else [(total, "dash", "sum")])


def ollama_tutor_page(provider, base_url, api_key, model):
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
            reply = llm_explain(provider, base_url, api_key, model, prompt, system)
        render_llm_reply(reply)


with st.sidebar:
    page = st.radio("Section", ["Dashboard", "Theory", "Sequences", "Infinite series", "Ollama tutor"])
    st.divider()
    llm_provider = st.selectbox(
        "LLM provider",
        ["Ollama (local)", "Google AI Studio (Gemini API)", "Groq (free tier)", "OpenRouter (free)"],
    )
    default_model = {
        "Ollama (local)": "llama3.2:latest",
        "Google AI Studio (Gemini API)": "gemini-3.8-flash",
        "Groq (free tier)": "openai/gpt-oss-20b",
        "OpenRouter (free)": "openrouter/free",
    }[llm_provider]
    ollama_url = st.text_input("Endpoint URL", "http://localhost:11434")
    ollama_model = st.text_input("Model", default_model)
    llm_api_key = st.text_input("API key", type="password")

if page == "Dashboard":
    dashboard()
elif page == "Theory":
    theory_page()
elif page == "Ollama tutor":
    ollama_tutor_page(llm_provider, ollama_url, llm_api_key, ollama_model)
else:
    if page == "Sequences":
        examples = ["(1+1/n)^n", "1/n", "(-1)^n", "n/(n+1)", "(-1)^n/n", "sqrt(n)"]
    else:
        examples = ["1/n^2", "1/n", "(-1)^(n+1)/n", "n/2^n", "1/factorial(n)",
                    "1/(n*ln(n)^2)", "n/(n+1)"]
    example = st.sidebar.selectbox("Example", examples)
    text = st.text_input("aₙ =", example, key=page + example)
    start = st.sidebar.number_input("Start at n =", 1, 100, 2 if "ln" in example else 1)
    count = st.sidebar.slider("Number of terms", 50, 500, 200)
    try:
        a = parse(text)
        st.latex("a_n = " + sp.latex(a))
        with st.spinner("Working..."):
            (sequence_page if page == "Sequences" else series_page)(a, int(start), count)
        if st.button("Explain this formula with AI"):
            sym_lim, _ = limit_of(a)
            prompt = (
                f"Analyze {'sequence' if page == 'Sequences' else 'series'} with general term a_n = {text} "
                f"(SymPy LaTeX: {sp.latex(a)}, starting at n={int(start)}, symbolic limit hint: {sym_lim}). "
                "Give a concise, rigorous explanation with LaTeX symbols."
            )
            with st.spinner(f"Asking {llm_provider}..."):
                reply = llm_explain(
                    llm_provider,
                    ollama_url,
                    llm_api_key,
                    ollama_model,
                    prompt,
                    "You are a precise real analysis tutor. Use LaTeX symbols clearly.",
                )
            render_llm_reply(reply)
    except Exception as err:
        st.error("This could not be calculated.")
        st.caption(str(err))