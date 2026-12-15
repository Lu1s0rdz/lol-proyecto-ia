# %% [markdown]
# # 03 · Análisis exploratorio
# Gráficas y pruebas sobre los datos limpios; se guardan en `figures/`.

# %%
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

# Busca la carpeta principal del proyecto (la que contiene data/)
RAIZ = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data").is_dir())
PROC = RAIZ / "data" / "processed"
FIG = RAIZ / "docs" / "figures" if (RAIZ / "docs").is_dir() else RAIZ / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Colores y estilo de las gráficas
AZUL, NARANJA, AQUA, AMARILLO, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
TEXTO, TEXTO2, REJILLA = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10,
    "axes.edgecolor": REJILLA, "axes.labelcolor": TEXTO2, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlecolor": TEXTO, "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": REJILLA, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": TEXTO2, "ytick.color": TEXTO2, "legend.frameon": False,
})
# Guarda la figura en la carpeta figures
def guardar(fig, nombre):
    fig.savefig(FIG / f"{nombre}.png")
    plt.show()

m = pd.read_parquet(PROC / "matches_clean.parquet")
p = pd.read_parquet(PROC / "players_clean.parquet")
s = pd.read_parquet(PROC / "snapshots.parquet")
m_tr, p_tr, s_tr = m[m.split == "train"], p[(p.split == "train") & ~p.PosibleAFK], s[s.split == "train"]
print(f"partidas={len(m):,}  jugadores-partida={len(p):,}  snapshots={len(s):,}")

# %% [markdown]
# ## 1. Duración de las partidas

# %%
dur = m.GameDuration / 60
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.hist(dur, bins=np.arange(5, 60, 1), color=AZUL, edgecolor="white", linewidth=0.6)
for k in [5, 10, 15]:
    ax.axvline(k, color=TEXTO2, linewidth=1, linestyle=(0, (3, 3)))
    ax.text(k + 0.4, ax.get_ylim()[1] * 0.92, f"min {k}", color=TEXTO2, fontsize=9)
ax.set_title("Duración de las partidas")
ax.set_xlabel("minutos"); ax.set_ylabel("partidas")
ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))
fig.text(0.01, -0.08, f"n = {len(m):,} partidas · mediana {dur.median():.1f} min · {(dur < 15).mean():.1%} terminan antes del min 15", color=TEXTO2, fontsize=8)
guardar(fig, "eda_01_duracion")

# %% [markdown]
# ## 2. Victorias del lado azul por rango

# %%
orden = ["Platinum", "Emerald", "Diamond", "Master", "Grandmaster", "Challenger"]
g = m.groupby("RankName").agg(wr=("BlueWin", "mean"), n=("BlueWin", "size")).reindex(orden).dropna()
fig, ax = plt.subplots(figsize=(8, 3.8))
x = np.arange(len(g))
ax.bar(x, g.wr, width=0.6, color=AZUL)
ax.axhline(0.5, color=TEXTO2, linewidth=1, linestyle=(0, (3, 3)))
ax.text(-0.45, 0.51, "50 %", color=TEXTO2, fontsize=9)
for xi, (wr, n) in enumerate(zip(g.wr, g.n)):
    ax.text(xi, wr - 0.04, f"{wr:.1%}", ha="center", color="white", fontsize=9, fontweight="bold")
    ax.text(xi, 0.02, f"n={int(n):,}", ha="center", color="white", fontsize=8)
ax.set_xticks(x, g.index)
ax.set_ylim(0, 0.65); ax.yaxis.set_major_formatter(mtick.PercentFormatter(1))
ax.set_title(f"Victorias del lado azul por rango (global {m.BlueWin.mean():.1%})")
ax.set_ylabel("% de victorias azules")
guardar(fig, "eda_02_lado_por_rango")

# %% [markdown]
# ## 3. Ventaja de oro y probabilidad de ganar

# %%
fig, ax = plt.subplots(figsize=(8, 4.2))
bins = np.arange(-8000, 8001, 500)
for k, color in zip([5, 10, 15], [AQUA, AZUL, NARANJA]):
    d = s_tr[s_tr.Minute == k]
    tramo = pd.cut(d.GoldDiff.clip(-7999, 7999), bins)
    r = d.groupby(tramo, observed=True).agg(wr=("BlueWin", "mean"), n=("BlueWin", "size"))
    r = r[r.n >= 50]
    centros = [iv.mid for iv in r.index]
    ax.plot(centros, r.wr, color=color, linewidth=2, marker="o", markersize=4, label=f"min {k}")
ax.axhline(0.5, color=TEXTO2, linewidth=1, linestyle=(0, (3, 3)))
ax.axvline(0, color=TEXTO2, linewidth=1, linestyle=(0, (3, 3)))
ax.set_ylim(0, 1); ax.yaxis.set_major_formatter(mtick.PercentFormatter(1))
ax.xaxis.set_major_formatter(mtick.StrMethodFormatter("{x:+,.0f}"))
ax.set_xlabel("diferencia de oro (azul − rojo)"); ax.set_ylabel("% de victorias azules")
ax.set_title("Probabilidad de victoria según la ventaja de oro")
ax.legend(loc="upper left")
fig.text(0.01, -0.06, "Tramos de 500 de oro con ≥ 50 partidas · conjunto train", color=TEXTO2, fontsize=8)
guardar(fig, "eda_03_oro_vs_victoria")

# %% [markdown]
# ## 4. ¿Qué ventaja pesa más al minuto 15?
# Cuántas veces gana el equipo que va por delante en cada aspecto.

# %%
d = s_tr[s_tr.Minute == 15]
metricas = {"Oro": "GoldDiff", "Torres": "TowersDiff", "Kills": "KillsDiff", "Dragones": "DragonsDiff",
            "Larvas (voidgrubs)": "VoidgrubsDiff"}
filas = []
for nombre, col in metricas.items():
    lider = d[d[col] != 0]
    if lider.empty:   # si nadie va por delante, se omite
        print(f"{nombre}: nadie va por delante al min 15 (variable constante), se omite")
        continue
    gana = ((lider[col] > 0) == (lider.BlueWin == 1)).mean()
    filas.append((nombre, gana, len(lider) / len(d)))
t = pd.DataFrame(filas, columns=["metrica", "gana", "cobertura"]).sort_values("gana")
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.barh(t.metrica, t.gana, height=0.6, color=AZUL)
ax.axvline(0.5, color=TEXTO2, linewidth=1, linestyle=(0, (3, 3)))
for y, (g_, c) in enumerate(zip(t.gana, t.cobertura)):
    ax.text(g_ + 0.005, y, f"{g_:.1%}  ({c:.0%} de partidas con líder)", va="center", color=TEXTO, fontsize=9)
ax.set_xlim(0.45, 0.95); ax.xaxis.set_major_formatter(mtick.PercentFormatter(1))
ax.set_title("% de victorias del equipo que va por delante (min 15)")
ax.set_xlabel("% de victorias del líder"); ax.grid(axis="y", visible=False)
guardar(fig, "eda_04_ventajas_min15")

# %% [markdown]
# ## 5. Oro por minuto según rol

# %%
roles = {"TOP": "Top", "JUNGLE": "Jungla", "MIDDLE": "Mid", "BOTTOM": "ADC", "UTILITY": "Soporte"}
datos = [p_tr.loc[p_tr.Lane == r, "GoldPerMin"] for r in roles]
fig, ax = plt.subplots(figsize=(8, 3.8))
bp = ax.boxplot(datos, tick_labels=list(roles.values()), widths=0.5, patch_artist=True, showfliers=False,
                medianprops=dict(color="white", linewidth=2), whiskerprops=dict(color=TEXTO2), capprops=dict(color=TEXTO2))
for b in bp["boxes"]:
    b.set(facecolor=AZUL, edgecolor=AZUL)
for i, d_ in enumerate(datos, start=1):
    ax.text(i, d_.quantile(0.75) + 25, f"{d_.median():.0f}", ha="center", color=TEXTO, fontsize=9)
ax.set_title("Oro por minuto según rol"); ax.set_ylabel("oro / min")
fig.text(0.01, -0.06, "Mediana sobre cada caja · sin valores atípicos ni PosibleAFK · train", color=TEXTO2, fontsize=8)
guardar(fig, "eda_05_oro_por_rol")

# %% [markdown]
# ## 6. Perfil de cada rol
# Cada valor compara el rol con un jugador típico (1× = igual).

# %%
stats_cols = {"kills": "Kills", "deaths": "Muertes", "assists": "Asistencias", "MinionsKilled": "Súbditos",
              "DmgDealt": "Daño a campeones", "DmgTaken": "Daño recibido", "visionScore": "Visión", "TurretDmgDealt": "Daño a torres"}
per_min = p_tr[list(stats_cols)].div(p_tr.GameDuration / 60, axis=0)
rel = per_min.groupby(p_tr.Lane).median().reindex(list(roles)) / per_min.median()
rel = rel.rename(index=roles, columns=stats_cols)
fig, ax = plt.subplots(figsize=(8.5, 3.6))
im = ax.imshow(np.log2(rel.clip(lower=0.05)), cmap="RdBu_r", vmin=-2.5, vmax=2.5, aspect="auto")
ax.set_xticks(range(rel.shape[1]), rel.columns, rotation=25, ha="right"); ax.set_yticks(range(rel.shape[0]), rel.index)
ax.grid(False)
for i in range(rel.shape[0]):
    for j in range(rel.shape[1]):
        v = rel.iat[i, j]
        ax.text(j, i, f"{v:.1f}×", ha="center", va="center", fontsize=8.5, color="white" if abs(np.log2(max(v, .05))) > 1.3 else TEXTO)
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_ticks([-2, 0, 2], labels=["¼×", "1×", "4×"]); cb.outline.set_visible(False)
ax.set_title("Perfil por rol: mediana por minuto relativa al jugador típico")
guardar(fig, "eda_06_perfil_roles")

# %% [markdown]
# ## 7. Partidas por parche

# %%
pc = m.PatchMajor.value_counts()
pc.index = pd.Index(pc.index)
orden_p = sorted(pc.index, key=lambda v: [int(x) for x in v.split(".")])
pc = pc.reindex(orden_p)
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.bar(pc.index, pc.values, color=AZUL, width=0.7)
ax.set_title("Partidas por parche"); ax.set_ylabel("partidas")
ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))
ax.tick_params(axis="x", rotation=60, labelsize=8); ax.grid(axis="x", visible=False)
guardar(fig, "eda_07_parches")

# %% [markdown]
# ## 8. Columnas que no cambian en cada minuto
# Estas columnas no sirven para el modelo.

# %%
for k in [5, 10, 15]:
    d = s[s.Minute == k]
    num = d.select_dtypes("number").drop(columns=["Minute", "BlueWin", "RankFk"] + [c for c in d if c.endswith("Champ")])
    print(f"min {k}: constantes = {[c for c in num if num[c].nunique() == 1]}")

# %% [markdown]
# ## 9. Pruebas estadísticas
# Se muestra el p-valor y qué tan grande es el efecto.

# %%
from scipy import stats

# Intervalo de confianza para un porcentaje
def wilson(k, n, z=1.96):
    p_ = k / n; c = (p_ + z**2 / (2 * n)) / (1 + z**2 / n); h = z * np.sqrt(p_ * (1 - p_) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return c - h, c + h

pruebas = []
# Guarda el resultado de cada prueba
def anotar(pregunta, prueba, estadistico, p, efecto, n):
    pruebas.append({"pregunta": pregunta, "prueba": prueba, "estadístico": estadistico, "p_valor": p, "efecto": efecto, "n": n})

k, n = int(m_tr.BlueWin.sum()), len(m_tr)
bt = stats.binomtest(k, n, 0.5)
lo, hi = wilson(k, n)
anotar("Victoria lado azul vs 50 %", "binomial exacta", f"{k}/{n}", bt.pvalue, f"{k/n:.1%} (IC95 {lo:.1%}–{hi:.1%})", n)

tabla = pd.crosstab(m_tr.RankName, m_tr.BlueWin)
chi2, p_, dof, _ = stats.chi2_contingency(tabla)
v = np.sqrt(chi2 / (tabla.values.sum() * (min(tabla.shape) - 1)))
anotar("Victoria azul depende del rango", "χ² independencia", f"χ²={chi2:.1f}, gl={dof}", p_, f"V de Cramér = {v:.3f}", int(tabla.values.sum()))

for k_ in [5, 10, 15]:
    d = s_tr[s_tr.Minute == k_]
    for col, nombre in [("GoldDiff", "Ventaja de oro"), ("GoldDiffDelta3", "Momentum de oro (últimos 3 min)"), ("DraftDiff", "Fuerza del draft")]:
        if col == "DraftDiff" and k_ != 5:
            continue   # el draft es igual en todos los minutos
        r, p_ = stats.pointbiserialr(d.BlueWin, d[col])
        anotar(f"{nombre} ↔ victoria" + ("" if col == "DraftDiff" else f" (min {k_})"), "punto-biserial", f"r={r:.3f}", p_, f"r = {r:.3f}", len(d))

d = s_tr[s_tr.Minute == 15]
for nombre, col in metricas.items():
    lider = d[d[col] != 0]
    k_, n_ = int(((lider[col] > 0) == (lider.BlueWin == 1)).sum()), len(lider)
    lo, hi = wilson(k_, n_)
    anotar(f"Gana quien lidera en {nombre.lower()} (min 15)", "binomial vs 50 %", f"{k_}/{n_}", stats.binomtest(k_, n_, 0.5).pvalue, f"{k_/n_:.1%} (IC95 {lo:.1%}–{hi:.1%})", n_)

grupos = [p_tr.loc[p_tr.Lane == r_, "GoldPerMin"] for r_ in roles]
H, p_ = stats.kruskal(*grupos)
n_tot = sum(len(g_) for g_ in grupos)
anotar("Oro/min difiere entre roles", "Kruskal-Wallis", f"H={H:.0f}, gl={len(grupos) - 1}", p_, f"ε² = {(H - len(grupos) + 1) / (n_tot - len(grupos)):.3f}", n_tot)

pruebas = pd.DataFrame(pruebas)
pruebas["p_valor"] = pruebas.p_valor.map(lambda x: "< 0,001" if x < 1e-3 else f"{x:.3f}")
pruebas.to_csv(FIG / "eda_pruebas.csv", index=False)
pd.set_option("display.max_colwidth", 60)
pruebas

# %% [markdown]
# Referencia: r de 0,1 es un efecto pequeño, 0,3 mediano y 0,5 grande.

# %% [markdown]
# ## 10. ¿El rango cambia el valor de la ventaja de oro?
# Compara un modelo con y sin la combinación rango × oro.

# %%
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

grupo_rango = {5: "≤ Diamante", 6: "≤ Diamante", 7: "≤ Diamante", 8: "Master", 9: "Grandmaster", 10: "Challenger"}
niveles = ["Master", "≤ Diamante", "Grandmaster", "Challenger"]   # Master es la base de comparación

# Arma las variables del modelo
def diseño(d, interaccion):
    g = pd.Categorical(d.RankFk.map(grupo_rango), categories=niveles)
    dummies = pd.get_dummies(g, drop_first=True, dtype=float).set_index(d.index)
    X = pd.concat([d[["GoldDiff"]] / 1000, dummies], axis=1)   # oro en miles
    if interaccion:
        for c in dummies:
            X[f"GoldDiff×{c}"] = X.GoldDiff * dummies[c]
    return X

filas_int, pendientes = [], []
for k in [5, 10, 15]:
    tr_k, te_k = s_tr[s_tr.Minute == k], s[(s.split == "test") & (s.Minute == k)]
    res = {}
    for nombre, inter in [("sin interacción", False), ("con interacción", True)]:
        Xtr, Xte = diseño(tr_k, inter), diseño(te_k, inter)
        lr = LogisticRegression(C=1e10, max_iter=2000).fit(Xtr, tr_k.BlueWin)
        res[nombre] = dict(ll=-log_loss(tr_k.BlueWin, lr.predict_proba(Xtr)[:, 1], normalize=False), gl=Xtr.shape[1],
                           acc=lr.score(Xte, te_k.BlueWin), auc=roc_auc_score(te_k.BlueWin, lr.predict_proba(Xte)[:, 1]), modelo=lr, cols=Xtr.columns)
    lrt = 2 * (res["con interacción"]["ll"] - res["sin interacción"]["ll"])
    gl = res["con interacción"]["gl"] - res["sin interacción"]["gl"]
    filas_int.append({"minuto": k, "LRT χ²": round(lrt, 2), "gl": gl, "p_valor": stats.chi2.sf(lrt, gl),
                      "acc test sin": res["sin interacción"]["acc"], "acc test con": res["con interacción"]["acc"],
                      "AUC test sin": res["sin interacción"]["auc"], "AUC test con": res["con interacción"]["auc"]})
    coef = dict(zip(res["con interacción"]["cols"], res["con interacción"]["modelo"].coef_[0]))
    for nivel in niveles:
        b = coef["GoldDiff"] + coef.get(f"GoldDiff×{nivel}", 0.0)
        pendientes.append({"minuto": k, "rango": nivel, "OR por +1000 oro": np.exp(b),
                           "partidas train": int((tr_k.RankFk.map(grupo_rango) == nivel).sum())})

interaccion = pd.DataFrame(filas_int).set_index("minuto")
interaccion.to_csv(FIG / "eda_interaccion_rango_oro.csv")
print(interaccion.round(4).to_string())
pend = pd.DataFrame(pendientes).pivot(index="rango", columns="minuto", values="OR por +1000 oro").reindex(niveles)
print("\nOdds ratio de ganar por cada +1000 de oro, según rango:")
print(pend.round(2).to_string())

# %% [markdown]
# Si el p-valor es menor a 0,05, el rango sí cambia el valor del oro.

# %% [markdown]
# ## 11. Resumen en números

# %%
resumen = pd.Series({
    "partidas": len(m), "jugadores-partida": len(p), "invocadores distintos": p.SummonerFk.nunique(),
    "jugadores rastreados por partida (media)": round(p.groupby("MatchFk").size().mean(), 2),
    "duración mediana (min)": round(dur.median(), 1), "% victorias azul": round(m.BlueWin.mean() * 100, 1),
    "% partidas Master+": round(m.RankFk.ge(8).mean() * 100, 1), "% región EUW": round((m.Region == "EUW1").mean() * 100, 1),
    "oro/min mediano": round(p.GoldPerMin.median(), 0),
})
resumen.to_csv(FIG / "eda_resumen.csv", header=["valor"])
resumen
