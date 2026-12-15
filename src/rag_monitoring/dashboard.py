"""
Tableau de bord : graphiques PNG + page HTML autonome (outputs/dashboard.html).
"""
from __future__ import annotations

import base64
import html
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C
from . import diagnostic as DG

# Palette catégorielle (ordre fixe) et encres
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
GREY, TEXT, TEXT2, GRID = "#9c9c9c", "#191919", "#666666", "#e6e6e6"
STYLE = {"revue_humaine": {"color": BLUE, "label": "Revue humaine + correction"},
         "sans_revue": {"color": ORANGE, "label": "Alertes non traitées"}}
THEME_COLORS = {"livraison": BLUE, "retours": ORANGE, "paiement": AQUA, "compte": YELLOW,
                "garantie": MAGENTA, "abonnement": GREEN, "produit": VIOLET, "hors_perimetre": GREY}
PERCENT = {"part_hors_perimetre", "part_sujet_non_couvert", "taux_transfert_humain", "taux_sans_doc_pertinent", "part_reponses_obsoletes", "taux_nouveaute",
           "vt_exactitude", "exactitude", "recall_at_3", "part_requetes_lentes"}
LABELS = {
    "latence_p95_ms": "Latence p95 (ms)", "taux_transfert_humain": "Conversations transférées à un humain",
    "burn_rate_transfert": "Burn rate du SLO « transferts »", "cout_par_tache_reussie_proxy_eur":
    "Coût par tâche réussie (€)", "score_top1_moyen": "Score moyen de récupération (top-1)",
    "taux_sans_doc_pertinent": "Questions sans document pertinent", "part_reponses_obsoletes":
    "Réponses citant un document obsolète", "recall_at_3": "Recall@3 (échantillon annoté)",
    "psi_themes": "PSI des thèmes", "distance_cosinus": "Distance cosinus des embeddings",
    "auc_classifieur": "AUC du classifieur", "taux_nouveaute": "Requêtes nouvelles",
    "psi_tokens_question": "PSI tokens_question", "psi_tokens_contexte": "PSI tokens_contexte",
    "exactitude": "Exactitude (échantillon annoté)", "vt_exactitude": "Exactitude réelle (vérité terrain)",
}
NOTE = "Bandes grises : S3 réindexation par l'équipe (changement) · S4 lancement VoltaWatch (drift)"


# ============================================================================ outils
def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=10.5, color=TEXT, pad=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=8.5, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _events(ax):
    for w in (3, 4):
        ax.axvline(w, color=GRID, linewidth=6, zorder=0)


def _hline(ax, y, text):
    ax.axhline(y, color=TEXT2, linestyle=(0, (4, 3)), linewidth=1)
    ax.text(0.01, y, f" {text}", transform=ax.get_yaxis_transform(), fontsize=7.5, color=TEXT2, va="bottom")


def _weeks(ax, metric):
    ax.set_xticks(range(len(C.SCENARIO)))
    ax.set_xticklabels([f"S{s['week']}" for s in C.SCENARIO])
    if metric in PERCENT:
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))


def _lines(ax, results, metric):
    for pol, res in results.items():
        st = STYLE[pol]
        ax.plot(res.hebdo["week"], res.hebdo[metric], color=st["color"], linewidth=2, marker="o",
                markersize=4.5, markeredgecolor="white", markeredgewidth=1, zorder=3, label=st["label"])


def _finish(fig, path):
    if path is None:
        return fig
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)
    return path


def grille(results, metrics, lignes, titre, path=None, note=NOTE, cap=None):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6))
    for ax, m in zip(axes.ravel(), metrics):
        _style(ax, LABELS.get(m, m))
        _events(ax)
        _lines(ax, results, m)
        for y, txt in lignes.get(m, []):
            _hline(ax, y, txt)
        _weeks(ax, m)
        ax.set_ylim(bottom=0)
        if cap and m in cap:
            ax.set_ylim(0, cap[m])
            for res in results.values():
                for r in res.hebdo.itertuples():
                    v = getattr(r, m)
                    if pd.notna(v) and v > cap[m]:
                        ax.annotate(f"{v:.2f} ↑", (r.week, cap[m]), xytext=(0, -12), textcoords="offset points",
                                    ha="center", fontsize=8, color=TEXT)
    h, lab = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper right", ncol=2, frameon=False, fontsize=9)
    fig.suptitle(titre, x=0.01, y=0.985, ha="left", fontsize=13, color=TEXT)
    fig.text(0.01, 0.935, note, fontsize=8.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return _finish(fig, path)


# ============================================================================ figures
def fig_sli(results, path=None):
    slo = C.P["slo"]
    return grille(results, ["latence_p95_ms", "taux_transfert_humain", "burn_rate_transfert",
                            "cout_par_tache_reussie_proxy_eur"],
                  {"latence_p95_ms": [(slo["latence_p95_ms"], "SLO p95 < 2 s")],
                   "taux_transfert_humain": [(slo["taux_transfert_max"], "SLO ≤ 15 %")],
                   "burn_rate_transfert": [(slo["burn_rate_alerte_rapide"], "alerte rapide"),
                                           (1.0, "budget consommé exactement")]},
                  "SLI / SLO du service (niveaux API et métier)", path)


def fig_sante(results, path=None):
    ref = results["sans_revue"].reference.sante
    s = C.P["sante"]
    return grille(results, ["score_top1_moyen", "taux_sans_doc_pertinent", "part_reponses_obsoletes", "recall_at_3"],
                  {"score_top1_moyen": [((1 - s["baisse_score_top1_max"]) * ref["score_top1_moyen"], "seuil −15 %")],
                   "taux_sans_doc_pertinent": [(s["taux_sans_doc_pertinent_max"], "seuil")],
                   "part_reponses_obsoletes": [(s["part_reponses_obsoletes_max"], "seuil")]},
                  "Santé du RAG (niveau LLM / GenAI)", path)


def fig_drift(results, path=None):
    d = C.P["drift"]
    fig = grille(results, ["psi_themes", "distance_cosinus", "auc_classifieur", "taux_nouveaute"],
                 {"psi_themes": [(d["psi_surveiller"], "0,10 à surveiller"), (d["psi_drift"], "0,25 drift important")],
                  "auc_classifieur": [(0.5, "indiscernable"), (d["auc_drift"], "seuil")],
                  "taux_nouveaute": [(d["taux_nouveaute_max"], "seuil")]},
                 "Drift des requêtes (ce que les clients demandent)", None,
                 note=NOTE + " · revue humaine : S5 devient la nouvelle référence", cap={"psi_themes": 1.0})
    ax = fig.axes[1]   # distance cosinus : bruit A/A
    for pol, res in results.items():
        ax.plot(res.hebdo["week"], res.hebdo["bruit_distance_p99"], color=STYLE[pol]["color"], linewidth=1,
                linestyle=":", zorder=2)
    ax.text(0.01, 0.92, " pointillés : bruit A/A (p99)", transform=ax.transAxes, fontsize=7.5, color=TEXT2)
    return _finish(fig, path)


def fig_drift_ou_changement(res, path=None):
    """Comme le TP7 : courbes journalières + dates de construction de l'index."""
    t = res.traces
    jours = t.groupby("jour").agg(tq=("tokens_question", "mean"), tc=("tokens_contexte", "mean"),
                                  p95=("latence_ms", lambda x: x.quantile(0.95)),
                                  transf=("transfert_humain", "mean"))
    hist = res.registre.historique_index()
    debut = pd.Timestamp(C.P["simulation"]["date_debut"])
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.2), sharex=True)
    series = [("tc", "tokens_contexte (moyenne par jour) : ce que le système récupère", ORANGE),
              ("tq", "tokens_question (moyenne par jour) : ce que les clients écrivent", BLUE),
              ("p95", "Latence p95 par jour (ms)", VIOLET)]
    for ax, (col, titre, color) in zip(axes, series):
        _style(ax, titre)
        ax.plot(jours.index, jours[col], color=color, linewidth=1.8)
        for r in hist.itertuples():
            if r.version == 1 or r.validation_status == "failed":
                continue
            j = (pd.Timestamp(r.date_construction) - debut).days + (1 if r.auteur != "equipe-rag" else 0)
            ax.axvline(j, color=TEXT2, linestyle=(0, (3, 3)), linewidth=1)
            if ax is axes[0]:
                ax.text(j + 0.3, ax.get_ylim()[1] * 0.97, f"index v{r.version}", fontsize=7.5, color=TEXT2, va="top")
        ax.set_ylim(bottom=0)
    _hline(axes[2], C.P["slo"]["latence_p95_ms"], "SLO")
    axes[2].set_xlabel("jour (0 = lundi 5 octobre)", fontsize=8.5, color=TEXT2)
    fig.suptitle(f"Drift ou changement ? — politique « {STYLE[res.politique]['label']} »", x=0.01, ha="left",
                 fontsize=13, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return _finish(fig, path)


def fig_qualite(results, path=None):
    fig, ax = plt.subplots(figsize=(11, 4))
    _style(ax, "Exactitude : échantillon annoté (points, IC 95 %) et vérité terrain complète (ligne)")
    _events(ax)
    for pol, res in results.items():
        h, col = res.hebdo, STYLE[pol]["color"]
        ax.plot(h["week"], h["vt_exactitude"], color=col, linewidth=2, label=STYLE[pol]["label"])
        off = -0.08 if pol == "revue_humaine" else 0.08
        ax.errorbar(h["week"] + off, h["exactitude"],
                    yerr=[h["exactitude"] - h["exactitude_ic_bas"], h["exactitude_ic_haut"] - h["exactitude"]],
                    fmt="o", color=col, markersize=4, elinewidth=1, capsize=2, alpha=0.8)
    _hline(ax, C.P["slo"]["exactitude_min"], "SLO qualité")
    _weeks(ax, "exactitude")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout()
    return _finish(fig, path)


def fig_perimetre(results, path=None):
    """Motifs de transfert renseignés par les conseillers : hors périmètre vs sujet du domaine non couvert."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    for ax, (pol, res) in zip(axes, results.items()):
        h = res.hebdo
        _style(ax, STYLE[pol]["label"])
        _events(ax)
        ax.bar(h["week"], h["part_hors_perimetre"], width=0.62, color=GREY, edgecolor="white", linewidth=2,
               label="hors périmètre (hors sujet)")
        ax.bar(h["week"], h["part_sujet_non_couvert"], bottom=h["part_hors_perimetre"], width=0.62, color=VIOLET,
               edgecolor="white", linewidth=2, label="sujet du domaine non couvert")
        _hline(ax, C.P["slo"]["taux_transfert_max"], "SLO transferts")
        _weeks(ax, "part_hors_perimetre")
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle("Questions transférées à un conseiller, selon le motif renseigné (part de toutes les questions)",
                 x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _finish(fig, path)


def fig_themes(traces, path=None):
    share = traces.groupby("semaine")["vt_theme"].value_counts(normalize=True).unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(11, 4))
    _style(ax, "Répartition des thèmes des questions clients par semaine")
    bottom = np.zeros(len(share))
    for th in [x for x in THEME_COLORS if x in share.columns]:
        ax.bar(share.index, share[th], bottom=bottom, color=THEME_COLORS[th], width=0.62, edgecolor="white",
               linewidth=2, label=th.replace("_", " "))
        bottom += share[th].values
    ax.set_xticks(share.index)
    ax.set_xticklabels([f"S{w}" for w in share.index])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.legend(frameon=False, fontsize=8.5, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    return _finish(fig, path)


def fig_rejeu(avant: dict, apres: dict, titre: str, path=None):
    metrics = [("taux_transfert_humain", "Transferts à un humain"), ("taux_sans_doc_pertinent", "Sans document pertinent"),
               ("vt_reponses_a_cote", "Réponses « à côté »"), ("vt_exactitude", "Bonnes réponses")]
    y = np.arange(len(metrics))
    fig, ax = plt.subplots(figsize=(11, 3.6))
    _style(ax, titre)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    h = 0.36
    b = ax.barh(y - h / 2, [avant[m] for m, _ in metrics], height=h - 0.02, color=ORANGE, label="Avant")
    a = ax.barh(y + h / 2, [apres[m] for m, _ in metrics], height=h - 0.02, color=BLUE, label="Après")
    for bars in (b, a):
        for r in bars:
            ax.text(r.get_width() + 0.008, r.get_y() + r.get_height() / 2, f"{r.get_width():.0%}", va="center",
                    fontsize=8.5, color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels([n for _, n in metrics], color=TEXT, fontsize=9)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlim(0, 1.05)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    return _finish(fig, path)


def make_figures(results, rejeu, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    figs = {k: out / f"fig_{k}.png" for k in
            ["sli", "sante", "drift", "drift_ou_changement", "qualite", "themes", "perimetre", "rejeu"]}
    fig_sli(results, figs["sli"])
    fig_sante(results, figs["sante"])
    fig_drift(results, figs["drift"])
    fig_drift_ou_changement(results["sans_revue"], figs["drift_ou_changement"])
    fig_qualite(results, figs["qualite"])
    fig_themes(results["sans_revue"].traces, figs["themes"])
    fig_perimetre(results, figs["perimetre"])
    fig_rejeu(rejeu["avant"], rejeu["apres"], rejeu["titre"], figs["rejeu"])
    return figs


# ============================================================================ HTML
def _img(p):
    return f'<img src="data:image/png;base64,{base64.b64encode(Path(p).read_bytes()).decode()}" alt="{p.stem}">'


STATUS = {DG.AUCUNE_ACTION: ("ok", "✓ OK"), DG.SURVEILLER: ("info", "▲ SURVEILLER")}


def _status(reco):
    cls, txt = STATUS.get(reco, ("alert", f"● {reco}"))
    return f'<span class="st {cls}">{html.escape(txt)}</span>'


def _fmt(c, v):
    if isinstance(v, (bool, np.bool_)):
        return "oui" if v else "—"
    if isinstance(v, str) or v is None:
        return html.escape(str(v or "—"))
    if pd.isna(v):
        return "—"
    if c in ("index_version", "version", "top_k", "n_docs", "n_annotes", "week"):
        return str(int(v))
    if c in PERCENT:
        return f"{v:.0%}"
    if c.endswith("_ms"):
        return f"{v:.0f}"
    if c.endswith("_eur"):
        return f"{v:.3f}"
    return f"{v:.2f}"


def _table(df: pd.DataFrame, cols: dict, flag=None) -> str:
    head = "".join(f"<th>{html.escape(h)}</th>" for h in cols.values())
    body = ""
    for _, r in df.iterrows():
        cells = ""
        for c in cols:
            if c == "recommandation":
                cells += f"<td class='txt'>{_status(r[c])}</td>"
            else:
                cls = "txt" if isinstance(r[c], str) else ""
                if flag and flag(c, r):
                    cls += " flag"
                cells += f"<td class='{cls}'>{_fmt(c, r[c])}</td>"
        body += f"<tr>{cells}</tr>"
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _flag(c, r):
    p = C.P
    rules = {"latence_p95_ms": r["latence_p95_ms"] > p["slo"]["latence_p95_ms"],
             "taux_transfert_humain": r["taux_transfert_humain"] > p["slo"]["taux_transfert_max"],
             "part_reponses_obsoletes": r["part_reponses_obsoletes"] > p["sante"]["part_reponses_obsoletes_max"],
             "psi_themes": pd.notna(r["psi_themes"]) and r["psi_themes"] > p["drift"]["psi_drift"],
             "taux_nouveaute": pd.notna(r["taux_nouveaute"]) and r["taux_nouveaute"] > p["drift"]["taux_nouveaute_max"],
             "exactitude": r["exactitude"] < p["slo"]["exactitude_min"]}
    return rules.get(c, False)


def _incidents_html(res) -> str:
    if not res.incidents:
        return "<p class='note'>Aucune revue : les alertes ne sont pas traitées dans cette politique.</p>"
    out = ""
    for inc in res.incidents:
        etapes = "".join(
            f"<li>v{e['version']} — {html.escape(e['motif'])} : <b>{html.escape(e['decision'])}</b>"
            + (f"<br><span class='note'>{html.escape('; '.join(e['gates_en_echec']))}</span>" if e["gates_en_echec"] else "")
            + "</li>" for e in inc.get("corriger", []))
        resu = inc.get("resultat")
        resu_txt = (f"S{resu['semaine']} : transferts {resu['taux_transfert_humain']:.0%}, latence p95 "
                    f"{resu['latence_p95_ms']} ms, obsolètes {resu['part_reponses_obsoletes']:.0%} → "
                    f"{resu['recommandation']}") if resu else "—"
        out += f"""<div class="inc"><h3>{inc['id']} · {html.escape(inc['recommandation'])} · {html.escape(inc['nature'])}
<span class="note">gravité {inc['gravite']}</span></h3>
<dl><dt>Détecter</dt><dd>{html.escape(', '.join(inc['alertes']))}</dd>
<dt>Classer</dt><dd>{html.escape(inc['nature'])}</dd>
<dt>Limiter</dt><dd>{html.escape(inc['limiter'])}</dd>
<dt>Analyser</dt><dd>{html.escape(inc['analyse'])}</dd>
<dt>Corriger</dt><dd><ul>{etapes}</ul></dd>
<dt>Résultat</dt><dd>{html.escape(resu_txt)}</dd>
<dt>Documenter</dt><dd>docs/incidents/{inc['id']}.md</dd></dl></div>"""
    return out


CSS = """
body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;color:#191919;margin:0;background:#f7f7f5}
main{max-width:1180px;margin:0 auto;padding:28px 24px 60px}
h1{font-size:24px;margin:0 0 4px} h2{font-size:18px;margin:36px 0 10px} h3{font-size:15px;margin:18px 0 8px}
.sub{color:#666;margin:0 0 20px}
.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}
.card{background:#fff;border:1px solid #e6e6e6;border-radius:10px;padding:14px 16px}
.card .k{font-size:12px;color:#666} .card .v{font-size:26px;font-weight:600;margin-top:4px} .card .d{font-size:12px;color:#666}
table{border-collapse:collapse;width:100%;background:#fff;font-size:12.5px;border:1px solid #e6e6e6;margin-bottom:8px}
th,td{padding:6px 8px;border-bottom:1px solid #eee;text-align:right;vertical-align:top}
th{background:#fafafa;font-weight:600;color:#444} td.txt{text-align:left} td.flag{background:#fdecec;font-weight:600}
.st{font-weight:600;font-size:12px;white-space:nowrap} .st.alert{color:#c22f30} .st.info{color:#9a6a00} .st.ok{color:#006c10}
img{width:100%;background:#fff;border:1px solid #e6e6e6;border-radius:8px;margin:6px 0 14px}
.note{font-size:12px;color:#666}
.inc{background:#fff;border:1px solid #e6e6e6;border-radius:10px;padding:4px 16px 10px;margin-bottom:12px}
dl{display:grid;grid-template-columns:110px 1fr;gap:4px 12px;font-size:13px;margin:0} dt{font-weight:600;color:#444}
dd{margin:0} ul{margin:0;padding-left:18px}
.tabs input{display:none}
.tabs label{display:inline-block;padding:7px 14px;border:1px solid #ddd;border-radius:999px;margin-right:6px;cursor:pointer;background:#fff;font-size:13px}
.tabs input:checked+label{background:#191919;color:#fff;border-color:#191919}
.panel{display:none} #t1:checked~#p1,#t2:checked~#p2{display:block}
"""

COLS_HEBDO = {"label": "Semaine", "index_version": "Index", "latence_p95_ms": "p95 (ms)",
              "taux_transfert_humain": "Transferts", "part_hors_perimetre": "Hors périm.",
              "part_reponses_obsoletes": "Obsolètes",
              "psi_themes": "PSI thèmes", "taux_nouveaute": "Nouveauté", "exactitude": "Exactitude*",
              "cout_par_tache_reussie_proxy_eur": "€ / tâche", "alertes": "Alertes", "recommandation": "Recommandation"}


def write_html(results, figs, rejeu, path: Path) -> Path:
    rh, sr = results["revue_humaine"], results["sans_revue"]
    last, last_sr, ref = rh.hebdo.iloc[-1], sr.hebdo.iloc[-1], rh.hebdo.iloc[0]

    def card(k, v, d):
        return f'<div class="card"><div class="k">{k}</div><div class="v">{v}</div><div class="d">{d}</div></div>'
    cards = "".join([
        card("Latence p95 (S7)", f"{last.latence_p95_ms / 1000:.2f} s", f"sans revue : {last_sr.latence_p95_ms / 1000:.2f} s · SLO 2 s"),
        card("Transferts humains (S7)", f"{last.taux_transfert_humain:.0%}", f"sans revue : {last_sr.taux_transfert_humain:.0%} · SLO 15 %"),
        card("Exactitude réelle (S7)", f"{last.vt_exactitude:.0%}", f"sans revue : {last_sr.vt_exactitude:.0%} · S0 : {ref.vt_exactitude:.0%}"),
        card("Coût par tâche réussie (S7)", f"{last.cout_par_tache_reussie_proxy_eur:.2f} €",
             f"sans revue : {last_sr.cout_par_tache_reussie_proxy_eur:.2f} €"),
    ])
    panels = ""
    for i, res in enumerate(results.values(), start=1):
        panels += (f'<div class="panel" id="p{i}"><h3>Tableau hebdomadaire</h3>'
                   f'{_table(res.hebdo, COLS_HEBDO, _flag)}'
                   f'<h3>Revues et incidents</h3>{_incidents_html(res)}'
                   f'<h3>Registre de l\'index (historique_index)</h3>'
                   f'{_table(res.registre.historique_index(), {c: c for c in ["version", "date_construction", "auteur", "motif", "top_k", "n_docs", "validation_status", "approval_status", "alias"]})}'
                   "</div>")
    doc = f"""<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Monitoring du RAG de support client</title><style>{CSS}</style></head><body><main>
<h1>Monitoring du RAG de support client</h1>
<p class="sub">{len(C.SCENARIO)} semaines × {C.N_QUERIES_PER_WEEK} questions · S3 : réindexation par l'équipe
(changement) · S4 : lancement de la VoltaWatch (drift)</p>
<div class="cards">{cards}</div>
<p class="note">* Exactitude mesurée sur un échantillon de {C.P['simulation']['taille_echantillon_annote']} questions annotées
par semaine. La « vérité terrain complète » n'existe que dans la simulation et sert à valider le monitoring.</p>
<h2>1. SLI / SLO</h2>{_img(figs['sli'])}
<h2>2. Drift ou changement ?</h2>{_img(figs['drift_ou_changement'])}
<h2>3. Drift des requêtes</h2>{_img(figs['drift'])}{_img(figs['themes'])}{_img(figs['perimetre'])}
<h2>4. Santé du RAG</h2>{_img(figs['sante'])}
<h2>5. Évaluation</h2>{_img(figs['qualite'])}
<h2>6. Correction testée : rejeu</h2>{_img(figs['rejeu'])}
<h2>7. Détail par politique</h2>
<div class="tabs"><input type="radio" name="t" id="t1" checked><label for="t1">{STYLE['revue_humaine']['label']}</label>
<input type="radio" name="t" id="t2"><label for="t2">{STYLE['sans_revue']['label']}</label>{panels}</div>
<p class="note">Généré par <code>python run_all.py</code>. Une alerte ne lance jamais d'action automatique :
elle déclenche une revue humaine. Cellules surlignées : seuil ou SLO franchi.</p>
</main></body></html>"""
    path.write_text(doc, encoding="utf-8")
    return path
