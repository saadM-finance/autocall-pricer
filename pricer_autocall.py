# %% [markdown]
# # Pricing d'un produit structuré (Autocall) par simulation Monte Carlo
#
# **Objectif** : analyser un indice actions, simuler son évolution future et valoriser
# un autocall (produit structuré très courant en banque).
#
# **Étapes**
# 1. Analyse du sous-jacent (rendements, volatilité, drawdown)
# 2. Simulation Monte Carlo (mouvement brownien géométrique)
# 3. Valorisation de l'autocall
# 4. Analyse de sensibilité (volatilité, coupon, barrière de protection)
#
# **Limites (à garder en tête)** : volatilité constante, taux et dividendes constants,
# pas de risque de crédit de l'émetteur, pas de marge de la banque.

# %%
# Sur Google Colab, yfinance est en général déjà installé.
# Sinon, décommente la ligne suivante :
# !pip install -q yfinance

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

plt.rcParams["figure.figsize"] = (10, 4.5)
plt.rcParams["axes.grid"] = True
os.makedirs("figures", exist_ok=True)  # dossier où seront sauvegardés les graphiques

# %% [markdown]
# ## 0. Paramètres
# Tout ce que tu peux modifier est ici.

# %%
# --- Données de marché ---
TICKER = "^STOXX50E"        # Euro Stoxx 50 (alternative : "^GSPC" pour le S&P 500)
DATE_DEBUT = "2015-01-01"
DATE_FIN = None             # None = jusqu'à aujourd'hui

# --- Hypothèses de marché (pour la valorisation) ---
TAUX_SANS_RISQUE = 0.03     # 3 % par an
DIVIDENDE = 0.03            # rendement du dividende de l'indice, 3 % par an

# --- Caractéristiques de l'autocall ---
NOMINAL = 100.0             # on raisonne pour un nominal de 100
MATURITE = 5                # en années (observation une fois par an)
COUPON = 0.06               # 6 % par année écoulée, versé si rappel
BARRIERE_RAPPEL = 1.00      # rappel si l'indice >= 100 % du niveau initial
BARRIERE_PROTECTION = 0.60  # capital protégé tant que l'indice >= 60 % à l'échéance

# --- Simulation ---
N_SIMS = 10_000
SEED = 42                   # fixe l'aléa pour obtenir toujours les mêmes résultats

# %% [markdown]
# ## 1. Analyse du sous-jacent (vue Trading Analyst)

# %%
donnees = yf.download(TICKER, start=DATE_DEBUT, end=DATE_FIN,
                      auto_adjust=True, progress=False)
prix = donnees["Close"]
if isinstance(prix, pd.DataFrame):   # selon la version de yfinance
    prix = prix.iloc[:, 0]
prix = prix.dropna()

print(f"{TICKER} : {len(prix)} jours de bourse, du {prix.index[0].date()} au {prix.index[-1].date()}")

# %%
# Rendements logarithmiques journaliers : ln(P_t / P_{t-1})
rendements = np.log(prix / prix.shift(1)).dropna()

# Volatilité annualisée = écart-type journalier x racine(252 jours de bourse)
vol_annuelle = rendements.std() * np.sqrt(252)

# Volatilité glissante sur 30 jours
vol_glissante = rendements.rolling(30).std() * np.sqrt(252)

# Drawdown : baisse par rapport au plus haut historique précédent
plus_haut = prix.cummax()
drawdown = prix / plus_haut - 1
drawdown_max = drawdown.min()

# Rendement annualisé sur la période
rendement_annuel = (prix.iloc[-1] / prix.iloc[0]) ** (252 / len(prix)) - 1

print(f"Rendement annualisé  : {rendement_annuel:.2%}")
print(f"Volatilité annualisée: {vol_annuelle:.2%}")
print(f"Drawdown maximum     : {drawdown_max:.2%}")

# %%
fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

axes[0].plot(prix, color="navy")
axes[0].set_title(f"Niveau de l'indice ({TICKER})")

axes[1].plot(vol_glissante, color="darkorange")
axes[1].axhline(vol_annuelle, color="grey", linestyle="--", label=f"Moyenne : {vol_annuelle:.1%}")
axes[1].set_title("Volatilité glissante 30 jours (annualisée)")
axes[1].legend()

axes[2].fill_between(drawdown.index, drawdown, 0, color="firebrick", alpha=0.6)
axes[2].set_title("Drawdown")

plt.tight_layout()
plt.savefig("figures/01_analyse_sous_jacent.png", dpi=150)
plt.show()

# %% [markdown]
# ## 2. Simulation Monte Carlo
#
# Modèle de Black-Scholes (mouvement brownien géométrique), sous probabilité risque-neutre :
#
# `S(t+dt) = S(t) * exp( (r - q - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z )`   avec `Z ~ N(0,1)`
#
# On calibre `sigma` sur la volatilité historique calculée à l'étape 1.

# %%
def simuler_niveaux_annuels(sigma, n_sims=N_SIMS, n_annees=MATURITE,
                            r=TAUX_SANS_RISQUE, q=DIVIDENDE, seed=SEED):
    """Simule le niveau de l'indice (en proportion du niveau initial)
    à chaque date d'observation annuelle. Résultat : tableau (n_sims, n_annees)."""
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n_sims, n_annees))
    log_rendements = (r - q - 0.5 * sigma**2) + sigma * Z   # dt = 1 an
    return np.exp(np.cumsum(log_rendements, axis=1))


def simuler_trajectoires_journalieres(sigma, n_traj=50, n_annees=MATURITE,
                                      r=TAUX_SANS_RISQUE, q=DIVIDENDE, seed=SEED):
    """Trajectoires journalières, uniquement pour les graphiques."""
    rng = np.random.default_rng(seed)
    n_pas = 252 * n_annees
    dt = 1 / 252
    Z = rng.standard_normal((n_traj, n_pas))
    log_rendements = (r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
    chemins = np.exp(np.cumsum(log_rendements, axis=1))
    return np.hstack([np.ones((n_traj, 1)), chemins])   # on ajoute le point de départ (= 1)


SIGMA = vol_annuelle   # volatilité calibrée sur l'historique
niveaux = simuler_niveaux_annuels(SIGMA)

chemins = simuler_trajectoires_journalieres(SIGMA)
annees = np.linspace(0, MATURITE, chemins.shape[1])

plt.plot(annees, chemins.T, linewidth=0.6, alpha=0.6)
plt.axhline(BARRIERE_RAPPEL, color="green", linestyle="--", label="Barrière de rappel")
plt.axhline(BARRIERE_PROTECTION, color="red", linestyle="--", label="Barrière de protection")
plt.title(f"50 trajectoires simulées (volatilité = {SIGMA:.1%})")
plt.xlabel("Années")
plt.ylabel("Niveau (base 1 = niveau initial)")
plt.legend()
plt.savefig("figures/02_trajectoires.png", dpi=150)
plt.show()

# %% [markdown]
# ## 3. Valorisation de l'autocall
#
# **Règles du produit**
# - À chaque anniversaire, si l'indice est >= barrière de rappel : le produit est **rappelé**
#   et l'investisseur reçoit le nominal + coupon x nombre d'années écoulées.
# - Si le produit n'a jamais été rappelé, à l'échéance :
#   - indice >= barrière de protection : l'investisseur récupère le nominal,
#   - sinon : il subit la baisse de l'indice (perte en capital).
#
# Le prix est la moyenne des flux actualisés sur toutes les simulations.

# %%
def valoriser_autocall(niveaux, coupon=COUPON, barriere_rappel=BARRIERE_RAPPEL,
                       barriere_protection=BARRIERE_PROTECTION, r=TAUX_SANS_RISQUE):
    n_sims, n_annees = niveaux.shape

    # Pour chaque simulation et chaque date : l'indice est-il au-dessus de la barrière de rappel ?
    rappel = niveaux >= barriere_rappel
    rappele = rappel.any(axis=1)

    # Année du rappel (1, 2, ...). Si jamais rappelé : échéance.
    annee_fin = np.where(rappele, rappel.argmax(axis=1) + 1, n_annees)

    # Flux versé à l'investisseur
    flux = np.zeros(n_sims)
    flux[rappele] = NOMINAL * (1 + coupon * annee_fin[rappele])

    non_rappele = ~rappele
    perf_finale = niveaux[:, -1]
    protege = perf_finale >= barriere_protection
    flux[non_rappele] = np.where(protege[non_rappele], NOMINAL,
                                 NOMINAL * perf_finale[non_rappele])

    # Actualisation au taux sans risque
    flux_actualises = flux * np.exp(-r * annee_fin)

    return {
        "prix": flux_actualises.mean(),
        "erreur_std": flux_actualises.std() / np.sqrt(n_sims),
        "proba_rappel_anticipe": (rappele & (annee_fin < n_annees)).mean(),
        "proba_perte_capital": (non_rappele & ~protege).mean(),
        "duree_moyenne": annee_fin.mean(),
        "repartition_fin": pd.Series(annee_fin).value_counts(normalize=True).sort_index(),
    }


resultat = valoriser_autocall(niveaux)

print("=== RÉSULTATS ===")
print(f"Prix de l'autocall           : {resultat['prix']:.2f} (nominal = {NOMINAL:.0f}) "
      f"+/- {1.96 * resultat['erreur_std']:.2f} (IC 95 %)")
print(f"Probabilité de rappel anticipé: {resultat['proba_rappel_anticipe']:.1%}")
print(f"Probabilité de perte en capital: {resultat['proba_perte_capital']:.1%}")
print(f"Durée de vie moyenne          : {resultat['duree_moyenne']:.2f} ans")

# %%
repartition = resultat["repartition_fin"]
plt.bar(repartition.index, repartition.values * 100, color="steelblue")
plt.title("Année de remboursement du produit (en % des simulations)")
plt.xlabel("Année (la dernière = échéance, rappel ou non)")
plt.ylabel("%")
plt.xticks(range(1, MATURITE + 1))
plt.savefig("figures/03_repartition_remboursement.png", dpi=150)
plt.show()

# %% [markdown]
# ## 4. Analyse de sensibilité (vue Structurer)
#
# On fait varier un paramètre à la fois et on observe l'impact sur le prix.
# Un prix **inférieur à 100** signifie que le produit vaut moins que son nominal pour l'investisseur
# (la différence est la marge potentielle de la banque).
# Un prix **supérieur à 100** signifie que le coupon est trop généreux par rapport au risque.

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

# (a) Sensibilité à la volatilité : on doit re-simuler à chaque fois
vols = np.linspace(0.10, 0.40, 13)
prix_vol = [valoriser_autocall(simuler_niveaux_annuels(v))["prix"] for v in vols]
axes[0].plot(vols * 100, prix_vol, marker="o")
axes[0].set_title("Prix selon la volatilité")
axes[0].set_xlabel("Volatilité (%)")

# (b) Sensibilité au coupon (même simulation, on change juste le coupon)
coupons = np.linspace(0.00, 0.15, 31)
prix_coupon = [valoriser_autocall(niveaux, coupon=c)["prix"] for c in coupons]
axes[1].plot(coupons * 100, prix_coupon, marker="o")
axes[1].set_title("Prix selon le coupon annuel")
axes[1].set_xlabel("Coupon (%)")

# (c) Sensibilité à la barrière de protection
barrieres = np.linspace(0.40, 0.80, 17)
prix_barriere = [valoriser_autocall(niveaux, barriere_protection=b)["prix"] for b in barrieres]
axes[2].plot(barrieres * 100, prix_barriere, marker="o")
axes[2].set_title("Prix selon la barrière de protection")
axes[2].set_xlabel("Barrière de protection (% du niveau initial)")

for ax in axes:
    ax.axhline(NOMINAL, color="grey", linestyle="--")
    ax.set_ylabel("Prix")

plt.tight_layout()
plt.savefig("figures/04_sensibilites.png", dpi=150)
plt.show()

# %%
# Coupon "d'équilibre" : celui pour lequel le produit vaut exactement son nominal (prix = 100).
# On lit cette valeur sur la courbe prix/coupon par interpolation.
coupon_equilibre = np.interp(NOMINAL, prix_coupon, coupons)

print(f"Coupon d'équilibre (prix = {NOMINAL:.0f}) : {coupon_equilibre:.2%} par an")
print(f"Coupon retenu pour le produit            : {COUPON:.2%} par an")

# %% [markdown]
# ## Conclusion et pistes d'amélioration
#
# - Le prix dépend fortement de la volatilité : plus elle est élevée, plus le risque de
#   perte en capital augmente et plus le prix de l'autocall baisse.
# - Pistes : volatilité locale ou stochastique (Heston), courbe de taux réelle,
#   observation trimestrielle, effet mémoire sur les coupons, calcul des « Greeks »
#   (delta, vega) par différences finies.
