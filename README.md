# Pricing d'un produit structuré (Autocall) en Python

Projet personnel en finance de marché : analyse d'un indice actions et valorisation d'un
autocall par simulation Monte Carlo.

## Objectif
Comprendre comment une banque valorise un produit structuré, et mesurer l'impact des
paramètres (volatilité, coupon, barrière de protection) sur son prix.

## Le produit étudié
- Sous-jacent : Euro Stoxx 50 (modifiable)
- Maturité : 5 ans, observation annuelle
- Rappel anticipé si l'indice est au-dessus de 100 % du niveau initial → nominal + 6 % par année écoulée
- Protection du capital jusqu'à une baisse de 40 % (barrière à 60 %) à l'échéance

## Méthode
1. **Analyse du sous-jacent** : rendements, volatilité historique, drawdown (`pandas`, `yfinance`)
2. **Simulation Monte Carlo** : 10 000 trajectoires, mouvement brownien géométrique calibré sur la volatilité historique (`numpy`)
3. **Valorisation** : moyenne des flux actualisés, probabilité de rappel anticipé et de perte en capital
4. **Sensibilités** : prix en fonction de la volatilité, du coupon et de la barrière, calcul du coupon d'équilibre

## Résultats
> À compléter avec tes chiffres et tes graphiques (dossier `figures/`).

![Analyse du sous-jacent](figures/01_analyse_sous_jacent.png)
![Sensibilités](figures/04_sensibilites.png)

## Limites
- Volatilité, taux et dividendes constants (modèle de Black-Scholes)
- Pas de risque de crédit de l'émetteur ni de marge de la banque
- Volatilité historique utilisée à la place de la volatilité implicite

## Pistes d'amélioration
Volatilité stochastique (Heston), courbe de taux, observations trimestrielles, coupons à effet mémoire, Greeks.

## Utilisation
Ouvrir `pricer_autocall.py` dans Google Colab (ou le lancer avec `python pricer_autocall.py`).

```bash
pip install yfinance pandas numpy matplotlib
```
Ce projet a été réalisé dans un but d'apprentissage, avec l'aide d'un assistant IA (Claude)
pour la conception et l'écriture du code. J'ai exécuté le code, analysé les résultats
et rédigé ce document.
