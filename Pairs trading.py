# -*- coding: utf-8 -*-
"""
Created on Tue Aug 12 09:22:17 2025

@author: Youssef
"""


"""algo de Pairs Trading"""
"""
cest une strategie de trading statistique basee sur le mean reversion (retour a la moyenne) qui exploite les ecarts temporaires entre deux actifs financiers cointegres

COINTEGRATION :: deux series temporelles sont cointegrees si une combinaise lineaire de leurs prix est stationnaire IE revient toujours a la moyenne
on utilise le test de Engle-Granger dans le test de cointegration


"""

# Data manipulation
import numpy as np
import pandas as pd

# Visualization
import matplotlib.pyplot as plt

# Data fetching
import yfinance as yf

# Statistics/Cointegration
import statsmodels.api as sm
#StatsModels est une bibliothèque Python pour l'estimation de modèles statistiques et les tests statistiques.
from statsmodels.tsa.stattools import coint
#Cointegration est un test statistique qui vérifie si deux séries temporelles ont une relation à long terme (même si elles ne sont pas corrélées à court terme)

# Date handling
from datetime import datetime, timedelta

"""
Objectifs du Modèle
Exploiter les inefficiences	Capitaliser sur les écarts temporaires entre deux actifs liés.
Réduire le risque systémique	Le hedge (couverture) entre X et Y annule une partie du risque de marché.
Générer des rendements alpha	Rendements indépendants de la direction du marché (stratégie alternative).
Minimiser la volatilité	Le spread est moins volatile que les prix individuels des actifs.
"""


class PairsTradingStrategy :
    def __init__(self):
        self.pair = None               # Stockera les symboles des 2 actifs (ex: ['AAPL', 'MSFT'])
        self.half_life = None          # Durée de demi-vie de retour à la moyenne (calculée après)
        self.lookback = 60             # Période (en jours) pour les moyennes mobiles
        self.z_window = 20             # Fenêtre temporelle pour calculer le z-score
        self.entry_threshold = 2.0     # Seuil d'entrée (z-score > 2 = vendre, < -2 = acheter)
        self.exit_threshold = 0.5      # Seuil de sortie (|z-score| < 0.5 = fermer position)
        self.positions = {}            # Dictionnaire pour suivre les positions ouvertes
    
    """
    Cette méthode récupère les données historiques pour une paire d'actifs financiers en utilisant l'API Yahoo Finance. Voici une analyse détaillée :
    """
    def fetch_data(self, ticker1, ticker2, start_date, end_date):
        """Fetch historical data for two assets"""
        data = yf.download([ticker1, ticker2], start=start_date, end=end_date)['Adj Close']
        #Utilise la fonction download() de yfinance
        #Télécharge les données pour les deux tickers simultanément
        #Retourne un DataFrame avec plusieurs colonnes (Open, High, Low, Close, Adj Close, Volume)
        #ADJ CLOSE Ne conserve que les cours ajustés (qui tiennent compte des splits et dividendes) Donne une vision plus précise de la performance réelle
        data.columns = [ticker1, ticker2]
        #Assigne des noms clairs aux colonnes du DataFrame
        #Permet un accès facile avec data['AAPL'] par exemple
        return data.dropna()
        #Supprime les lignes avec valeurs manquantes (NaN)
        #Garantit des données propres pour l'analyse
    
    """
    ticker1 : Symbole boursier du premier actif (ex: "AAPL")

ticker2 : Symbole boursier du second actif (ex: "MSFT")

start_date : Date de début au format 'YYYY-MM-DD'

end_date : Date de fin au format 'YYYY-MM-DD'
    """
    
    def test_cointegration(self, series1, series2):
        """Test for cointegration between two series"""
        score, pvalue, _ = coint(series1, series2)
        return pvalue
    #Si la pvalue est inferieur a 0.05 les series sont cointegrees sinon il ny a pas de cointegration significative
    
    def calculate_spread(self, series1, series2):
       """Cette méthode calcule le spread (écart) entre deux séries financières en utilisant une régression linéaire OLS (Ordinary Least Squares)"""
       series1 = sm.add_constant(series1)
       #Ajoute une colonne de '1' pour l'intercept (terme constant) dans la régression
       #Transforme la série en une matrice [1, X] pour la régression
       model = sm.OLS(series2, series1).fit()
       #Effectue une régression linéaire où series2 est la variable dépendante (Y)
       #series1 (avec constante) est la variable indépendante (X)
       #.fit() estime les paramètres du modèle
       series1 = series1.iloc[:, 1]
       #Après la régression, on récupère la série originale (sans la colonne de constante)
       #iloc[:, 1] sélectionne la deuxième colonne (la première étant la constante)
       spread = series2 - model.params[1] * series1 - model.params[0]
       #Formule : Spread = Y - (β*X + α)
       #model.params[1] : coefficient de régression (β, hedge ratio)
       #model.params[0] : intercept (α)
       return spread, model.params[1], model.params[0]
       #spread : série temporelle de l'écart entre les deux actifs
       #model.params[1] : hedge ratio (combien d'unités de X pour couvrir Y)
       #model.params[0] : terme constant de la relation

       
    def calculate_half_life(self, spread):
        """Calculate half-life of mean reversion"""
        # Crée une version décalée (lag) du spread (décalage d'une période)
        spread_lag = spread.shift(1)
        #On veut modéliser comment le spread actuel dépend de sa valeur précédente pour mesurer la force de rappel vers la moyenne.
        
        # Gère le premier élément qui devient NaN après le décalage 
        # en le remplissant par la seconde valeur
        spread_lag.iloc[0] = spread_lag.iloc[1]
        
        
        # Calcule la différence entre le spread actuel et le spread décalé
        # Ceci représente le changement (Δ) du spread entre deux périodes
        spread_ret = spread - spread_lag   
        
        
        # Corrige le premier élément de spread_ret (devenu NaN) 
        # avec la seconde valeur
        spread_ret.iloc[0] = spread_ret.iloc[1]
        
        
        # Prépare la matrice X pour la régression en ajoutant une colonne de 1
        # (pour l'intercept) à spread_lag
        spread_lag2 = sm.add_constant(spread_lag)
        
        
        # Crée le modèle OLS (Ordinary Least Squares) où:
        # - spread_ret est la variable dépendante (y)
        # - spread_lag2 est la matrice des variables indépendantes (X)
        model = sm.OLS(spread_ret, spread_lag2)
    
    # Effectue l'estimation des paramètres par régression linéaire
        res = model.fit()
    
    # Calcule le half-life à partir du coefficient β (res.params[1])
    # Formule: half-life = -ln(2)/β
        halflife = -np.log(2) / res.params[1]
    
    # Retourne le half-life calculé
        return halflife
       
    def generate_signals(self, zscore):
    #Génère des signaux de trading basés sur le z-score
    #Le z-score dans le contexte du pairs trading est une mesure statistique cruciale qui indique à combien d'écarts-types le spread se trouve par rapport à sa moyenne
    # Initialise une série de signaux à 0 (pas de position)
        signals = pd.Series(0, index=zscore.index)
        # cette initialisation à 0 est le point de départ neutre de votre stratégie, qui sera ensuite modulé par les règles de trading.
        
    
    # Signal de vente (short) quand le z-score dépasse le seuil d'entrée positif
    # Cette ligne déclenche un signal de vente (-1) lorsque le z-score du spread dépasse un seuil prédéfini generalement 2.0
        signals[zscore > self.entry_threshold] = -1 # Sélectionne les dates où le z-score dépasse le seuil.
        # Short the spread
        #Si z-score > 2.0 (le spread est anormalement haut par rapport à sa moyenne historique)
        #-1 est une convention pour représenter une position short (vente) sur le spread.
    
    # Signal d'achat (long) quand le z-score passe sous le seuil d'entrée négatif
        signals[zscore < -self.entry_threshold] = 1  
        """exactement le miroir de la precedente"""
    
    # Signal de sortie (fermeture position) quand le z-score revient près de zéro
        signals[(zscore < self.exit_threshold) & (zscore > -self.exit_threshold)] = 0  # Exit positions
    
    # Remplit vers l'avant pour maintenir la position jusqu'au prochain signal
        signals = signals.ffill()
    
        return signals
  
    
#Cette approche systématise la stratégie "vendre haut, acheter bas" en se basant sur des statistiques robustes plutôt que sur des intuitions."""
       
    def backtest(self, ticker1, ticker2, start_date, end_date): #Cette méthode implémente le backtest complet d'une stratégie de pairs trading
        # Fetch data signifie récupérer les données historiques des deux actifs que vous souhaitez trader
        data = self.fetch_data(ticker1, ticker2, start_date, end_date)
        series1, series2 = data[ticker1], data[ticker2]
        
        # Test for cointegration
        pvalue = self.test_cointegration(series1, series2) 
        """
        Test de cointégration :
Cette méthode vérifie si deux séries temporelles (les prix de vos actifs) ont une relation stable à long terme, même si elles divergent à court terme.
Une p-value faible (< 0.05) indique que les actifs sont cointégrés (bon candidat pour le Pairs Trading).

Une p-value élevée (> 0.05) suggère qu'ils ne sont pas cointégrés (stratégie risquée).

       
 """
        print(f"Cointegration p-value: {pvalue:.4f}")
        if pvalue > 0.05:
            print("Series are not cointegrated at 95% confidence level")
            return None
        
     # Cette partie du code calcule le spread (écart) entre les deux actifs et le hedge ratio (ratio de couverture)
        spread, hedge_ratio, intercept = self.calculate_spread(series1, series2)
        """
        Hedge Ratio :

Détermine la proportion exacte pour construire un portefeuille market-neutral.
Spread Stationnaire :
Permet d'identifier des opportunités de trading quand le spread s'écarte de sa moyenne.


        """
       
# Calculate half-life
        halflife = self.calculate_half_life(spread)
        #La demi-vie (half-life) mesure combien de temps il faut en moyenne pour que le spread revienne à la moitié de son écart initial par rapport à sa moyenne
        self.half_life = int(halflife)
        #convertir le halflife qui est un float en entier, partie entiere
        #Plus la valeur est faible, plus le mean reversion est rapide
        print(f"Half-life of mean reversion: {self.half_life} days")       
       
        #calcul du zscore
        zscore = self.calculate_zscore(spread)
        
        signals = self.generate_signals(zscore)
        #va servir a creer une serie de 0,1,-1 en fonction du zscore
       
        returns1 = series1.pct_change()  # Rendements de l'actif 1
        returns2 = series2.pct_change()  # Rendements de l'actif 2
        
 # Initialise une série de 0 avec les mêmes dates que returns1
        strategy_returns = pd.Series(0, index=returns1.index)
        #Créer un conteneur vide avec les mêmes dates que vos données, pour y stocker les rendements jour par jour.

# Cas LONG : Quand signal = 1 → returns2 - hedge_ratio*returns1
        strategy_returns[signals == 1] = (returns2 - hedge_ratio * returns1)[signals == 1]

# Cas SHORT : Quand signal = -1 → -returns2 + hedge_ratio*returns1
        strategy_returns[signals == -1] = (-returns2 + hedge_ratio * returns1)[signals == -1]
        
        cumulative_strategy_returns = (1 + strategy_returns).cumprod()
        cumulative_asset1_returns = (1 + returns1).cumprod()
        cumulative_asset2_returns = (1 + returns2).cumprod()
        
        plt.figure(figsize=(15, 10))
       
        plt.subplot(3, 1, 1)
        plt.title('Asset Prices')
        plt.plot(series1, label=ticker1)
        plt.plot(series2, label=ticker2)
        plt.legend()
       
        plt.subplot(3, 1, 2)
        plt.title('Spread and Z-Score')
        plt.plot(spread, label='Spread')
        plt.plot(zscore, label='Z-Score')
        plt.axhline(self.entry_threshold, color='r', linestyle='--')
        plt.axhline(-self.entry_threshold, color='r', linestyle='--')
        plt.axhline(self.exit_threshold, color='g', linestyle='--')
        plt.axhline(-self.exit_threshold, color='g', linestyle='--')
        plt.legend()
        
       
        plt.subplot(3, 1, 3)
        plt.title('Cumulative Returns')
        plt.plot(cumulative_strategy_returns, label='Strategy')
        plt.plot(cumulative_asset1_returns, label=ticker1)
        plt.plot(cumulative_asset2_returns, label=ticker2)
        plt.legend()
        
        plt.tight_layout()
        plt.show()
       
       # Performance metrics
        total_return = cumulative_strategy_returns[-1] - 1
        annualized_return = (1 + total_return) ** (252 / len(strategy_returns)) - 1
        sharpe_ratio = np.sqrt(252) * strategy_returns.mean() / strategy_returns.std()
        
        print("\nPerformance Metrics:")
        print(f"Total Return: {total_return:.2%}")
        print(f"Annualized Return: {annualized_return:.2%}")
        print(f"Sharpe Ratio: {sharpe_ratio:.2f}")
        
        return {
            'data': data,
            'spread': spread,
            'zscore': zscore,
            'signals': signals,
            'returns': strategy_returns,
            'cumulative_returns': cumulative_strategy_returns,
            'metrics': {
                'total_return': total_return,
                'annualized_return': annualized_return,
                'sharpe_ratio': sharpe_ratio
            }
        }
    
    # Example usage
if __name__ == "__main__":
    strategy = PairsTradingStrategy()
    
    # Define the pair and date range
    ticker1 = "AAPL"
    ticker2 = "MSFT"
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365 * 3)  # 3 years of data
    
    # Run backtest
    results = strategy.backtest(ticker1, ticker2, start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d'))
