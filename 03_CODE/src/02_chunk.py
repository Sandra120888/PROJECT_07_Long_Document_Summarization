import dash
from dash import dcc, html
from dash.dependencies import Input, Output
import plotly.express as px
import pandas as pd

# 1. Chargement des vraies données (assure-toi que train.csv est dans le même dossier)
# df = pd.read_csv('train.csv', parse_dates=['date'])
# Pour l'exemple ou si le fichier est trop lourd, on peut prendre un échantillon :
# df = pd.read_csv('train.csv', nrows=5000, parse_dates=['date'])

# Simulation pour que le code tourne immédiatement si tu n'as pas encore branché le CSV :
df = pd.DataFrame({
    'date': ['2016-01-01', '2016-01-02', '2016-01-03', '2016-01-01', '2016-01-02', '2016-01-03'],
    'store_nbr': [1, 1, 1, 2, 2, 2],
    'sales': [1200, 1350, 1100, 800, 950, 1020]
})
df['date'] = pd.to_datetime(df['date'])

# 2. Initialisation de l'application Dash
app = dash.Dash(__name__)

# 3. Mise en page (Layout) avec le menu déroulant (Dropdown)
app.layout = html.Div(children=[
    html.H1(children='Tableau de bord interactif - Corporación Favorita', 
            style={'textAlign': 'center', 'color': '#2c3e50'}),
    
    html.P(children='Projet TP - Visualisation interactive avec Plotly Dash', 
           style={'textAlign': 'center', 'color': '#7f8c8d'}),
    
    # Filtre interactif (Dropdown) par numéro de magasin
    html.Div([
        html.Label('Sélectionner un Magasin :', style={'fontWeight': 'bold'}),
        dcc.Dropdown(
            id='store-dropdown',
            options=[{'label': f'Magasin {str(s)}', 'value': s} for s in sorted(df['store_nbr'].unique())],
            value=df['store_nbr'].unique()[0], # Valeur par défaut
            clearable=False
        )
    ], style={'width': '50%', 'margin': '0 auto', 'paddingBottom': '20px'}),
    
    # Conteneur pour les graphiques
    html.Div([
        dcc.Graph(id='sales-line-graph')
    ], style={'width': '48%', 'display': 'inline-block'}),

    html.Div([
        dcc.Graph(id='sales-bar-graph')
    ], style={'width': '48%', 'display': 'inline-block'})
])

# 4. Callback pour rendre le dashboard interactif
@app.callback(
    [Output('sales-line-graph', 'figure'),
     Output('sales-bar-graph', 'figure')],
    [Input('store-dropdown', 'value')]
)
def update_graphs(selected_store):
    # Filtrer les données selon le magasin choisi
    filtered_df = df[df['store_nbr'] == selected_store]
    
    # Création du graphique en ligne (Évolution temporelle)
    fig_line = px.line(filtered_df, x='date', y='sales', 
                       title=f'Évolution des Ventes - Magasin {selected_store}',
                       markers=True)
    
    # Création du graphique en barres (Comparaison globale ou agrégée)
    fig_bar = px.bar(filtered_df, x='date', y='sales', 
                     title=f'Volume des Ventes Journalières - Magasin {selected_store}')
    
    return fig_line, fig_bar

# 5. Lancement du serveur local
if __name__ == '__main__':
    app.run(debug=True, port=8050)