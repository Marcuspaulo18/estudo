import os
import pandas as pd
import matplotlib.pyplot as plot
import kagglehub

# Imports necessários para o Machine Learning (K-means e Escalonamento)
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Configurações do Pandas
pd.set_option('display.max_columns', None)
pd.set_option('display.max_colwidth', 100)
pd.set_option('display.width', 1000)

# Carga dos dados (TMDB)
destino = kagglehub.dataset_download("tmdb/tmdb-movie-metadata")
diretoriocredito = os.path.join(destino, "tmdb_5000_credits.csv")
diretoriofilme = os.path.join(destino, "tmdb_5000_movies.csv")

df = pd.read_csv(diretoriofilme)
dc = pd.read_csv(diretoriocredito)
dc.columns = ['id', 'title', 'cast', 'crew']
datasetunico = dc.merge(df, on='id')

# --- PREPARAÇÃO DOS DADOS PARA O K-MEANS ---

# 1. Selecionamos as colunas numéricas relevantes e removemos valores nulos
df_cluster = datasetunico[['title_x', 'popularity', 'vote_average']].dropna().copy()

# Filtro opcional: remover filmes com quase nenhum voto para não distorcer as notas médias (ex: notas 10 com 1 voto)
m_minimo = datasetunico['vote_count'].quantile(0.25)
df_cluster = datasetunico.loc[datasetunico['vote_count'] >= m_minimo][['title_x', 'popularity', 'vote_average']].dropna().copy()

# 2. Escalonamento dos dados (coloca Popularidade e Nota na mesma ordem de grandeza)
scaler = StandardScaler()
dados_escalonados = scaler.fit_transform(df_cluster[['popularity', 'vote_average']])

# --- APLICAÇÃO DO K-MEANS (APRENDIZAGEM NÃO SUPERVISIONADA) ---

# Vamos definir 4 clusters para mapear o comportamento dos filmes
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df_cluster['cluster'] = kmeans.fit_predict(dados_escalonados)

# Exemplo de como visualizar quais filmes caíram em cada grupo
print("Exemplo de filmes por Cluster:")
for i in range(4):
    print(f"\n--- CLUSTER {i} ---")
    print(df_cluster[df_cluster['cluster'] == i][['title_x', 'popularity', 'vote_average']].head(3))

# --- PLOTAGEM DO GRÁFICO DE DISPERSÃO (SCATTER PLOT) ---

plot.figure(figsize=(10, 6))

# Define cores diferentes para cada um dos 4 clusters usando um mapa de cores (cmap)
scatter = plot.scatter(
    df_cluster['popularity'],
    df_cluster['vote_average'],
    c=df_cluster['cluster'],
    cmap='viridis',
    alpha=0.6,
    edgecolors='w',
    s=50
)

# Configurações estéticas do gráfico
plot.title('Agrupamento de Filmes (K-means): Popularidade vs Nota Média', fontsize=14, pad=15)
plot.xlabel('Popularidade', fontsize=12)
plot.ylabel('Nota Média (Vote Average)', fontsize=12)
plot.grid(True, linestyle='--', alpha=0.5)

# Adiciona uma legenda automática para os clusters
plot.legend(*scatter.legend_elements(), title="Clusters", loc="lower right")

# Ajuste do eixo X caso haja algum outlier extremo de popularidade (ex: Deadpool, Minions)
# que "esmague" o resto do gráfico para o canto esquerdo.
plot.xlim(-5, 300)

plot.show()