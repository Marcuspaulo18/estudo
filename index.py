import os
import pandas as pd
import matplotlib.pyplot as plot
import kagglehub

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
pd.set_option('display.max_colwidth', 100)
pd.set_option('display.width', 1000)



destino = kagglehub.dataset_download("tmdb/tmdb-movie-metadata")

diretoriocredito= os.path.join(destino, "tmdb_5000_credits.csv")
diretoriofilme = os.path.join(destino, "tmdb_5000_movies.csv")

df = pd.read_csv(diretoriofilme)
dc = pd.read_csv(diretoriocredito)

dc.columns = ['id','title','cast','crew']

datasetunico = dc.merge(df ,on='id')


# print(datasetunico.columns)
#resultado do merge entre o csv de filmes e creditos
#print(datasetunico.head())

#classificação ponderada do IMDB
#C é o voto médio global, utilizando todos os dados disponíveis;
C= datasetunico['vote_average'].mean()
# print('voto medio global:',C.round(2))
#
# #m é o número mínimo de votos exigidos para serem listados no gráfico;
m= datasetunico['vote_count'].quantile(0.9)
# print("numero minimo de votos:",m.round(2))
#
filmesvalidos = datasetunico.copy().loc[datasetunico['vote_count'] >=m]


#top 10 filmes
def pesosnota(x,m=m,C=C):
    v = x['vote_count']
    R = x['vote_average']
    return (v/(v+m)* R)+(m/m+v *C)

#filtro baseado no score
# filmesvalidos['score'] = filmesvalidos.apply(pesosnota, axis=1)
# filmesvalidos = filmesvalidos.sort_values('score',ascending=False)
# print(filmesvalidos[['title_x','vote_count','vote_average','score']].head(10))

#filtro baseado na media de avaliações
# datasetunico2 = datasetunico.sort_values('vote_count',ascending=False)
# print(datasetunico2[['title_x','vote_count','vote_average']].head(10))


#grafico em matplotlib com base em popularidade

popularidade = datasetunico.sort_values('popularity',ascending=False).head(10)

plot.figure(figsize=(12,4))
plot.barh(popularidade['title_x'],popularidade['popularity'],align='center',color='red')
plot.gca().invert_yaxis()
plot.xlabel('popularidade')
plot.title('filmes mais populares')
plot.show()

#print(filmesvalidos.columns)