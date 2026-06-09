import os
import pandas as pd
import matplotlib.pyplot as plot
import kagglehub
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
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

vetor = TfidfVectorizer(stop_words='english')
#vetor = TfidfVectorizer(stop_words='portuguese')

datasetunico['overview'] = datasetunico['overview'].fillna('')
matrixvetorial = vetor.fit_transform(datasetunico['overview'])

# print(matrixvetorial.shape)
#valida pela formula da similiridade do cosseno
similiridadecosseno = cosine_similarity(matrixvetorial,matrixvetorial)

indices = pd.Series(datasetunico.index,index=datasetunico['title_x']).drop_duplicates()

from difflib import get_close_matches


def recomendacos(title, similiridadecosseno=similiridadecosseno):

    titulosvalidos = list(indices.keys())

    buscaaproximada = get_close_matches(title, titulosvalidos, n=1, cutoff=0.6)

    if not buscaaproximada:
        return f"Nenhum filme encontrado parecido com '{title}'. Tente novamente!"

    titulocorrigido = buscaaproximada[0]

    if titulocorrigido.lower() != title.lower():
        print(f"-> Mostrando recomendações para: '{titulocorrigido}'\n")

    idx = indices[titulocorrigido]
    similiridadepontuacao = list(enumerate(similiridadecosseno[idx]))
    similiridadepontuacao = sorted(
        similiridadepontuacao, key=lambda x: x[1], reverse=True
    )
    similiridadepontuacao = similiridadepontuacao[1:11]
    indicesfilme = [i[0] for i in similiridadepontuacao]
    return datasetunico["title_x"].iloc[indicesfilme]

print(recomendacos('Persona'))

# print(similiridadecosseno)