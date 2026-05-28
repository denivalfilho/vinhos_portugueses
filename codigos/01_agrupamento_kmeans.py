# =============================================================================
# PROJETO DE MINERAÇÃO DE DADOS
# PARTE 1: AGRUPAMENTO DE DADOS COM K-MEANS
# Base de dados: Wine Quality (UCI Machine Learning Repository)
# =============================================================================
#
# OBJETIVO: Encontrar grupos (clusters) de vinhos com características
# físico-químicas parecidas, usando o algoritmo K-Means.
#
# =============================================================================

# -----------------------------------------------------------------------------
# PASSO 1: Importar as bibliotecas que vamos usar
# -----------------------------------------------------------------------------
import pandas as pd                                  # Para trabalhar com tabelas
import numpy as np                                   # Para cálculos numéricos
import matplotlib.pyplot as plt                      # Para fazer gráficos
import seaborn as sns                                # Para gráficos mais bonitos

from sklearn.preprocessing import StandardScaler     # Para padronizar os dados
from sklearn.cluster import KMeans                   # Algoritmo de agrupamento
from sklearn.metrics import silhouette_score         # Métrica para avaliar grupos
from sklearn.decomposition import PCA                # Para reduzir dimensões e plotar


# -----------------------------------------------------------------------------
# PASSO 2: Carregar os dados
# -----------------------------------------------------------------------------
# A base tem 2 arquivos: vinhos tintos e vinhos brancos.
# Vamos juntar os dois e criar uma coluna "tipo" para identificar.

print("=" * 70)
print("PARTE 1: AGRUPAMENTO COM K-MEANS")
print("=" * 70)

# Lendo os dois CSVs (atenção: o separador é ponto e vírgula)
tinto = pd.read_csv("../dados/winequality-red.csv", sep=";")
branco = pd.read_csv("../dados/winequality-white.csv", sep=";")

# Adicionando uma coluna para identificar o tipo do vinho
tinto["tipo"] = "tinto"
branco["tipo"] = "branco"

# Juntando as duas tabelas em uma só
vinhos = pd.concat([tinto, branco], ignore_index=True)

print(f"\nTotal de vinhos na base: {len(vinhos)}")
print(f"  - Tintos:  {len(tinto)}")
print(f"  - Brancos: {len(branco)}")
print(f"\nColunas (atributos): {list(vinhos.columns)}")
print(f"\nPrimeiras linhas dos dados:")
print(vinhos.head())


# -----------------------------------------------------------------------------
# PASSO 3: Pré-processamento dos dados
# -----------------------------------------------------------------------------
# Para o K-Means funcionar bem, precisamos:
#   (a) Selecionar só as colunas numéricas (físico-químicas)
#   (b) Padronizar os dados (deixar todos na mesma escala)
#
# Por que padronizar?
# Porque "total sulfur dioxide" pode chegar a 300, enquanto "pH" fica em torno
# de 3. Sem padronizar, a variável de valor maior dominaria o cálculo.

# Pegando só as 11 colunas físico-químicas (sem 'quality' e sem 'tipo')
colunas_fisico_quimicas = [
    "fixed acidity", "volatile acidity", "citric acid", "residual sugar",
    "chlorides", "free sulfur dioxide", "total sulfur dioxide",
    "density", "pH", "sulphates", "alcohol"
]

X = vinhos[colunas_fisico_quimicas]

# Padronizando (média 0, desvio padrão 1)
scaler = StandardScaler()
X_padronizado = scaler.fit_transform(X)

print(f"\nDados padronizados! Formato: {X_padronizado.shape}")
print("(linhas = vinhos, colunas = atributos)")


# -----------------------------------------------------------------------------
# PASSO 4: Descobrir o melhor número de clusters (K)
# -----------------------------------------------------------------------------
# Vamos usar dois critérios:
#   (a) Método do Cotovelo (Elbow): olhamos onde a curva "dobra"
#   (b) Coeficiente de Silhueta: quanto maior, melhor

print("\n" + "-" * 70)
print("Testando vários valores de K (de 2 até 8)...")
print("-" * 70)

ks = range(2, 9)
inercias = []      # Para o método do cotovelo
silhuetas = []     # Para o coeficiente de silhueta

for k in ks:
    # random_state=42 garante que sempre dê o mesmo resultado
    modelo = KMeans(n_clusters=k, random_state=42, n_init=10)
    modelo.fit(X_padronizado)

    inercia = modelo.inertia_
    silhueta = silhouette_score(X_padronizado, modelo.labels_)

    inercias.append(inercia)
    silhuetas.append(silhueta)

    print(f"K = {k} | Inércia = {inercia:8.2f} | Silhueta = {silhueta:.4f}")


# -----------------------------------------------------------------------------
# PASSO 5: Plotar os gráficos do Cotovelo e da Silhueta
# -----------------------------------------------------------------------------
fig, eixos = plt.subplots(1, 2, figsize=(13, 4))

# Gráfico do Cotovelo
eixos[0].plot(list(ks), inercias, marker="o", color="#7B1E1E", linewidth=2)
eixos[0].set_title("Método do Cotovelo", fontsize=13, fontweight="bold")
eixos[0].set_xlabel("Número de clusters (K)")
eixos[0].set_ylabel("Inércia (soma das distâncias)")
eixos[0].grid(True, alpha=0.3)

# Gráfico da Silhueta
eixos[1].plot(list(ks), silhuetas, marker="o", color="#1E5E7B", linewidth=2)
eixos[1].set_title("Coeficiente de Silhueta", fontsize=13, fontweight="bold")
eixos[1].set_xlabel("Número de clusters (K)")
eixos[1].set_ylabel("Silhueta (quanto maior, melhor)")
eixos[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("../graficos/01_cotovelo_silhueta.png", dpi=120, bbox_inches="tight")
plt.close()
print("\nGráfico salvo: graficos/01_cotovelo_silhueta.png")


# -----------------------------------------------------------------------------
# PASSO 6: Escolher K e treinar o modelo final
# -----------------------------------------------------------------------------
# Pelos gráficos, K=2 e K=3 são os candidatos mais fortes.
# Vamos usar K=3 para conseguir mais detalhes sobre os perfis de vinho.

K_ESCOLHIDO = 3
print(f"\nValor escolhido: K = {K_ESCOLHIDO}")

modelo_final = KMeans(n_clusters=K_ESCOLHIDO, random_state=42, n_init=10)
vinhos["cluster"] = modelo_final.fit_predict(X_padronizado)

print(f"\nQuantidade de vinhos em cada cluster:")
print(vinhos["cluster"].value_counts().sort_index())


# -----------------------------------------------------------------------------
# PASSO 7: Analisar o perfil de cada cluster
# -----------------------------------------------------------------------------
# Vamos calcular a MÉDIA de cada atributo dentro de cada cluster.
# Isso nos diz: "como é um vinho típico de cada grupo?"

print("\n" + "-" * 70)
print("Perfil médio de cada cluster (atributos físico-químicos)")
print("-" * 70)
perfil = vinhos.groupby("cluster")[colunas_fisico_quimicas + ["quality"]].mean()
print(perfil.round(2))

# Salvar resultados em um arquivo
perfil.round(3).to_csv("../resultados/perfil_clusters.csv")
print("\nPerfil salvo em: resultados/perfil_clusters.csv")

# Quantos vinhos tintos e brancos caíram em cada cluster?
print("\n" + "-" * 70)
print("Distribuição de tipos de vinho em cada cluster:")
print("-" * 70)
distribuicao = pd.crosstab(vinhos["cluster"], vinhos["tipo"])
print(distribuicao)
distribuicao.to_csv("../resultados/distribuicao_tipo_cluster.csv")


# -----------------------------------------------------------------------------
# PASSO 8: Visualizar os clusters em 2D usando PCA
# -----------------------------------------------------------------------------
# PCA reduz nossas 11 dimensões para apenas 2, para conseguirmos plotar.

pca = PCA(n_components=2)
X_2d = pca.fit_transform(X_padronizado)

plt.figure(figsize=(9, 6))
cores = ["#7B1E1E", "#1E5E7B", "#5E7B1E"]
for c in range(K_ESCOLHIDO):
    mascara = vinhos["cluster"] == c
    plt.scatter(X_2d[mascara, 0], X_2d[mascara, 1],
                s=12, alpha=0.5, c=cores[c], label=f"Cluster {c}")

plt.title(f"Visualização dos Clusters em 2D (PCA) — K={K_ESCOLHIDO}",
          fontsize=13, fontweight="bold")
plt.xlabel(f"Componente Principal 1 ({pca.explained_variance_ratio_[0]*100:.1f}% da variância)")
plt.ylabel(f"Componente Principal 2 ({pca.explained_variance_ratio_[1]*100:.1f}% da variância)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("../graficos/02_clusters_pca.png", dpi=120, bbox_inches="tight")
plt.close()
print("\nGráfico salvo: graficos/02_clusters_pca.png")


# -----------------------------------------------------------------------------
# PASSO 9: Comparar a qualidade média entre os clusters
# -----------------------------------------------------------------------------
plt.figure(figsize=(8, 5))
qualidade_media = vinhos.groupby("cluster")["quality"].mean()
barras = plt.bar(qualidade_media.index.astype(str), qualidade_media.values,
                 color=cores[:K_ESCOLHIDO], edgecolor="black")
plt.title("Qualidade Média por Cluster", fontsize=13, fontweight="bold")
plt.xlabel("Cluster")
plt.ylabel("Qualidade média (0 a 10)")
plt.ylim(0, 10)
for barra in barras:
    altura = barra.get_height()
    plt.text(barra.get_x() + barra.get_width()/2, altura + 0.1,
             f"{altura:.2f}", ha="center", fontweight="bold")
plt.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig("../graficos/03_qualidade_por_cluster.png", dpi=120, bbox_inches="tight")
plt.close()
print("Gráfico salvo: graficos/03_qualidade_por_cluster.png")


# Salvar o dataframe final com os clusters
vinhos.to_csv("../resultados/vinhos_com_clusters.csv", index=False)
print("\nDataset final salvo em: resultados/vinhos_com_clusters.csv")

print("\n" + "=" * 70)
print("PARTE 1 CONCLUÍDA!")
print("=" * 70)
