# =============================================================================
# PROJETO DE MINERAÇÃO DE DADOS
# PARTE 2: REGRAS DE ASSOCIAÇÃO COM APRIORI
# Base de dados: Wine Quality (UCI Machine Learning Repository)
# =============================================================================
#
# OBJETIVO: Descobrir regras como
#   "SE o vinho tem álcool ALTO E acidez volátil BAIXA,
#    ENTÃO a qualidade tende a ser ALTA".
#
# Para usar o Apriori, primeiro precisamos transformar os números em
# "categorias" (BAIXO, MÉDIO, ALTO). Isso porque regras de associação
# funcionam com itens, não com números contínuos.
#
# =============================================================================

# -----------------------------------------------------------------------------
# PASSO 1: Importar as bibliotecas
# -----------------------------------------------------------------------------
import pandas as pd
import matplotlib.pyplot as plt

from mlxtend.frequent_patterns import apriori, association_rules


# -----------------------------------------------------------------------------
# PASSO 2: Carregar e juntar os dados
# -----------------------------------------------------------------------------
print("=" * 70)
print("PARTE 2: REGRAS DE ASSOCIAÇÃO COM APRIORI")
print("=" * 70)

tinto = pd.read_csv("../dados/winequality-red.csv", sep=";")
branco = pd.read_csv("../dados/winequality-white.csv", sep=";")

tinto["tipo"] = "tinto"
branco["tipo"] = "branco"

vinhos = pd.concat([tinto, branco], ignore_index=True)
print(f"\nTotal de vinhos: {len(vinhos)}")


# -----------------------------------------------------------------------------
# PASSO 3: Discretizar os atributos numéricos
# -----------------------------------------------------------------------------
# "Discretizar" = transformar números em categorias.
#
# Vamos usar pd.qcut, que divide cada coluna em 3 faixas com QUANTIDADES
# parecidas de elementos: BAIXO, MEDIO, ALTO.
# Isso é melhor que dividir por valor fixo porque os dados não são uniformes.

print("\nDiscretizando os atributos em BAIXO / MEDIO / ALTO...")

# Atributos que vamos transformar em categóricos
atributos = [
    "fixed acidity", "volatile acidity", "citric acid", "residual sugar",
    "chlorides", "free sulfur dioxide", "total sulfur dioxide",
    "density", "pH", "sulphates", "alcohol"
]

# Vamos guardar tudo em uma nova tabela
vinhos_categoricos = pd.DataFrame()

for atributo in atributos:
    # qcut divide em 3 partes iguais (em quantidade) e dá nomes às faixas
    nome_curto = atributo.replace(" ", "_")
    faixas = pd.qcut(vinhos[atributo], q=3,
                     labels=[f"{nome_curto}=BAIXO",
                             f"{nome_curto}=MEDIO",
                             f"{nome_curto}=ALTO"],
                     duplicates="drop")
    vinhos_categoricos[atributo] = faixas

# Para a qualidade, vamos usar uma divisão mais simples (mais útil para regras)
# Qualidade <= 5  -> RUIM ; 6 -> MEDIA ; >= 7 -> BOA
def classificar_qualidade(q):
    if q <= 5:
        return "qualidade=RUIM"
    elif q == 6:
        return "qualidade=MEDIA"
    else:
        return "qualidade=BOA"

vinhos_categoricos["quality"] = vinhos["quality"].apply(classificar_qualidade)
vinhos_categoricos["tipo"] = vinhos["tipo"].apply(lambda t: f"tipo={t}")

print("\nExemplo do dataset categorizado (primeiras linhas):")
print(vinhos_categoricos.head())

print("\nDistribuição da qualidade após categorização:")
print(vinhos_categoricos["quality"].value_counts())


# -----------------------------------------------------------------------------
# PASSO 4: Transformar em formato "transações" (one-hot)
# -----------------------------------------------------------------------------
# O Apriori espera uma tabela onde cada COLUNA é um item e cada LINHA é
# uma transação. As células são True/False (o vinho tem aquele item ou não).
# Isso se chama "one-hot encoding".

print("\nConvertendo para formato de transações (one-hot)...")

# pd.get_dummies cria uma coluna 0/1 para cada valor possível.
# Usamos prefix="" e prefix_sep="" porque os valores já têm o nome do atributo
# embutido (ex: "alcohol=ALTO"), então não queremos prefixo extra.
transacoes = pd.get_dummies(vinhos_categoricos, prefix="", prefix_sep="")
# Converter para booleano (o Apriori prefere assim)
transacoes = transacoes.astype(bool)

print(f"Formato da tabela: {transacoes.shape}")
print(f"  - Linhas (vinhos): {transacoes.shape[0]}")
print(f"  - Colunas (itens): {transacoes.shape[1]}")


# -----------------------------------------------------------------------------
# PASSO 5: Aplicar o algoritmo Apriori
# -----------------------------------------------------------------------------
# O Apriori encontra ITEMSETS frequentes (conjuntos de itens que aparecem
# juntos com frequência).
#
# Parâmetros:
#   - min_support: percentual mínimo de transações que devem conter o conjunto
#     Ex: 0.05 = pelo menos 5% dos vinhos devem ter aquela combinação.

SUPORTE_MINIMO = 0.05
print(f"\nAplicando Apriori com suporte mínimo = {SUPORTE_MINIMO} ({SUPORTE_MINIMO*100:.0f}%)...")

itemsets = apriori(transacoes, min_support=SUPORTE_MINIMO, use_colnames=True)
print(f"Quantidade de itemsets frequentes encontrados: {len(itemsets)}")


# -----------------------------------------------------------------------------
# PASSO 6: Gerar regras de associação
# -----------------------------------------------------------------------------
# Uma regra é do tipo "A => B" (se A, então B).
#
# Métricas importantes:
#   - SUPORTE: % de transações que contêm A e B juntos
#   - CONFIANÇA: dos vinhos que têm A, qual % também tem B
#   - LIFT: quanto a regra é melhor do que adivinhar por acaso
#       lift > 1: A e B aparecem juntos mais do que o esperado (regra útil)
#       lift = 1: independentes
#       lift < 1: aparecem juntos menos do que o esperado

CONFIANCA_MINIMA = 0.6
print(f"\nGerando regras com confiança mínima = {CONFIANCA_MINIMA} ({CONFIANCA_MINIMA*100:.0f}%)...")

regras = association_rules(itemsets, metric="confidence",
                            min_threshold=CONFIANCA_MINIMA)

print(f"Quantidade de regras geradas: {len(regras)}")


# -----------------------------------------------------------------------------
# PASSO 7: Filtrar regras realmente interessantes
# -----------------------------------------------------------------------------
# Vamos focar nas regras que TÊM como consequente a qualidade do vinho
# (porque queremos entender O QUE faz um vinho ser bom ou ruim).

def tem_qualidade_no_consequente(consequentes):
    """Verifica se a regra termina em uma classificação de qualidade."""
    return any("qualidade=" in item for item in consequentes)

regras_qualidade = regras[regras["consequents"].apply(tem_qualidade_no_consequente)].copy()

# Vamos também exigir lift > 1 (regras que realmente trazem informação)
regras_qualidade = regras_qualidade[regras_qualidade["lift"] > 1]

# Ordenar pela confiança (mais altas primeiro)
regras_qualidade = regras_qualidade.sort_values("confidence", ascending=False)

print(f"\nRegras com 'qualidade' no consequente e lift > 1: {len(regras_qualidade)}")


# -----------------------------------------------------------------------------
# PASSO 8: Exibir as melhores regras
# -----------------------------------------------------------------------------
def formatar_conjunto(conjunto):
    """Transforma o frozenset em texto legível."""
    return ", ".join(sorted(list(conjunto)))

print("\n" + "=" * 70)
print("TOP 10 REGRAS — O QUE LEVA A UMA QUALIDADE ESPECÍFICA")
print("=" * 70)

top10 = regras_qualidade.head(10)
for i, (_, regra) in enumerate(top10.iterrows(), 1):
    antecedente = formatar_conjunto(regra["antecedents"])
    consequente = formatar_conjunto(regra["consequents"])
    print(f"\nRegra #{i}")
    print(f"  SE: {antecedente}")
    print(f"  ENTÃO: {consequente}")
    print(f"  Suporte = {regra['support']:.3f} | "
          f"Confiança = {regra['confidence']:.3f} | "
          f"Lift = {regra['lift']:.2f}")


# -----------------------------------------------------------------------------
# PASSO 9: Buscar especificamente regras para QUALIDADE BOA
# -----------------------------------------------------------------------------
# Como vinhos "bons" são minoria (~20% dos dados), regras com confiança alta
# para qualidade=BOA são mais difíceis. Vamos gerar um conjunto separado de
# regras com confiança menor (40%) só para descobrir associações com BOA.

print("\nBuscando regras para qualidade=BOA (com confiança >= 40%)...")
regras_baixa_conf = association_rules(itemsets, metric="confidence",
                                       min_threshold=0.40)
regras_baixa_conf = regras_baixa_conf[regras_baixa_conf["lift"] > 1.3]

regras_boa = regras_baixa_conf[
    regras_baixa_conf["consequents"].apply(
        lambda c: "qualidade=BOA" in c and len(c) == 1
    )
]
# Antecedentes pequenos (até 3 itens) para a regra ficar clara
regras_boa = regras_boa[regras_boa["antecedents"].apply(len) <= 3]
regras_boa = regras_boa.sort_values("lift", ascending=False)

print(f"Quantidade de regras encontradas para qualidade=BOA: {len(regras_boa)}")

print("\n" + "=" * 70)
print("REGRAS QUE LEVAM A UM VINHO DE QUALIDADE BOA")
print("=" * 70)

regras_boa_top = regras_boa.head(5)

for i, (_, regra) in enumerate(regras_boa_top.iterrows(), 1):
    print(f"\nRegra #{i}")
    print(f"  SE: {formatar_conjunto(regra['antecedents'])}")
    print(f"  ENTÃO: {formatar_conjunto(regra['consequents'])}")
    print(f"  Suporte = {regra['support']:.3f} | "
          f"Confiança = {regra['confidence']:.3f} | "
          f"Lift = {regra['lift']:.2f}")


# -----------------------------------------------------------------------------
# PASSO 10: Buscar regras para QUALIDADE RUIM
# -----------------------------------------------------------------------------
regras_ruim = regras_qualidade[
    regras_qualidade["consequents"].apply(
        lambda c: "qualidade=RUIM" in c
    )
]
regras_ruim_simples = regras_ruim[regras_ruim["antecedents"].apply(len) <= 3]
regras_ruim_simples = regras_ruim_simples.sort_values("confidence", ascending=False).head(5)

print("\n" + "=" * 70)
print("REGRAS QUE LEVAM A UM VINHO DE QUALIDADE RUIM")
print("=" * 70)

for i, (_, regra) in enumerate(regras_ruim_simples.iterrows(), 1):
    print(f"\nRegra #{i}")
    print(f"  SE: {formatar_conjunto(regra['antecedents'])}")
    print(f"  ENTÃO: {formatar_conjunto(regra['consequents'])}")
    print(f"  Suporte = {regra['support']:.3f} | "
          f"Confiança = {regra['confidence']:.3f} | "
          f"Lift = {regra['lift']:.2f}")


# -----------------------------------------------------------------------------
# PASSO 11: Salvar todas as regras encontradas
# -----------------------------------------------------------------------------
# Transformar os frozensets em strings legíveis antes de salvar
regras_qualidade_salvar = regras_qualidade.copy()
regras_qualidade_salvar["antecedents"] = regras_qualidade_salvar["antecedents"].apply(formatar_conjunto)
regras_qualidade_salvar["consequents"] = regras_qualidade_salvar["consequents"].apply(formatar_conjunto)

colunas_para_salvar = ["antecedents", "consequents", "support", "confidence", "lift"]
regras_qualidade_salvar[colunas_para_salvar].to_csv(
    "../resultados/regras_associacao.csv", index=False
)
print("\n\nTodas as regras salvas em: resultados/regras_associacao.csv")


# -----------------------------------------------------------------------------
# PASSO 12: Gráfico das top regras
# -----------------------------------------------------------------------------
top_para_grafico = regras_qualidade.head(10).copy()
top_para_grafico["regra"] = top_para_grafico.apply(
    lambda r: f"{formatar_conjunto(r['antecedents'])[:35]}... => {formatar_conjunto(r['consequents'])}",
    axis=1
)

plt.figure(figsize=(11, 6))
plt.barh(range(len(top_para_grafico)),
         top_para_grafico["confidence"].values,
         color="#7B1E1E", edgecolor="black")
plt.yticks(range(len(top_para_grafico)),
           [f"Regra {i+1}" for i in range(len(top_para_grafico))])
plt.xlabel("Confiança")
plt.title("Top 10 Regras de Associação (por confiança)",
          fontsize=13, fontweight="bold")
plt.gca().invert_yaxis()  # regra 1 no topo
plt.grid(True, alpha=0.3, axis="x")
plt.tight_layout()
plt.savefig("../graficos/04_top_regras.png", dpi=120, bbox_inches="tight")
plt.close()
print("Gráfico salvo: graficos/04_top_regras.png")


# Gráfico de dispersão: suporte x confiança (todas as regras)
plt.figure(figsize=(9, 6))
plt.scatter(regras_qualidade["support"], regras_qualidade["confidence"],
            c=regras_qualidade["lift"], cmap="viridis",
            s=50, alpha=0.7, edgecolors="black")
plt.colorbar(label="Lift")
plt.xlabel("Suporte")
plt.ylabel("Confiança")
plt.title("Regras de Associação: Suporte vs Confiança (cor = Lift)",
          fontsize=13, fontweight="bold")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("../graficos/05_dispersao_regras.png", dpi=120, bbox_inches="tight")
plt.close()
print("Gráfico salvo: graficos/05_dispersao_regras.png")

print("\n" + "=" * 70)
print("PARTE 2 CONCLUÍDA!")
print("=" * 70)
