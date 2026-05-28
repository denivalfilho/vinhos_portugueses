# Análise da Qualidade de Vinhos Portugueses

Projeto de **Mineração de Dados** que aplica duas técnicas clássicas sobre a base pública **Wine Quality** (UCI Machine Learning Repository): agrupamento com **K-Means** e regras de associação com **Apriori**. O objetivo é descobrir perfis naturais de vinhos e identificar quais características físico-químicas estão associadas a vinhos de qualidade boa ou ruim.

## Sobre a base de dados

- **Fonte:** UCI Machine Learning Repository — Wine Quality Data Set
- **Registros:** 6.497 vinhos portugueses da região do Vinho Verde (1.599 tintos + 4.898 brancos)
- **Atributos:** 11 variáveis físico-químicas (teor de álcool, acidez volátil, açúcar residual, pH, cloretos, densidade, entre outras) + uma nota de qualidade de 0 a 10 atribuída por especialistas

## Técnicas aplicadas

**Agrupamento — K-Means.** Os 11 atributos foram padronizados (Z-score) e o algoritmo foi testado para K de 2 a 8, escolhendo-se K=3 com base no método do cotovelo e no coeficiente de silhueta.

**Regras de associação — Apriori.** As variáveis contínuas foram discretizadas em faixas (BAIXO, MÉDIO, ALTO) e a qualidade categorizada em RUIM, MÉDIA e BOA. O algoritmo foi aplicado com suporte e confiança mínimos, avaliando as regras pelo lift.

## Principais resultados

- O K-Means encontrou **3 perfis** de vinho: brancos doces de baixo álcool, tintos, e brancos secos de alto álcool (este último com a melhor qualidade média).
- Sem receber a informação do tipo, o algoritmo separou tintos e brancos com **mais de 96% de pureza**.
- O **álcool alto** apareceu em todas as regras de qualidade BOA — é o principal indicador positivo.
- A combinação **álcool baixo + acidez volátil alta** é o padrão mais associado à qualidade RUIM.

## Estrutura do repositório

```
.
├── codigos/                    scripts Python (K-Means e Apriori)
│   ├── 01_agrupamento_kmeans.py
│   └── 02_regras_associacao.py
├── dados/                      base Wine Quality (CSV)
├── graficos/                   imagens geradas pelos scripts
├── resultados/                 CSVs com tabelas finais
├── Relatorio_Final.docx        relatório completo
├── Descricao_Projeto.docx      descrição do projeto
├── Apresentacao.pptx           slides da apresentação
├── Roteiro_Apresentacao.docx   guia de apoio para a apresentação
└── requirements.txt            dependências Python
```

## Como executar

```bash
pip install -r requirements.txt

cd codigos
python 01_agrupamento_kmeans.py
python 02_regras_associacao.py
```

Os scripts geram automaticamente os gráficos em `graficos/` e os arquivos de resultado em `resultados/`.

## Tecnologias

Python · pandas · numpy · scikit-learn · mlxtend · matplotlib · seaborn

## Autores

- Denival Biotto Filho
- Filipe Gomes Ferreira
- Luan Vitor Pereira Rocha
