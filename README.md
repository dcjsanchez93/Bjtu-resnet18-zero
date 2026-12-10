# ResNet-18 do zero — BJTU QuartzSand

ResNet-18 inicializada aleatoriamente, com cabeça 512 → 128 → 6. Todos os parâmetros são treinados.

## Resultados de regressão

| Modelo | MAE (p.p.) | RMSE (p.p.) | R² médio | MAE grupo (p.p.) | Tempo (s) | ≤ 5 p.p. |
|---|---:|---:|---:|---:|---:|---:|
| ResNet-18 do zero | 3.803 | 5.295 | 0.9509 | 3.273 | 331.15 | 73.15% |

[Planilha de métricas completas](resultados/metricas.csv) · [Métricas por peneira](resultados/metricas_por_peneira.csv) · [Parâmetros](resultados/parametros.csv)

## Fração predominante — análise complementar

| Modelo | Acurácia | Precision macro | Recall macro | F1 macro |
|---|---:|---:|---:|---:|
| ResNet-18 do zero | 91.15% | 0.9287 | 0.8866 | 0.8974 |

[Métricas por classe](resultados/metricas_dominante.csv)

## Arquitetura

Parâmetros totais: 11,242,950; treináveis: 11,242,950. Os círculos ocultos representam um subconjunto ilustrativo dos 128 neurônios. Na ResNet, o atalho é identidade ou projeção 1×1 quando as dimensões mudam; cinza indica extrator fixo. 

![Arquitetura](figuras/arquitetura.svg)

## Figuras

### Treinamento

![treinamento](figuras/treinamento.png)

### Erro por peneira

![erro por peneira](figuras/erro_por_peneira.png)

### Real vs estimado

![real vs estimado](figuras/real_vs_estimado.png)

### Distribuicao erros

![distribuicao erros](figuras/distribuicao_erros.png)

### Mapa erros

![mapa erros](figuras/mapa_erros.png)

### Tolerancias

![tolerancias](figuras/tolerancias.png)

### Curvas granulometricas

![curvas granulometricas](figuras/curvas_granulometricas.png)

### Matriz confusao

![matriz confusao](figuras/matriz_confusao.png)

## Dados e metodologia

BJTU QuartzSand: 484 composições e 2.420 imagens (cinco por composição), com divisão por composição: treino 338/1.690, validação 73/365 e teste 73/365. Imagens RGB de 224 × 224 px; semente 42; lote 32; 50 épocas; AdamW; MSE nos cinco passantes internos em escala 0–1. O checkpoint é selecionado pelo menor MSE de validação. O teste é utilizado apenas para avaliação.

As seis frações são convertidas em passantes acumulados via softmax e soma cumulativa. A avaliação de regressão usa 0,25; 0,5; 1; 5; 10 mm, sem os extremos fixos 0% e 100%. O limite superior de 25 mm segue o repositório de dados (o artigo informa 20 mm). A base é um piloto de areia de quartzo, não uma validação em RCD. A divisão por composição não demonstra independência física de séries de misturas.

A análise complementar de classificação deriva a fração de maior massa da curva real e prevista. São excluídos 60 registros (12 composições) com diferença entre as duas maiores frações reais ≤ 0,010001 p.p., considerando a precisão de exportação dos rótulos; permanecem 305 imagens (61 composições). Em empates previstos, `argmax` seleciona a primeira fração da fina para a grossa. Precision, recall e F1 são médias macro das seis classes; a matriz apresenta contagens por imagem, não observações independentes. A classificação não substitui a regressão. As tolerâncias de 2, 5 e 10 p.p. são descritivas, não normativas.

O R² médio é a média do R² por peneira. MAE por composição corresponde ao MAE após média das previsões de cada grupo. MSE da tabela em p.p.²; MSE de treinamento em escala 0–1. Bias = estimado − real. Os tempos foram recuperados da execução original em CUDA; o ZIP original não discrimina o tempo de extração da ResNet pré-treinada, de modo que a comparação não equivale a um benchmark de ponta a ponta. Não há latência original de inferência disponível. O novo código registra a latência média por imagem em lote, sem usá-la como resultado histórico.

## Referência

Pang, Y. E., Li, X., & Chen, Z. Y. (2024). Recognizing gradations of coarse soils based on big artificial samples and deep learning. *Soils and Foundations*, 64(6), 101526. https://doi.org/10.1016/j.sandf.2024.101526

Dataset: [BJTU Gradation Photos](https://github.com/Yuanen-Pang/BJTU-gradation-photos), equipe Xu Li, Beijing Jiaotong University. Consultar as condições de uso da fonte. Este repositório contém código e resultados derivados, não imagens originais nem pesos.

## Execução

```bash
pip install -r requirements.txt
python analise.py
```

A análise recalcula as métricas e figuras a partir dos CSVs já exportados. Para revisar, basta abrir este README ou o notebook; não é necessário treinar novamente.

Novo treinamento (opcional, com o ZIP preparado `BJTU_QuartzSand_piloto.zip` contendo `manifest.csv`, `metadata.json` e as imagens):

```bash
python treinar.py --zip BJTU_QuartzSand_piloto.zip --saida execucoes/novo_treino
```

O código de treinamento foi separado do notebook original; a execução completa exige o ZIP de imagens e não foi repetida para esta organização. O novo treinamento grava em pasta separada.

## Repositórios relacionados

- [CNN própria](https://github.com/dcjsanchez93/Bjtu-cnn-propria)
- [ResNet-18 pré-treinada](https://github.com/dcjsanchez93/Bjtu-resnet18-pre)
- [Comparação das redes](https://github.com/dcjsanchez93/Bjtu-comparativo-redes)
