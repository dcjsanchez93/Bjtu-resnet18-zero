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
