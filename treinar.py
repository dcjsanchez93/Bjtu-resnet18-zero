# Bibliotecas
from dataclasses import dataclass, asdict
from pathlib import Path
import argparse
import io
import json
import os
import random
import time
import zipfile
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import resnet18, ResNet18_Weights

# Configuração e validação
FRACOES = ['f_10_25', 'f_5_10', 'f_1_5', 'f_0_5_1', 'f_0_25_0_5', 'f_0_075_0_25']
PASSANTES = ['p_0_075', 'p_0_25', 'p_0_5', 'p_1', 'p_5', 'p_10', 'p_25']
PENEIRAS = np.array([0.075, 0.25, 0.5, 1, 5, 10, 25])

@dataclass(frozen=True)
class Configuracao:
    semente: int = 42
    resolucao: int = 224
    batch: int = 32
    epocas: int = 50
    lr: float = 0.001
    weight_decay: float = 0.01


def verificar(condicao, mensagem):
    if not bool(condicao):
        raise ValueError(mensagem)

def validar_manifesto(df, meta, nomes_zip=None):
    obrigatorias = ['image_path', 'source_path', 'split', 'group_id'] + FRACOES + PASSANTES
    verificar(set(obrigatorias).issubset(df.columns), 'Manifesto sem todas as colunas necessárias.')
    verificar(not df[obrigatorias].isna().any().any(), 'Manifesto contém valores ausentes.')
    verificar(np.allclose(meta['sieves_mm'], PENEIRAS), 'Aberturas de peneiras diferentes do piloto.')
    verificar(set(df['split']) == {'train', 'val', 'test'}, 'São necessários treino, validação e teste.')
    verificar(not df['image_path'].duplicated().any(), 'Caminhos de imagens repetidos.')
    verificar(not df['source_path'].duplicated().any(), 'Caminhos originais repetidos.')
    verificar(df.groupby('group_id')['split'].nunique().max() == 1,
              'Uma composição aparece em mais de uma partição.')
    verificar(df.groupby('group_id')[FRACOES].nunique().max().max() == 1,
              'Rótulos diferentes dentro do mesmo grupo.')
    verificar(df.groupby(FRACOES, dropna=False)['split'].nunique().max() == 1,
              'Composições iguais aparecem em partições distintas.')
    f = df[FRACOES].to_numpy(float)
    p = df[PASSANTES].to_numpy(float)
    verificar(np.isfinite(f).all() and np.isfinite(p).all(), 'Rótulos não finitos.')
    verificar((f >= 0).all() and (f <= 100).all(), 'Frações fora do intervalo de 0 a 100%.')
    verificar(np.allclose(f.sum(axis=1), 100, rtol=0, atol=1e-5), 'Frações não somam 100%.')
    verificar(np.allclose(p[:, 1:], np.cumsum(f[:, ::-1], axis=1), rtol=0, atol=1e-5),
              'Passantes não correspondem à soma das frações, da fina para a grossa.')
    verificar(np.allclose(p[:, 0], 0) and np.allclose(p[:, -1], 100), 'Extremos incorretos.')
    if nomes_zip is not None:
        verificar(set(df['image_path']).issubset(nomes_zip), 'Há imagens ausentes no ZIP.')

# Arquitetura
def criar_cabeca():
    return nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 6))

# Preparação e treinamento
def fixar_semente(semente):
    random.seed(semente)
    np.random.seed(semente)
    torch.manual_seed(semente)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(semente)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def curva(logits):
    return torch.softmax(logits, dim=1).flip(1).cumsum(1)[:, :5]


def carregar_imagens(arquivo_zip, df, split, resolucao):
    tabela = df[df.split == split].reset_index(drop=True)
    x = np.empty((len(tabela), 3, resolucao, resolucao), dtype=np.uint8)
    with zipfile.ZipFile(arquivo_zip) as z:
        for i, caminho in enumerate(tabela.image_path):
            with z.open(caminho) as arq, Image.open(arq) as img:
                img = img.convert('RGB').resize((resolucao, resolucao), Image.Resampling.BILINEAR)
                x[i] = np.asarray(img).transpose(2, 0, 1)
    y = tabela[PASSANTES[1:-1]].to_numpy(np.float32) / 100
    print(split, x.shape, 'carregado', flush=True)
    return torch.from_numpy(x), torch.from_numpy(y), tabela


class Experimento:
    def __init__(self, config, saida):
        self.cfg, self.saida = config, saida
        self.dispositivo = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if self.dispositivo.type == 'cpu':
            torch.set_num_threads(min(4, os.cpu_count() or 1))
        self.media = torch.tensor([.485, .456, .406], device=self.dispositivo).view(1, 3, 1, 1)
        self.desvio = torch.tensor([.229, .224, .225], device=self.dispositivo).view(1, 3, 1, 1)
        self.historicos, self.modelos, self.tempos, self.melhores = {}, {}, {}, {}

    def entrada(self, x):
        return (x.to(self.dispositivo, non_blocking=True).float() / 255 - self.media) / self.desvio

    def loader(self, x, y, embaralhar=False):
        return DataLoader(TensorDataset(x, y), batch_size=self.cfg.batch, shuffle=embaralhar,
                          generator=torch.Generator().manual_seed(self.cfg.semente), num_workers=0,
                          pin_memory=self.dispositivo.type == 'cuda')

    def sincronizar(self):
        if self.dispositivo.type == 'cuda':
            torch.cuda.synchronize(self.dispositivo)

    def predizer(self, modelo, conjuntos, transformacao):
        modelo.eval()
        with torch.no_grad():
            return torch.cat([curva(modelo(transformacao(x))).cpu()
                              for x, _ in self.loader(*conjuntos)]).numpy()

    def extrair(self, extrator, conjuntos):
        extrator.eval()
        with torch.no_grad():
            return torch.cat([extrator(self.entrada(x)).cpu()
                              for x, _ in self.loader(*conjuntos)])

    def treinar(self, nome, modelo, conjuntos, transformacao, tempo_extra=0):
        modelo = modelo.to(self.dispositivo)
        opt = torch.optim.AdamW(modelo.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay,
                               betas=(0.9, 0.999), eps=1e-8, amsgrad=False)
        perda = nn.MSELoss()
        lt = self.loader(*conjuntos['train'], embaralhar=True)
        melhor, linhas = float('inf'), []
        arquivo = self.saida / f'{nome}_melhor.pt'
        self.sincronizar(); t0 = time.perf_counter()
        for ep in range(1, self.cfg.epocas + 1):
            modelo.train(); soma, n = 0., 0
            for x, y in lt:
                y = y.to(self.dispositivo, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                loss = perda(curva(modelo(transformacao(x))), y)
                loss.backward(); opt.step()
                soma += loss.item() * len(y); n += len(y)
            pv = self.predizer(modelo, conjuntos['val'], transformacao)
            yv = conjuntos['val'][1].numpy()
            val = float(np.mean((pv - yv) ** 2)); mae = float(np.mean(np.abs(pv - yv)) * 100)
            linhas.append(dict(epoca=ep, mse_treino=soma/n, mse_val=val, mae_val_pp=mae,
                               tempo_total_s=tempo_extra + time.perf_counter() - t0))
            pd.DataFrame(linhas).to_csv(self.saida / f'{nome}_historico.csv', index=False)
            if val < melhor:
                melhor = val
                torch.save({'modelo': modelo.state_dict(), 'epoca': ep, 'mse_val': val,
                            'nome': nome, 'configuracao': asdict(self.cfg)}, arquivo)
            print(f'{nome} | época {ep}/{self.cfg.epocas} | MSE treino {soma/n:.5f} | '
                  f'MSE val {val:.5f} | MAE val {mae:.2f} pp | {linhas[-1]["tempo_total_s"]:.1f} s', flush=True)
        checkpoint = torch.load(arquivo, map_location=self.dispositivo, weights_only=True)
        modelo.load_state_dict(checkpoint['modelo'])
        self.sincronizar()
        self.tempos[nome] = tempo_extra + time.perf_counter() - t0
        self.historicos[nome] = pd.DataFrame(linhas)
        self.modelos[nome] = modelo
        self.melhores[nome] = int(checkpoint['epoca'])
        print('Melhor época:', checkpoint['epoca'])
        return modelo

# Treinamento e teste

def executar(arquivo_zip, saida, config=Configuracao()):
    arquivo_zip, saida = Path(arquivo_zip), Path(saida)
    if saida.exists() and any(saida.iterdir()):
        raise FileExistsError(saida)
    saida.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(arquivo_zip) as z:
        df = pd.read_csv(io.BytesIO(z.read('manifest.csv')))
        meta = json.loads(z.read('metadata.json'))
        validar_manifesto(df, meta, set(z.namelist()))
    ex = Experimento(config, saida)
    fixar_semente(config.semente)
    dados = {s: carregar_imagens(arquivo_zip, df, s, config.resolucao) for s in ['train','val']}
    conjuntos_img = {s: (v[0],v[1]) for s,v in dados.items()}
    fixar_semente(config.semente)
    modelo = resnet18(weights=None)
    modelo.fc = criar_cabeca()
    modelo = ex.treinar('resnet18_zero', modelo, conjuntos_img, ex.entrada)
    xt, yt, tabela = carregar_imagens(arquivo_zip, df, 'test', config.resolucao)
    ex.sincronizar()
    t0 = time.perf_counter()
    pred = ex.predizer(modelo,(xt,yt),ex.entrada)
    ex.sincronizar()
    latencia = (time.perf_counter()-t0)/len(yt)
    d = tabela[['image_path','group_id']].copy()
    d['modelo'] = 'resnet18_zero'
    for i, diametro in enumerate(PENEIRAS[1:-1]):
        d[f'real_{diametro:g}'] = yt[:,i].numpy()*100
        d[f'pred_{diametro:g}'] = pred[:,i]*100
    d.to_csv(saida/'previsoes_teste.csv',index=False)
    from analise import avaliar
    m, per, _, _, _, _, _ = avaliar(d,ex.tempos['resnet18_zero'])
    m['inferencia_s_por_imagem_lote'] = latencia
    pd.DataFrame([m]).to_csv(saida/'metricas.csv',index=False)
    per.to_csv(saida/'metricas_por_peneira.csv',index=False)
    (saida/'config.json').write_text(json.dumps(asdict(config),indent=2))
    print(pd.DataFrame([m]).round(4).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--zip', required=True, type=Path)
    parser.add_argument('--saida', required=True, type=Path)
    args = parser.parse_args()
    executar(args.zip,args.saida)
