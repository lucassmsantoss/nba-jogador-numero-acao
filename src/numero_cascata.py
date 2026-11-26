"""Detecção do número da camisa em duas etapas (cascata).

Problema: na imagem de transmissão (1920x1080) o número tem ~25 px de altura. Quando o YOLO reduz a imagem
para 640 px, o número fica com ~8 px e o detector principal não aprende a achá-lo (recall ~0 no teste).

Solução: 1) o detector principal acha a pessoa (jogador ou árbitro); 2) recortamos a pessoa da imagem em
resolução cheia; 3) um segundo detector, treinado só em recortes de pessoas, acha o número dentro do recorte.
No recorte o número ocupa ~10-15% da altura, um objeto de tamanho médio, fácil para o YOLO.

Este módulo tem:
  - montar_dataset_numeros(): gera o dataset de recortes a partir dos rótulos do Roboflow (sem anotar nada novo)
  - DetectorNumero: usa o segundo modelo para achar o número dentro de recortes de pessoas
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np

# índices das classes no data.yaml do Roboflow
PESSOA_IDX = {3, 4, 5, 6, 7, 8}  # player, player-in-possession, ..., player-shot-block, referee
NUMERO_IDX = 2
PAD_PESSOA = 0.10  # margem ao recortar a pessoa (fração da largura/altura da caixa)


# --------------------------------------------------------------------------- utilidades
def ler_imagem(caminho):
    """cv2.imread falha com acento no caminho no Windows; lemos os bytes e decodificamos."""
    import cv2
    return cv2.imdecode(np.fromfile(str(caminho), dtype=np.uint8), cv2.IMREAD_COLOR)


def salvar_imagem(caminho, img):
    import cv2
    ok, buf = cv2.imencode(Path(caminho).suffix or ".png", img)
    if not ok:
        raise RuntimeError(f"Não consegui codificar {caminho}")
    buf.tofile(str(caminho))


def caixa_recorte(box, w_img, h_img, pad=PAD_PESSOA):
    """Caixa (x1, y1, x2, y2) da pessoa com margem, limitada à imagem, em inteiros."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    return (int(max(0, x1 - bw * pad)), int(max(0, y1 - bh * pad)),
            int(min(w_img, x2 + bw * pad)), int(min(h_img, y2 + bh * pad)))


def _ler_rotulos(arquivo, w, h):
    """Rótulos YOLO normalizados -> lista de (classe, [x1, y1, x2, y2] em pixels)."""
    out = []
    for linha in open(arquivo, encoding="utf-8"):
        p = linha.split()
        if len(p) < 5:
            continue
        c, x, y, bw, bh = int(p[0]), *map(float, p[1:5])
        out.append((c, [(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h]))
    return out


# --------------------------------------------------------------------------- dataset
def montar_dataset_numeros(data_dir, destino, splits=("train", "valid", "test"), min_altura_pessoa=40):
    """Cria um dataset YOLO de 1 classe (`number`) com recortes de pessoas.

    Para cada pessoa rotulada, recorta a pessoa (com margem) e copia para o recorte as caixas de número cujo
    centro está dentro dela. Recortes sem número (jogador de lado, de costas sem número visível) entram como
    exemplos negativos, o que ensina o modelo a não inventar número.
    Mantém a mesma divisão train/valid/test do dataset original, então não há vazamento.
    Devolve um DataFrame com a contagem por conjunto.
    """
    import pandas as pd

    data_dir, destino = Path(data_dir), Path(destino)
    resumo = []
    for split in splits:
        (destino / split / "images").mkdir(parents=True, exist_ok=True)
        (destino / split / "labels").mkdir(parents=True, exist_ok=True)
        n_rec = n_num = n_neg = 0
        imagens = sorted(glob.glob(str(data_dir / split / "images" / "*")))
        for arq in imagens:
            arq = Path(arq)
            rot = data_dir / split / "labels" / (arq.stem + ".txt")
            if not rot.exists():
                continue
            img = ler_imagem(arq)
            h, w = img.shape[:2]
            caixas = _ler_rotulos(rot, w, h)
            pessoas = [b for c, b in caixas if c in PESSOA_IDX]
            numeros = [b for c, b in caixas if c == NUMERO_IDX]
            for k, p in enumerate(pessoas):
                if p[3] - p[1] < min_altura_pessoa:
                    continue
                x1, y1, x2, y2 = caixa_recorte(p, w, h)
                cw, ch = x2 - x1, y2 - y1
                linhas = []
                for nb in numeros:
                    cx, cy = (nb[0] + nb[2]) / 2, (nb[1] + nb[3]) / 2
                    if not (p[0] <= cx <= p[2] and p[1] <= cy <= p[3]):
                        continue
                    # caixa do número em coordenadas do recorte, cortada nas bordas
                    a, b = max(nb[0], x1) - x1, max(nb[1], y1) - y1
                    c, d = min(nb[2], x2) - x1, min(nb[3], y2) - y1
                    if c - a < 2 or d - b < 2:
                        continue
                    linhas.append(f"0 {(a + c) / 2 / cw:.6f} {(b + d) / 2 / ch:.6f} {(c - a) / cw:.6f} {(d - b) / ch:.6f}")
                nome = f"{arq.stem}_p{k:02d}"
                salvar_imagem(destino / split / "images" / f"{nome}.png", img[y1:y2, x1:x2])
                (destino / split / "labels" / f"{nome}.txt").write_text("\n".join(linhas), encoding="utf-8")
                n_rec += 1
                n_num += len(linhas)
                n_neg += not linhas
        resumo.append({"conjunto": split, "imagens_origem": len(imagens), "recortes": n_rec,
                       "numeros": n_num, "recortes_sem_numero": n_neg})

    import yaml
    cfg = {"path": str(destino), "train": "train/images", "val": "valid/images", "test": "test/images",
           "nc": 1, "names": ["number"]}
    yaml.safe_dump(cfg, open(destino / "data_numeros.yaml", "w", encoding="utf-8"), allow_unicode=True,
                   sort_keys=False)
    return pd.DataFrame(resumo)


# --------------------------------------------------------------------------- inferência
class DetectorNumero:
    """Acha o número dentro de recortes de pessoas com o modelo da 2ª etapa."""

    def __init__(self, pesos, imgsz=320, conf=0.25, device=None):
        from ultralytics import YOLO
        self.model = YOLO(str(pesos))
        self.imgsz, self.conf, self.device = imgsz, conf, device

    def detectar(self, frame, caixas_pessoa):
        """Para cada caixa de pessoa (no quadro inteiro), devolve a caixa do número no quadro inteiro ou None.

        Usa só a detecção de maior confiança dentro de cada recorte.
        """
        if not caixas_pessoa:
            return []
        h, w = frame.shape[:2]
        recortes, origens = [], []
        for box in caixas_pessoa:
            x1, y1, x2, y2 = caixa_recorte(box, w, h)
            recortes.append(frame[y1:y2, x1:x2] if x2 > x1 and y2 > y1 else None)
            origens.append((x1, y1))
        validos = [i for i, r in enumerate(recortes) if r is not None and r.size]
        saida = [None] * len(caixas_pessoa)
        if not validos:
            return saida
        res = self.model.predict([recortes[i] for i in validos], imgsz=self.imgsz, conf=self.conf,
                                 device=self.device, verbose=False)
        for i, r in zip(validos, res):
            if r.boxes is None or len(r.boxes) == 0:
                continue
            j = int(r.boxes.conf.argmax())
            a, b, c, d = r.boxes.xyxy[j].tolist()
            ox, oy = origens[i]
            saida[i] = ([a + ox, b + oy, c + ox, d + oy], float(r.boxes.conf[j]))
        return saida
