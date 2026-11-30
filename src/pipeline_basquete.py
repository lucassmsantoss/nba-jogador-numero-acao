"""Pipeline de vídeo: jogador + número da camisa + ação, com rastreamento.

Etapas
1. Detector YOLO (treinado no dataset do Roboflow) acha jogador, número, ação, bola, aro e árbitro.
2. Rastreador ByteTrack (embutido no ultralytics) dá um ID fixo a cada jogador.
3. Cada caixa `number` é ligada ao jogador que a contém.
   (versão 2) Se `--pesos-numero` for informado, o número é achado por um 2º detector rodando no recorte do
   jogador em resolução cheia (ver src/numero_cascata.py), porque o detector principal quase não acha números.
4. OCR (EasyOCR) lê os dígitos do recorte; o número final de cada jogador sai de uma votação ao longo do vídeo.
5. As classes de ação do detector são suavizadas no tempo para não piscar.
   Antes disso, um filtro remove falsos árbitros: limiar de confiança próprio para `referee` e no máximo
   3 árbitros por quadro (regra da NBA).
6. O vídeo é redesenhado SEM caixas: cada pessoa ganha o contorno da silhueta (máscara de um YOLO-seg pré-treinado
   no COCO) na cor do seu time, e uma seta acima da cabeça com a etiqueta "#número ação".
   A cor do time sai de um agrupamento k-means (k=2) da cor da camisa de cada ID ao longo do vídeo.

Uso no terminal:
    python src/pipeline_basquete.py --weights runs/baseline_n/weights/best.pt \
        --video videos/entrada/jogada.mp4 --out videos/saida/jogada_anotada.mp4

Observação: o número exibido é o resultado da votação final (passada dupla), então ele
aparece desde o primeiro quadro em que o jogador é rastreado. Informe isso no relatório.
"""
from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

# --------------------------------------------------------------------------- classes
PLAYER_LIKE = {
    "player",
    "player-in-possession",
    "player-jump-shot",
    "player-layup-dunk",
    "player-shot-block",
}
ACTION_LABELS = {
    "player-jump-shot": "arremesso",
    "player-layup-dunk": "bandeja/enterrada",
    "player-shot-block": "toco",
}
POSSESSION_CLASS = "player-in-possession"

# cores em BGR: paleta de tons claros (pastel), que se distinguem bem entre si sem contraste agressivo
COLORS = {
    "player": (167, 214, 165),         # verde menta (jogador sem time definido)
    "action": (154, 154, 239),         # vermelho claro: ponta da seta numa ação
    "possession": (216, 147, 206),     # lilás: ponta da seta de quem está com a bola
    "referee": (220, 216, 207),        # cinza azulado claro
    "ball": (157, 245, 255),           # amarelo manteiga
    "rim": (145, 171, 255),            # salmão claro
    "ball-in-basket": (177, 143, 244), # rosa claro
    "number": (255, 255, 255),
}
PALETA_TIMES = [(249, 202, 144),       # time A (camisa mais clara): azul claro
                (128, 204, 255)]       # time B: pêssego (complementar do azul)
CONTORNO_ESCURO = (70, 70, 70)         # borda suave (cinza-escuro, não preto) em volta das cores claras


# --------------------------------------------------------------------------- geometria
def _center(box):
    return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0


def _area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def link_numbers_to_players(number_boxes, players, torso_frac=0.7):
    """Liga cada caixa de número ao jogador que a contém.

    number_boxes: lista de caixas [x1, y1, x2, y2]
    players: lista de (track_id, caixa)
    torso_frac: o centro do número precisa estar na parte de cima da caixa do jogador
    Retorna lista de (indice_da_caixa_de_numero, track_id). Em caso de sobreposição,
    vence o jogador de menor caixa (o mais "justo" ao número).
    """
    links = []
    for ni, nb in enumerate(number_boxes):
        cx, cy = _center(nb)
        best = None
        for tid, pb in players:
            x1, y1, x2, y2 = pb
            if not (x1 <= cx <= x2 and y1 <= cy <= y1 + (y2 - y1) * torso_frac):
                continue
            a = _area(pb)
            if best is None or a < best[0]:
                best = (a, tid)
        if best is not None:
            links.append((ni, best[1]))
    return links


# --------------------------------------------------------------------------- número
def clean_digits(text, max_digits=2):
    """Mantém só dígitos; devolve None se vazio ou longo demais para uma camisa."""
    digits = "".join(ch for ch in str(text) if ch.isdigit())
    if 1 <= len(digits) <= max_digits:
        return digits
    return None


class NumberVoter:
    """Acumula leituras de OCR por jogador e decide o número final por votação ponderada.

    Dois níveis de certeza:
    - CONFIRMADO (best): o número mais votado tem pelo menos `min_votes` leituras com confiança >= `conf_alta`;
    - PROVÁVEL (provavel): ainda não confirmado, mas o número mais votado tem pelo menos `min_votes_provavel`
      leituras de qualquer confiança aceita. No vídeo aparece com "?" (ex.: "#31?").
    Com conf_alta=0 o comportamento é o da versão antiga (todas as leituras contam como confirmação).
    """

    def __init__(self, min_votes=2, settle_votes=6, conf_alta=0.0, min_votes_provavel=2):
        self.min_votes = min_votes
        self.settle_votes = settle_votes
        self.conf_alta = conf_alta
        self.min_votes_provavel = min_votes_provavel
        self.weight = defaultdict(lambda: defaultdict(float))
        self.count = defaultdict(Counter)
        self.alta = defaultdict(Counter)  # leituras de alta confiança

    def add(self, tid, text, conf):
        self.weight[tid][text] += float(conf)
        self.count[tid][text] += 1
        if conf >= self.conf_alta:
            self.alta[tid][text] += 1

    def _mais_votado(self, tid):
        if tid not in self.weight:
            return None
        return max(self.weight[tid], key=self.weight[tid].get)

    def best(self, tid):
        """Número confirmado (ou None)."""
        text = self._mais_votado(tid)
        if text is None or self.alta[tid][text] < self.min_votes:
            return None
        return text

    def provavel(self, tid):
        """Número provável, ainda não confirmado (ou None)."""
        text = self._mais_votado(tid)
        if text is None or self.best(tid) is not None or self.count[tid][text] < self.min_votes_provavel:
            return None
        return text

    def settled(self, tid):
        """Quando já há consenso forte, dá para parar de rodar OCR nesse jogador."""
        text = self.best(tid)
        return text is not None and self.alta[tid][text] >= self.settle_votes

    def tracks(self):
        return list(self.weight.keys())


class NumberReader:
    """OCR leve para recortes de número de camisa (EasyOCR, só dígitos)."""

    def __init__(self, use_gpu=True):
        import easyocr  # import tardio: só precisa estar instalado se o OCR for usado

        self.reader = easyocr.Reader(["en"], gpu=use_gpu, verbose=False)

    def read(self, crop_bgr):
        if crop_bgr is None or crop_bgr.size == 0:
            return None, 0.0
        h, w = crop_bgr.shape[:2]
        if h < 8 or w < 6:
            return None, 0.0
        scale = max(1.0, 64.0 / h)
        crop = cv2.resize(crop_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        results = self.reader.readtext(gray, allowlist="0123456789", detail=1, paragraph=False)
        if not results:
            return None, 0.0
        results = sorted(results, key=lambda r: r[0][0][0])  # esquerda -> direita
        text = clean_digits("".join(r[1] for r in results))
        if text is None:
            return None, 0.0
        conf = sum(float(r[2]) for r in results) / len(results)
        return text, conf


# --------------------------------------------------------------------------- ação
class ActionSmoother:
    """Só mostra uma ação se ela aparece `min_hits` vezes nos últimos `window` quadros,
    e a mantém na tela por `hold` quadros depois da última detecção."""

    def __init__(self, window=7, min_hits=3, hold=12):
        self.window = window
        self.min_hits = min_hits
        self.hold = hold
        self.hist = defaultdict(lambda: deque(maxlen=window))
        self.current = {}  # tid -> (acao, ultimo_quadro_valido)

    def update(self, tid, action, frame_idx):
        hist = self.hist[tid]
        hist.append(action)
        counts = Counter(a for a in hist if a)
        if counts:
            act, n = counts.most_common(1)[0]
            if n >= self.min_hits:
                self.current[tid] = (act, frame_idx + self.hold)
        cur = self.current.get(tid)
        if cur is not None and frame_idx <= cur[1]:
            return cur[0]
        return None


# --------------------------------------------------------------------------- posse de bola
class PosseDeBola:
    """Decide UM jogador com a bola por vez, sem piscar.

    - O dono atual continua com a bola enquanto for visto como `player-in-possession` pelo menos uma vez a cada
      `segurar` quadros. No drible a classe some por alguns quadros, e isso não tira a posse.
    - Outro jogador só assume a posse depois de aparecer com a bola em `confirmar` dos últimos `janela` quadros
      (passe, roubo ou rebote). Se ninguém está com a bola, 2 aparições bastam.
    """

    def __init__(self, confirmar=3, janela=8, segurar=30):
        self.confirmar, self.segurar = confirmar, segurar
        self.hist = deque(maxlen=janela)
        self.dono = None
        self.visto = -10 ** 9

    def update(self, i, candidatos):
        """candidatos: {track_id: confiança} dos jogadores detectados como `player-in-possession` no quadro i."""
        self.hist.append(set(candidatos))
        if self.dono is not None and self.dono in candidatos:
            self.visto = i
        else:
            contagem = Counter(t for quadro in self.hist for t in quadro)
            n_dono = contagem.pop(self.dono, 0) if self.dono is not None else 0
            if contagem:
                tid, n = contagem.most_common(1)[0]
                # sem dono, 2 aparições bastam; para TIRAR a bola de alguém é preciso `confirmar` aparições
                # E aparecer mais vezes que o dono na janela (evita o pisca-pisca entre dois jogadores colados)
                if n >= (2 if self.dono is None else self.confirmar) and n > n_dono:
                    self.dono, self.visto = tid, i
        if self.dono is not None and i - self.visto > self.segurar:
            self.dono = None
        return self.dono


# --------------------------------------------------------------------------- confirmação do toco
def _bola_perto_das_maos(bola, jogador):
    """Centro da bola na região das mãos/acima da cabeça do jogador (metade de cima da caixa, com folga)."""
    x1, y1, x2, y2 = jogador
    w, h = x2 - x1, y2 - y1
    cx, cy = (bola[0] + bola[2]) / 2, (bola[1] + bola[3]) / 2
    return (x1 - 0.3 * w <= cx <= x2 + 0.3 * w) and (y1 - 0.4 * h <= cy <= y1 + 0.5 * h)


def confirmar_tocos(per_frame, fps, folga=3, segundos_cesta=2.0):
    """Mantém a ação "toco" só quando há indício de contato com a bola.

    O detector marca `player-shot-block` sempre que um defensor salta contra o arremessador. Como as caixas não
    mostram o toque, usamos duas regras: (1) a bola precisa aparecer perto das mãos do defensor durante o lance
    (com `folga` quadros antes e depois) e (2) não pode haver cesta (`ball-in-basket`) logo depois. Lances que
    não passam nas duas regras perdem o rótulo de toco. Retorna (confirmados, descartados).
    """
    quadros_toco = defaultdict(list)
    for i, dets in enumerate(per_frame):
        for d in dets:
            if d.get("action") == "toco" and d.get("id") is not None:
                quadros_toco[d["id"]].append(i)
    cestas = [i for i, dets in enumerate(per_frame) if any(d["name"] == "ball-in-basket" for d in dets)]

    confirmados = descartados = 0
    for tid, quadros in quadros_toco.items():
        grupos, atual = [], [quadros[0]]
        for q in quadros[1:]:
            if q - atual[-1] > 1:
                grupos.append(atual)
                atual = []
            atual.append(q)
        grupos.append(atual)
        for g in grupos:
            bola_perto = False
            for i in range(max(0, g[0] - folga), min(len(per_frame), g[-1] + folga + 1)):
                defensor = next((d for d in per_frame[i] if d.get("id") == tid), None)
                if defensor is not None and any(b["name"] == "ball" and _bola_perto_das_maos(b["box"], defensor["box"])
                                                for b in per_frame[i]):
                    bola_perto = True
                    break
            cesta_depois = any(g[-1] < c <= g[-1] + segundos_cesta * fps for c in cestas)
            if bola_perto and not cesta_depois:
                confirmados += 1
                continue
            descartados += 1
            for i in g:
                for d in per_frame[i]:
                    if d.get("id") == tid and d.get("action") == "toco":
                        d["action"] = None
    return confirmados, descartados


# --------------------------------------------------------------------------- número estável por jogador
def atribuir_numeros(voter, trilhas, fps, unico=True, herdar_seg=0.0, mostrar_provavel=False, certeza=None):
    """Número exibido para cada ID no vídeo inteiro (não muda de um quadro para outro).

    unico: dois IDs que aparecem ao mesmo tempo não recebem o mesmo número; fica o de mais votos.
    herdar_seg: um ID sem número que começa até `herdar_seg` segundos depois e perto de onde um ID numerado
                sumiu herda o número (o rastreador perdeu o jogador por oclusão e criou um ID novo).
    trilhas: {id: {"ini": quadro, "fim": quadro, "box_ini": caixa, "box_fim": caixa}}
    mostrar_provavel: também atribui números prováveis (não confirmados).
    Retorna {id: número} e preenche `certeza` (se dado) com {id: True para confirmado, False para provável}.
    """
    certeza = {} if certeza is None else certeza
    candidato = {}
    for t in trilhas:
        n = voter.best(t)
        if n is not None:
            candidato[t] = (n, True)
        elif mostrar_provavel and voter.provavel(t) is not None:
            candidato[t] = (voter.provavel(t), False)
    numeros = {}
    if unico:
        ocupado = defaultdict(list)  # número -> [(ini, fim)] dos IDs que já o receberam
        # confirmados primeiro, depois os de mais votos
        for t in sorted(candidato, key=lambda t: (not candidato[t][1], -voter.weight[t][candidato[t][0]])):
            (n, conf), ini, fim = candidato[t], trilhas[t]["ini"], trilhas[t]["fim"]
            if any(not (fim < a or ini > b) for a, b in ocupado[n]):
                continue
            ocupado[n].append((ini, fim))
            numeros[t], certeza[t] = n, conf
    else:
        for t, (n, conf) in candidato.items():
            numeros[t], certeza[t] = n, conf

    if herdar_seg:
        gap = herdar_seg * fps
        for t in sorted(trilhas, key=lambda t: trilhas[t]["ini"]):
            if t in numeros:
                continue
            tr = trilhas[t]
            melhor = None
            for u, n in numeros.items():
                tu = trilhas[u]
                if not (0 < tr["ini"] - tu["fim"] <= gap):
                    continue
                (ax, ay), (bx, by) = _center(tu["box_fim"]), _center(tr["box_ini"])
                dist = ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5
                if dist > 1.5 * (tu["box_fim"][3] - tu["box_fim"][1]):
                    continue
                if unico and any(v != u and m == n and not (tr["fim"] < trilhas[v]["ini"] or tr["ini"] > trilhas[v]["fim"])
                                 for v, m in numeros.items()):
                    continue
                if melhor is None or dist < melhor[0]:
                    melhor = (dist, n, certeza.get(u, True))
            if melhor:
                numeros[t], certeza[t] = melhor[1], melhor[2]
    return numeros


def _eventos(per_frame, fps, numeros):
    """Lista de eventos (mudança de ação e troca de posse) a partir das detecções já pós-processadas."""
    eventos, ativo, dono_ant = [], {}, None
    for i, dets in enumerate(per_frame):
        for d in dets:
            tid = d.get("id")
            if d["name"] not in PLAYER_LIKE or tid is None:
                continue
            act = d.get("action")
            if act and ativo.get(tid) != act:
                eventos.append({"quadro": i, "tempo_s": round(i / fps, 2), "jogador_id": tid,
                                "numero_final": numeros.get(tid), "acao": act})
            ativo[tid] = act
            if d.get("posse") and tid != dono_ant:
                eventos.append({"quadro": i, "tempo_s": round(i / fps, 2), "jogador_id": tid,
                                "numero_final": numeros.get(tid), "acao": "posse"})
                dono_ant = tid
    return eventos



# --------------------------------------------------------------------------- silhueta e cor do time
def _iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return inter / (_area(a) + _area(b) - inter + 1e-9)


def _iou_mascara_caixa(mascara, area_mascara, caixa):
    """IoU entre a máscara (bool HxW) e a caixa: mede se a silhueta preenche ESTA caixa e não a do vizinho."""
    h, w = mascara.shape
    x1, y1 = int(max(0, caixa[0])), int(max(0, caixa[1]))
    x2, y2 = int(min(w, caixa[2])), int(min(h, caixa[3]))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = float(mascara[y1:y2, x1:x2].sum())
    return inter / (area_mascara + (x2 - x1) * (y2 - y1) - inter + 1e-9)


def ligar_silhuetas(caixas, caixas_seg, iou_min=None, mascaras=None):
    """Liga cada caixa do detector a uma silhueta (pessoa) do modelo de segmentação.

    caixas / caixas_seg: listas de [x1, y1, x2, y2]. Com `mascaras` (bool HxW, uma por silhueta) a nota é o IoU
    entre a máscara e a caixa, que separa melhor jogadores sobrepostos (as caixas deles se cruzam, as máscaras
    não). Sem máscaras, usa o IoU entre caixas. Ligação gulosa pela maior nota, uma silhueta por caixa.
    Retorna {indice_da_caixa: indice_da_silhueta}.
    """
    if iou_min is None:
        iou_min = 0.25 if mascaras is not None else 0.4  # uma pessoa ocupa só ~50-60% da própria caixa
    areas = [float(m.sum()) for m in mascaras] if mascaras is not None else None
    pares = []
    for i, c in enumerate(caixas):
        for j, sb in enumerate(caixas_seg):
            v = _iou(c, sb)
            if v <= 0.1:
                continue
            if mascaras is not None:
                v = _iou_mascara_caixa(mascaras[j], areas[j], c)
            pares.append((v, i, j))
    ligado, usadas = {}, set()
    for v, i, j in sorted(pares, reverse=True):
        if v < iou_min:
            break
        if i in ligado or j in usadas:
            continue
        ligado[i] = j
        usadas.add(j)
    return ligado


def recortar_contornos(caixas, ligacoes, mascaras, folga=0.06, area_min=80):
    """Contorno de cada pessoa sem invadir quem está na frente.

    1. A máscara é cortada na caixa do detector (com `folga`), para não escorrer para o jogador ao lado.
    2. Oclusão: quem tem o pé mais baixo na imagem está mais perto da câmera. Os jogadores são tratados da frente
       para trás e cada um perde os pixels já usados pelos da frente.
    3. Fica só a maior região de cada máscara (some com pedaços soltos).
    Retorna {indice_da_caixa: contorno (N x 2, float32) em coordenadas da imagem}.
    """
    if not ligacoes:
        return {}
    H, W = mascaras[0].shape
    ocupado = np.zeros((H, W), bool)
    contornos = {}
    for i in sorted(ligacoes, key=lambda i: -caixas[i][3]):  # pé mais baixo primeiro = mais à frente
        x1, y1, x2, y2 = caixas[i]
        fx, fy = (x2 - x1) * folga, (y2 - y1) * folga
        x1, y1 = int(max(0, x1 - fx)), int(max(0, y1 - fy))
        x2, y2 = int(min(W, x2 + fx)), int(min(H, y2 + fy))
        if x2 <= x1 or y2 <= y1:
            continue
        m = mascaras[ligacoes[i]][y1:y2, x1:x2] & ~ocupado[y1:y2, x1:x2]
        m8 = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cs, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            continue
        c = max(cs, key=cv2.contourArea)
        if cv2.contourArea(c) < area_min:
            continue
        regiao = np.zeros_like(m8)
        cv2.drawContours(regiao, [c], -1, 1, -1)
        ocupado[y1:y2, x1:x2] |= regiao.astype(bool)
        c = cv2.approxPolyDP(c, 1.2, True)
        contornos[i] = (c.reshape(-1, 2) + np.array([x1, y1])).astype(np.float32)
    return contornos


def cor_camisa(img, box, contorno=None, min_pixels=30):
    """Cor mediana (Lab) da camisa: faixa do tronco da caixa, só com pixels da silhueta quando ela existe.

    Usar a silhueta tira a quadra e o fundo da conta; a faixa do tronco (15% a 50% da altura, miolo da largura)
    evita cabeça, braços e shorts. Retorna np.array([L, a, b]) ou None se houver poucos pixels.
    """
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    rx1, rx2 = int(max(0, x1 + 0.2 * bw)), int(min(w, x2 - 0.2 * bw))
    ry1, ry2 = int(max(0, y1 + 0.15 * bh)), int(min(h, y1 + 0.5 * bh))
    if rx2 - rx1 < 3 or ry2 - ry1 < 3:
        return None
    roi = img[ry1:ry2, rx1:rx2]
    if contorno is not None and len(contorno) >= 3:
        mask = np.zeros(roi.shape[:2], np.uint8)
        cv2.fillPoly(mask, [np.asarray(contorno, np.int32) - np.array([rx1, ry1], np.int32)], 255)
        pix = roi[mask > 0]
    else:
        pix = roi.reshape(-1, 3)
    if len(pix) < min_pixels:
        return None
    if len(pix) > 600:  # amostra fixa: rápido e determinístico
        pix = pix[np.linspace(0, len(pix) - 1, 600).astype(int)]
    lab = cv2.cvtColor(pix.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    # cor DOMINANTE (maior grupo de um k-means com 3 grupos): a mediana misturava camisa, número e pele
    # (ex.: azul-marinho + laranja do Knicks virava rosa)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    cv2.setRNGSeed(0)
    _, rot, centros = cv2.kmeans(lab, 3, None, crit, 2, cv2.KMEANS_PP_CENTERS)
    return centros[np.bincount(rot.ravel(), minlength=3).argmax()].astype(np.float32)


def separar_times(cores_por_id, min_amostras=3):
    """Agrupa os IDs em 2 times pela cor da camisa (k-means em Lab).

    cores_por_id: {id: [cor Lab, ...]} (amostras de vários quadros).
    Retorna ({id: 0 ou 1}, [cor BGR do time 0, cor BGR do time 1]). Com menos de 2 IDs, todos ficam no time 0.
    """
    medianas = {t: np.median(np.array(c), axis=0) for t, c in cores_por_id.items() if len(c) > 0}
    base = [t for t, c in cores_por_id.items() if len(c) >= min_amostras] or list(medianas)
    if len(base) < 2:
        cor = medianas[base[0]] if base else np.array([128, 128, 128], np.float32)
        return {t: 0 for t in medianas}, [_lab_para_bgr(cor)] * 2
    dados = np.array([medianas[t] for t in base], np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.1)
    _, _, centros = cv2.kmeans(dados, 2, None, crit, 10, cv2.KMEANS_PP_CENTERS)
    # ordem estável: time 0 = camisa mais clara
    if centros[0][0] < centros[1][0]:
        centros = centros[::-1]
    times = {t: int(np.argmin(((centros - m) ** 2).sum(axis=1))) for t, m in medianas.items()}
    return times, [_lab_para_bgr(c) for c in centros]


def _lab_para_bgr(lab):
    px = np.clip(np.array(lab, np.float32), 0, 255).astype(np.uint8).reshape(1, 1, 3)
    return tuple(int(v) for v in cv2.cvtColor(px, cv2.COLOR_LAB2BGR)[0, 0])


class Silhuetas:
    """Modelo de segmentação de pessoas (COCO, classe 0) usado só para o contorno e a cor da camisa."""

    def __init__(self, pesos="yolo26s-seg.pt", imgsz=960, conf=0.25, device=None):
        from ultralytics import YOLO

        self.model, self.imgsz, self.conf, self.device = YOLO(str(pesos)), imgsz, conf, device

    def __call__(self, img):
        """Retorna (caixas, máscaras) das pessoas do quadro; máscaras bool na resolução cheia da imagem
        (retina_masks=True: borda bem mais fiel que a máscara reduzida, importante com jogadores colados)."""
        r = self.model.predict(img, classes=[0], imgsz=self.imgsz, conf=self.conf, device=self.device,
                               verbose=False, retina_masks=True)[0]
        if r.masks is None or r.boxes is None or len(r.boxes) == 0:
            return [], []
        caixas = r.boxes.xyxy.cpu().numpy().tolist()
        mascaras = r.masks.data.cpu().numpy() > 0.5
        h, w = img.shape[:2]
        if mascaras.shape[1:] != (h, w):  # segurança: garante o tamanho do quadro
            mascaras = np.stack([cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                                 for m in mascaras])
        return caixas, list(mascaras)


# --------------------------------------------------------------------------- desenho
# Nomes sem acento: o cv2.putText não desenha acentos.
NOMES_PT = {
    "player": "jogador",
    "player-in-possession": "com a bola",
    "player-jump-shot": "jogador",      # a ação só aparece depois de confirmada pela suavização
    "player-layup-dunk": "jogador",
    "player-shot-block": "jogador",
    "referee": "arbitro",
    "ball": "bola",
    "rim": "aro",
    "ball-in-basket": "cesta!",
}


def _escala(img):
    """Fator de escala do desenho: 1.0 para vídeo 1080p."""
    return img.shape[0] / 1080.0


def _draw_label(img, text, x, y, color):
    """Etiqueta preenchida acima da caixa, com fonte proporcional ao tamanho do quadro."""
    s = _escala(img)
    font, fs, th = cv2.FONT_HERSHEY_SIMPLEX, 0.8 * s, max(1, int(round(2 * s)))
    (tw, tht), base = cv2.getTextSize(text, font, fs, th)
    y0 = max(tht + base + 4, int(y))
    x = int(max(0, min(x, img.shape[1] - tw - 6)))
    cv2.rectangle(img, (x, y0 - tht - base - 4), (x + tw + 6, y0), color, -1)
    cv2.putText(img, text, (x + 3, y0 - base - 2), font, fs, _texto_contraste(color), th, cv2.LINE_AA)


def _numeros_do_quadro(records, voter, numero_unico):
    """Número a exibir para cada ID de jogador neste quadro.

    Com numero_unico=True, um mesmo número não aparece em dois jogadores ao mesmo tempo: fica com o ID que
    tem mais votos (peso somado das leituras) para aquele número; os outros aparecem sem número.
    """
    numeros = {}
    for rec in records:
        tid = rec.get("id")
        if rec["name"] in PLAYER_LIKE and tid is not None:
            numeros[tid] = voter.best(tid)
    if numero_unico:
        dono = {}
        for tid, num in numeros.items():
            if num is None:
                continue
            peso = voter.weight[tid][num]
            if num not in dono or peso > dono[num][1]:
                dono[num] = (tid, peso)
        numeros = {tid: (num if num is not None and dono[num][0] == tid else None)
                   for tid, num in numeros.items()}
    return numeros


def _draw_legenda(frame, provavel=False, cores_time=None):
    """Legenda no canto superior esquerdo: cor de cada time e, se houver, "#31" x "#31?"."""
    s = _escala(frame)
    font, fs, th = cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, max(1, int(round(1.5 * s)))
    linhas = []  # (texto, cor da amostra ou None)
    if cores_time is not None:
        linhas += [("Time A", cores_time[0]), ("Time B", cores_time[1]), ("arbitro", COLORS["referee"])]
    if provavel:
        linhas += [("#31  = numero confirmado", None), ("#31? = numero provavel (duvida)", None)]
    if not linhas:
        return
    alt, amostra = int(26 * s), int(18 * s)
    larg = max(cv2.getTextSize(t, font, fs, th)[0][0] for t, _ in linhas) + amostra + int(24 * s)
    x0, y0 = int(8 * s), int(8 * s)
    sobre = frame.copy()
    cv2.rectangle(sobre, (x0, y0), (x0 + larg, y0 + alt * len(linhas) + int(8 * s)), (0, 0, 0), -1)
    cv2.addWeighted(sobre, 0.55, frame, 0.45, 0, frame)
    for k, (t, cor) in enumerate(linhas):
        yb = y0 + alt * (k + 1)
        xt = x0 + int(8 * s)
        if cor is not None:
            cv2.circle(frame, (xt + amostra // 2, yb - amostra // 3), amostra // 2, cor, -1, cv2.LINE_AA)
            cv2.circle(frame, (xt + amostra // 2, yb - amostra // 3), amostra // 2, (255, 255, 255), 1, cv2.LINE_AA)
            xt += amostra + int(8 * s)
        cv2.putText(frame, t, (xt, yb), font, fs, (255, 255, 255), th, cv2.LINE_AA)


def _texto_contraste(color):
    return (45, 45, 45) if 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2] > 140 else (250, 250, 250)


def _draw_seta(img, text, cx, topo, cor_etiqueta, cor_seta):
    """Seta apontando para baixo, para o topo da cabeça (cx, topo), com a etiqueta acima dela."""
    s = _escala(img)
    H, W = img.shape[:2]
    font, fs, th = cv2.FONT_HERSHEY_SIMPLEX, 0.75 * s, max(1, int(round(2 * s)))
    (tw, tht), base = cv2.getTextSize(text, font, fs, th)
    pad, meia, alt_seta, folga = int(6 * s) + 2, int(11 * s) + 3, int(18 * s) + 4, int(4 * s) + 1
    alt_et = tht + base + 2 * pad
    # se não couber acima da cabeça (jogador no topo do quadro), a seta encosta no limite de cima
    ponta_y = int(max(topo - folga, alt_et + alt_seta))
    cx = int(min(max(cx, meia), W - meia))
    tri = np.array([[cx, ponta_y], [cx - meia, ponta_y - alt_seta], [cx + meia, ponta_y - alt_seta]], np.int32)
    cv2.fillPoly(img, [tri], cor_seta, cv2.LINE_AA)
    cv2.polylines(img, [tri], True, CONTORNO_ESCURO, max(1, int(round(1.5 * s))), cv2.LINE_AA)
    # etiqueta centrada acima da seta
    ex2_y = ponta_y - alt_seta + 1
    ex1 = int(min(max(cx - (tw + 2 * pad) // 2, 0), W - tw - 2 * pad))
    ey1 = ex2_y - alt_et
    cv2.rectangle(img, (ex1, ey1), (ex1 + tw + 2 * pad, ex2_y), cor_etiqueta, -1)
    cv2.rectangle(img, (ex1, ey1), (ex1 + tw + 2 * pad, ex2_y), CONTORNO_ESCURO, max(1, int(round(1.5 * s))))
    cv2.putText(img, text, (ex1 + pad, ex2_y - pad - base // 2), font, fs, _texto_contraste(cor_etiqueta), th,
                cv2.LINE_AA)


def _draw_contorno(img, rec, cor, espessura, preenchimento=0.0):
    """Contorno da silhueta na cor do time (com borda cinza-escura suave por fora para destacar).
    Sem silhueta no quadro, desenha uma elipse no pé do jogador (estilo transmissão de TV)."""
    cont = rec.get("contorno")
    if cont is not None and len(cont) >= 3:
        pts = np.round(np.asarray(cont)).astype(np.int32).reshape(-1, 1, 2)
        if preenchimento > 0:
            sobre = img.copy()
            cv2.fillPoly(sobre, [pts], cor, cv2.LINE_AA)
            cv2.addWeighted(sobre, preenchimento, img, 1 - preenchimento, 0, img)
        cv2.polylines(img, [pts], True, CONTORNO_ESCURO, espessura + 2, cv2.LINE_AA)
        cv2.polylines(img, [pts], True, cor, espessura, cv2.LINE_AA)
        return
    x1, y1, x2, y2 = rec["box"]
    centro = (int((x1 + x2) / 2), int(y2))
    eixos = (max(4, int((x2 - x1) * 0.55)), max(2, int((x2 - x1) * 0.18)))
    cv2.ellipse(img, centro, eixos, 0, -45, 235, CONTORNO_ESCURO, espessura + 2, cv2.LINE_AA)
    cv2.ellipse(img, centro, eixos, 0, -45, 235, cor, espessura, cv2.LINE_AA)


def _draw_frame(frame, records, voter, show_number_boxes=False, numero_unico=False, mostrar_conf_jogador=True,
                numeros=None, certeza=None, legenda=False, times=None, cores_time=None, preenchimento=0.0):
    """Desenha as detecções sem caixas.

    Jogadores e árbitros: contorno da silhueta na cor do time (cinza para árbitro) e uma seta acima da cabeça com
    a etiqueta de sempre: "#32 com a bola 0.94" (número votado + estado/ação + confiança); sem número:
    "jogador 0.88". A ponta da seta fica lilás quando o jogador está com a bola e vermelho-clara numa ação.
    Bola, aro e cesta: círculo/elipse com etiqueta pequena ("bola 0.75", "aro 0.69").
    times: {id: 0 ou 1}; cores_time: [BGR do time 0, BGR do time 1]. Sem eles, usa a cor verde antiga.
    """
    s = _escala(frame)
    esp = max(2, int(round(3 * s)))
    if numeros is None:  # sem atribuição estável: decide quadro a quadro (versão antiga)
        numeros = _numeros_do_quadro(records, voter, numero_unico)
    setas = []  # desenhadas no fim, por cima de todos os contornos
    for rec in sorted(records, key=lambda r: r["name"] in PLAYER_LIKE):
        x1, y1, x2, y2 = [int(round(v)) for v in rec["box"]]
        name, conf = rec["name"], rec.get("conf", 0.0)
        if name == "number":
            if show_number_boxes:  # desligado por padrão (o número já aparece na etiqueta)
                cv2.rectangle(frame, (x1, y1), (x2, y2), COLORS["number"], max(1, esp // 2))
            continue
        cx = (x1 + x2) / 2
        if name in PLAYER_LIKE:
            action = rec.get("action")
            com_bola = rec.get("posse", name == POSSESSION_CLASS)  # "posse" existe quando a posse estável está ligada
            tid = rec.get("id")
            if times is not None and cores_time is not None and tid in times:
                cor_time = cores_time[times[tid]]
            else:
                cor_time = COLORS["player"]
            cor_seta = COLORS["action"] if action else (COLORS["possession"] if com_bola else cor_time)
            num = numeros.get(tid)
            duvida = certeza is not None and num is not None and not certeza.get(tid, True)
            partes = [f"#{num}?" if duvida else f"#{num}"] if num else []
            partes.append(action or ("com a bola" if com_bola else "jogador"))
            label = " ".join(partes) + (f" {conf:.2f}" if mostrar_conf_jogador else "")
            _draw_contorno(frame, rec, cor_time, esp, preenchimento)
            setas.append((label, cx, y1, cor_time, cor_seta))
        elif name == "referee":
            _draw_contorno(frame, rec, COLORS["referee"], esp, preenchimento)
            setas.append((f"{NOMES_PT[name]} {conf:.2f}", cx, y1, COLORS["referee"], COLORS["referee"]))
        else:  # bola, aro, cesta: marcador redondo + etiqueta pequena
            color = COLORS.get(name, (200, 200, 200))
            centro = (int(cx), int((y1 + y2) / 2))
            if name == "rim":
                eixos = (max(3, (x2 - x1) // 2), max(2, (y2 - y1) // 2))
                cv2.ellipse(frame, centro, eixos, 0, 0, 360, color, esp, cv2.LINE_AA)
            else:
                cv2.circle(frame, centro, max(4, int(max(x2 - x1, y2 - y1) / 2) + 2), color, esp, cv2.LINE_AA)
            _draw_label(frame, f"{NOMES_PT.get(name, name)} {conf:.2f}", x2 + 2, y1, color)
    for label, cx, topo, cor_et, cor_seta in setas:
        _draw_seta(frame, label, cx, topo, cor_et, cor_seta)
    if legenda or cores_time is not None:
        _draw_legenda(frame, provavel=legenda, cores_time=cores_time)


# --------------------------------------------------------------------------- utilidades
def _parse_result(result, names):
    out = []
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return out
    xyxy = boxes.xyxy.cpu().numpy()
    cls = boxes.cls.cpu().numpy().astype(int)
    conf = boxes.conf.cpu().numpy()
    ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None] * len(cls)
    for b, c, p, i in zip(xyxy, cls, conf, ids):
        out.append({"box": [float(v) for v in b], "name": names[int(c)], "conf": float(p),
                    "id": None if i is None else int(i)})
    return out


LIMIARES_PADRAO = {"referee": 0.45}  # todos os árbitros reais do teste tiveram conf >= 0,48


def filtrar_deteccoes(dets, limiares=None, max_arbitros=3):
    """Remove detecções abaixo do limiar da sua classe e mantém só os `max_arbitros` árbitros mais confiantes.

    Motivação: pessoas de roupa escura em pé na lateral ou na arquibancada eram detectadas como `referee`
    com confiança baixa (0,19 a 0,26), enquanto os árbitros reais ficaram acima de 0,48.
    """
    limiares = LIMIARES_PADRAO if limiares is None else limiares
    dets = [d for d in dets if d["conf"] >= limiares.get(d["name"], 0.0)]
    if max_arbitros is not None:
        arbitros = sorted((d for d in dets if d["name"] == "referee"), key=lambda d: -d["conf"])
        descartar = {id(d) for d in arbitros[max_arbitros:]}
        dets = [d for d in dets if id(d) not in descartar]
    return dets


def _crop(frame, box, pad=0.15):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    x1 = int(max(0, x1 - bw * pad))
    x2 = int(min(w, x2 + bw * pad))
    y1 = int(max(0, y1 - bh * pad))
    y2 = int(min(h, y2 + bh * pad))
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]


def _reencode_h264(src, dst):
    """Reencoda para H.264 se o ffmpeg existir (melhor compatibilidade). Retorna True se deu certo."""
    if shutil.which("ffmpeg") is None:
        return False
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-vcodec", "libx264",
           "-pix_fmt", "yuv420p", "-crf", "23", str(dst)]
    return subprocess.run(cmd).returncode == 0


# --------------------------------------------------------------------------- principal
def processar_video(weights, video_in, video_out, conf=0.25, imgsz=640, device=None,
                    tracker="bytetrack.yaml", usar_ocr=True, ocr_every=3, ocr_pad=0.15,
                    min_votes=2, action_window=7, action_min_hits=3, action_hold=12,
                    max_frames=None, csv_out=None, mostrar_caixas_numero=False,
                    numero_unico=False, mostrar_conf_jogador=True,
                    ocr_conf_min=0.0, ocr_conf_provavel=None, herdar_numero_seg=0.0, track_buffer=None,
                    posse_estavel=False, confirmar_toco=False, nms_agnostico=False,
                    pesos_numero=None, numero_imgsz=320, numero_conf=0.25,
                    limiares_classe=None, max_arbitros=3,
                    silhueta=True, pesos_silhueta="yolo26s-seg.pt", imgsz_silhueta=960, identificar_times=True,
                    preenchimento=0.0, paleta=None):
    """Roda o pipeline completo e salva o vídeo anotado em `video_out`.

    Retorna um dicionário-resumo (quadros, fps, número final por jogador, eventos de ação).

    pesos_numero: pesos do 2º detector (número dentro do recorte do jogador). Se None, usa as caixas
                  `number` do detector principal (versão 1, que quase não acha números).
    limiares_classe / max_arbitros: filtro de falsos árbitros (ver filtrar_deteccoes).
    numero_unico: o mesmo número não aparece em dois jogadores no mesmo quadro (fica o de mais votos).
    mostrar_conf_jogador: False tira a confiança da etiqueta dos jogadores (vídeo mais limpo).
    ocr_conf_min: confiança do OCR que conta para CONFIRMAR um número (ex.: 0,6).
    ocr_conf_provavel: se informado (ex.: 0,3), leituras entre esse valor e ocr_conf_min também entram na votação e
                       podem gerar um número PROVÁVEL, mostrado com "?" ("#31?"), com legenda no vídeo.
    herdar_numero_seg: um ID novo que surge perto de onde um ID numerado sumiu (até N s) herda o número.
    track_buffer: quantos quadros o ByteTrack espera antes de descartar um jogador perdido (padrão dele: 30).
    posse_estavel: um único jogador com a bola, sem piscar no drible (ver PosseDeBola).
    confirmar_toco: só mantém "toco" com a bola perto das mãos do defensor e sem cesta logo depois.
    nms_agnostico: uma caixa por pessoa. Sem isso o detector pode desenhar duas caixas na mesma pessoa ("player" e
                   "player-in-possession"), o rastreador cria dois IDs e a posse/número pulam entre eles.
    silhueta: contorno da pessoa no lugar da caixa, vindo de um YOLO-seg pré-treinado no COCO (`pesos_silhueta`,
              baixado automaticamente pelo ultralytics). Sem silhueta (ou se o modelo falhar), cada jogador ganha
              uma elipse no pé. A seta com a etiqueta aparece nos dois casos.
    identificar_times: agrupa os jogadores em 2 times pela cor da camisa (k-means) e pinta o contorno e a etiqueta
                       com a cor do time.
    preenchimento: opacidade (0 a 1) da cor do time pintada por dentro da silhueta; 0 = só o contorno.
    paleta: [BGR do time A, BGR do time B]; padrão PALETA_TIMES (azul claro e pêssego). O time A é o de camisa
            mais clara. imgsz_silhueta: resolução do modelo de silhueta (maior = contorno mais fiel, mais lento).
    """
    import torch
    from ultralytics import YOLO

    video_in = Path(video_in)
    video_out = Path(video_out)
    video_out.parent.mkdir(parents=True, exist_ok=True)
    if device is None:
        device = 0 if torch.cuda.is_available() else "cpu"

    model = YOLO(str(weights))
    names = model.names
    reader = NumberReader(use_gpu=(device != "cpu")) if usar_ocr else None
    conf_entrada = ocr_conf_min if ocr_conf_provavel is None else min(ocr_conf_provavel, ocr_conf_min)
    voter = NumberVoter(min_votes=min_votes, conf_alta=ocr_conf_min)
    det_numero = None
    if pesos_numero is not None and usar_ocr:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))  # src/ no caminho de import
        from numero_cascata import DetectorNumero
        det_numero = DetectorNumero(pesos_numero, imgsz=numero_imgsz, conf=numero_conf, device=device)
    smoother = ActionSmoother(window=action_window, min_hits=action_min_hits, hold=action_hold)
    seg = None
    if silhueta:
        try:
            seg = Silhuetas(pesos_silhueta, imgsz=imgsz_silhueta, device=device)
        except Exception as e:  # sem internet para baixar os pesos, por exemplo: segue com a elipse no pé
            print(f"[aviso] modelo de silhueta indisponível ({e}); usando elipse no pé dos jogadores.")
    cores_por_id = defaultdict(list)  # id -> cores Lab da camisa ao longo do vídeo

    # O OpenCV no Windows costuma falhar com caminhos com acento (ex.: "Visão Computacional").
    # Por isso trabalhamos numa pasta temporária ASCII e movemos o resultado no fim.
    tmp = Path(tempfile.mkdtemp(prefix="bball_"))
    try:
        local_in = tmp / f"entrada{video_in.suffix}"
        shutil.copyfile(video_in, local_in)

        cap = cv2.VideoCapture(str(local_in))
        if not cap.isOpened():
            raise RuntimeError(f"Não consegui abrir o vídeo: {video_in}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        if track_buffer is not None and str(tracker).endswith("bytetrack.yaml"):
            # cópia da configuração padrão do ByteTrack com um "track_buffer" maior: o jogador que some atrás de
            # outro por alguns instantes volta com o MESMO ID (e o mesmo número)
            import yaml
            from ultralytics.utils import ROOT as ULTRA_ROOT
            cfg_trk = yaml.safe_load(open(ULTRA_ROOT / "cfg" / "trackers" / "bytetrack.yaml", encoding="utf-8"))
            cfg_trk["track_buffer"] = int(track_buffer)
            tracker = str(tmp / "bytetrack_basquete.yaml")
            yaml.safe_dump(cfg_trk, open(tracker, "w", encoding="utf-8"))
        posse = PosseDeBola() if posse_estavel else None
        trilhas = {}

        # ---------------- passada 1: inferência, rastreamento, OCR e suavização de ação
        stream = model.track(source=str(local_in), stream=True, persist=True, tracker=tracker,
                             conf=conf, imgsz=imgsz, device=device, verbose=False, agnostic_nms=nms_agnostico)
        per_frame = []
        for i, result in enumerate(stream):
            if max_frames is not None and i >= max_frames:
                break
            dets = filtrar_deteccoes(_parse_result(result, names), limiares_classe, max_arbitros)
            players = [d for d in dets if d["name"] in PLAYER_LIKE]
            numbers = [d for d in dets if d["name"] == "number"]
            tracked = [(d["id"], d["box"]) for d in players if d["id"] is not None]

            # número -> jogador -> OCR
            if det_numero is not None and i % ocr_every == 0 and tracked:
                # versão 2: procura o número dentro do recorte de cada jogador que ainda não tem número decidido
                pend = [(tid, box) for tid, box in tracked if not voter.settled(tid)]
                for (tid, _), achado in zip(pend, det_numero.detectar(result.orig_img, [b for _, b in pend])):
                    if achado is None:
                        continue
                    nbox, nconf = achado
                    dets.append({"box": nbox, "name": "number", "conf": nconf, "id": None})
                    text, c = reader.read(_crop(result.orig_img, nbox, ocr_pad))
                    if text and c >= conf_entrada:
                        voter.add(tid, text, c)
            elif reader is not None and i % ocr_every == 0 and numbers and tracked:
                links = link_numbers_to_players([n["box"] for n in numbers], tracked)
                for ni, tid in links:
                    if voter.settled(tid):
                        continue
                    text, c = reader.read(_crop(result.orig_img, numbers[ni]["box"], ocr_pad))
                    if text:
                        voter.add(tid, text, c)

            # ação suavizada por jogador
            for d in players:
                tid = d["id"]
                if tid is None:
                    d["action"] = None
                    continue
                raw = ACTION_LABELS.get(d["name"])
                d["action"] = smoother.update(tid, raw, i)
                tr = trilhas.setdefault(tid, {"ini": i, "box_ini": d["box"]})
                tr["fim"], tr["box_fim"] = i, d["box"]

            # posse de bola estável: um dono por vez
            if posse is not None:
                cand = {d["id"]: d["conf"] for d in players if d["id"] is not None and d["name"] == POSSESSION_CLASS}
                dono = posse.update(i, cand)
                for d in players:
                    d["posse"] = d["id"] is not None and d["id"] == dono
            # silhueta (contorno) de jogadores e árbitros + amostra da cor da camisa para separar os times
            pessoas = [d for d in dets if d["name"] in PLAYER_LIKE or d["name"] == "referee"]
            if seg is not None and pessoas:
                caixas_seg, mascaras = seg(result.orig_img)
                if mascaras:
                    caixas_p = [d["box"] for d in pessoas]
                    ligacoes = ligar_silhuetas(caixas_p, caixas_seg, mascaras=mascaras)
                    for k, cont in recortar_contornos(caixas_p, ligacoes, mascaras).items():
                        pessoas[k]["contorno"] = cont
            if identificar_times:
                for d in players:
                    if d["id"] is not None:
                        c = cor_camisa(result.orig_img, d["box"], d.get("contorno"))
                        if c is not None:
                            cores_por_id[d["id"]].append(c)
            per_frame.append(dets)
            if i % 50 == 0:
                print(f"[passada 1] quadro {i}/{total}")

        # ---------------- pós-processamento: toco confirmado, número estável por ID e eventos
        tocos = confirmar_tocos(per_frame, fps) if confirmar_toco else None
        if tocos is not None:
            print(f"Tocos confirmados: {tocos[0]} | descartados (sem bola perto ou com cesta depois): {tocos[1]}")
        certeza = {}
        numeros = atribuir_numeros(voter, trilhas, fps, unico=numero_unico, herdar_seg=herdar_numero_seg,
                                   mostrar_provavel=ocr_conf_provavel is not None, certeza=certeza)
        # no resumo, o número provável aparece com "?" (ex.: "31?")
        finais = {tid: (None if numeros.get(tid) is None else numeros[tid] + ("" if certeza.get(tid, True) else "?"))
                  for tid in set(voter.tracks()) | set(numeros)}
        events = _eventos(per_frame, fps, finais)
        times, cores_time = None, None
        if identificar_times and cores_por_id:
            times, _ = separar_times(cores_por_id)
            cores_time = list(paleta or PALETA_TIMES)
            print("Times (cor da camisa):", {f"time {'AB'[k]}": sum(1 for v in times.values() if v == k) for k in (0, 1)},
                  "IDs | cores BGR:", cores_time)

        # ---------------- passada 2: desenhar
        raw_out = tmp / "saida_raw.mp4"
        writer = cv2.VideoWriter(str(raw_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        cap = cv2.VideoCapture(str(local_in))
        for i, dets in enumerate(per_frame):
            ok, frame = cap.read()
            if not ok:
                break
            _draw_frame(frame, dets, voter, show_number_boxes=mostrar_caixas_numero,
                        numero_unico=numero_unico, mostrar_conf_jogador=mostrar_conf_jogador, numeros=numeros,
                        certeza=certeza, legenda=ocr_conf_provavel is not None, times=times,
                        cores_time=cores_time, preenchimento=preenchimento)
            writer.write(frame)
            if i % 50 == 0:
                print(f"[passada 2] quadro {i}/{len(per_frame)}")
        cap.release()
        writer.release()

        final_tmp = tmp / "saida_final.mp4"
        if _reencode_h264(raw_out, final_tmp):
            shutil.move(str(final_tmp), str(video_out))
        else:
            shutil.move(str(raw_out), str(video_out))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    if csv_out is not None:
        csv_out = Path(csv_out)
        csv_out.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["quadro", "tempo_s", "jogador_id", "numero_final", "acao"])
            w.writeheader()
            for ev in events:
                w.writerow({k: ev.get(k) for k in w.fieldnames})

    return {"quadros": len(per_frame), "fps": fps, "numeros_finais": finais, "eventos": events,
            "video": str(video_out), "times": times, "cores_time": cores_time}


def _main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--sem-ocr", action="store_true")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--pesos-numero", default=None, help="pesos do detector de número em 2 etapas")
    ap.add_argument("--conf-arbitro", type=float, default=LIMIARES_PADRAO["referee"])
    ap.add_argument("--max-arbitros", type=int, default=3)
    ap.add_argument("--sem-silhueta", action="store_true", help="elipse no pé em vez do contorno da silhueta")
    ap.add_argument("--pesos-silhueta", default="yolo26s-seg.pt")
    ap.add_argument("--sem-times", action="store_true", help="não separa os times pela cor da camisa")
    ap.add_argument("--preenchimento", type=float, default=0.0, help="opacidade da cor do time dentro da silhueta")
    a = ap.parse_args()
    res = processar_video(a.weights, a.video, a.out, conf=a.conf, imgsz=a.imgsz,
                          usar_ocr=not a.sem_ocr, max_frames=a.max_frames, csv_out=a.csv,
                          pesos_numero=a.pesos_numero, limiares_classe={"referee": a.conf_arbitro},
                          max_arbitros=a.max_arbitros, silhueta=not a.sem_silhueta,
                          pesos_silhueta=a.pesos_silhueta, identificar_times=not a.sem_times,
                          preenchimento=a.preenchimento)
    print("Quadros:", res["quadros"], "| números finais:", res["numeros_finais"], "| eventos:", len(res["eventos"]))


if __name__ == "__main__":
    _main()
