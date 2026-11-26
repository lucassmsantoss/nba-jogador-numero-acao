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
6. O vídeo é redesenhado com caixa, "#número" e ação sobre cada jogador.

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

# cores em BGR
COLORS = {
    "player": (80, 200, 80),
    "action": (60, 60, 230),
    "possession": (230, 200, 40),
    "referee": (170, 170, 170),
    "ball": (0, 215, 255),
    "rim": (0, 140, 255),
    "ball-in-basket": (255, 0, 200),
    "number": (255, 255, 255),
}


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
    """Acumula leituras de OCR por jogador e decide o número final por votação ponderada."""

    def __init__(self, min_votes=2, settle_votes=6):
        self.min_votes = min_votes
        self.settle_votes = settle_votes
        self.weight = defaultdict(lambda: defaultdict(float))
        self.count = defaultdict(Counter)

    def add(self, tid, text, conf):
        self.weight[tid][text] += float(conf)
        self.count[tid][text] += 1

    def best(self, tid):
        if tid not in self.weight:
            return None
        text = max(self.weight[tid], key=self.weight[tid].get)
        if self.count[tid][text] < self.min_votes:
            return None
        return text

    def settled(self, tid):
        """Quando já há consenso forte, dá para parar de rodar OCR nesse jogador."""
        if tid not in self.count:
            return False
        text = self.best(tid)
        return text is not None and self.count[tid][text] >= self.settle_votes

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
    claro = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2] > 140   # cor em BGR
    cv2.putText(img, text, (x + 3, y0 - base - 2), font, fs,
                (0, 0, 0) if claro else (255, 255, 255), th, cv2.LINE_AA)


def _draw_frame(frame, records, voter, show_number_boxes=True):
    """Desenha todas as detecções (como os exemplos do notebook 01) + número do jogador e ação.

    Jogador: "#32 com a bola 0.94" (número votado + estado/ação + confiança); sem número: "jogador 0.88".
    Demais classes: "bola 0.75", "aro 0.69", "arbitro 0.88".
    """
    s = _escala(frame)
    esp = max(2, int(round(3 * s)))
    # objetos primeiro, jogadores por último (as etiquetas dos jogadores ficam por cima)
    for rec in sorted(records, key=lambda r: r["name"] in PLAYER_LIKE):
        x1, y1, x2, y2 = [int(round(v)) for v in rec["box"]]
        name, conf = rec["name"], rec.get("conf", 0.0)
        if name == "number":
            if show_number_boxes:
                cv2.rectangle(frame, (x1, y1), (x2, y2), COLORS["number"], max(1, esp // 2))
            continue
        if name in PLAYER_LIKE:
            action = rec.get("action")
            if action:
                color = COLORS["action"]
            elif name == POSSESSION_CLASS:
                color = COLORS["possession"]
            else:
                color = COLORS["player"]
            tid = rec.get("id")
            num = voter.best(tid) if tid is not None else None
            partes = [f"#{num}"] if num else []
            partes.append(action or NOMES_PT.get(name, name))
            label = " ".join(partes) + f" {conf:.2f}"
        else:
            color = COLORS.get(name, (200, 200, 200))
            label = f"{NOMES_PT.get(name, name)} {conf:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, esp)
        _draw_label(frame, label, x1, y1, color)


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
                    max_frames=None, csv_out=None, mostrar_caixas_numero=True,
                    pesos_numero=None, numero_imgsz=320, numero_conf=0.25,
                    limiares_classe=None, max_arbitros=3):
    """Roda o pipeline completo e salva o vídeo anotado em `video_out`.

    Retorna um dicionário-resumo (quadros, fps, número final por jogador, eventos de ação).

    pesos_numero: pesos do 2º detector (número dentro do recorte do jogador). Se None, usa as caixas
                  `number` do detector principal (versão 1, que quase não acha números).
    limiares_classe / max_arbitros: filtro de falsos árbitros (ver filtrar_deteccoes).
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
    voter = NumberVoter(min_votes=min_votes)
    det_numero = None
    if pesos_numero is not None and usar_ocr:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))  # src/ no caminho de import
        from numero_cascata import DetectorNumero
        det_numero = DetectorNumero(pesos_numero, imgsz=numero_imgsz, conf=numero_conf, device=device)
    smoother = ActionSmoother(window=action_window, min_hits=action_min_hits, hold=action_hold)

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

        # ---------------- passada 1: inferência, rastreamento, OCR e suavização de ação
        stream = model.track(source=str(local_in), stream=True, persist=True, tracker=tracker,
                             conf=conf, imgsz=imgsz, device=device, verbose=False)
        per_frame = []
        events = []
        active = {}  # tid -> ação atualmente ativa (para registrar só a transição)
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
                    if text:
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
                act = smoother.update(tid, raw, i)
                d["action"] = act
                if act and active.get(tid) != act:
                    events.append({"quadro": i, "tempo_s": round(i / fps, 2), "jogador_id": tid, "acao": act})
                active[tid] = act
            per_frame.append(dets)
            if i % 50 == 0:
                print(f"[passada 1] quadro {i}/{total}")

        # ---------------- números finais
        finais = {tid: voter.best(tid) for tid in voter.tracks()}
        for ev in events:
            ev["numero_final"] = finais.get(ev["jogador_id"])

        # ---------------- passada 2: desenhar
        raw_out = tmp / "saida_raw.mp4"
        writer = cv2.VideoWriter(str(raw_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        cap = cv2.VideoCapture(str(local_in))
        for i, dets in enumerate(per_frame):
            ok, frame = cap.read()
            if not ok:
                break
            _draw_frame(frame, dets, voter, show_number_boxes=mostrar_caixas_numero)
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
            "video": str(video_out)}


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
    a = ap.parse_args()
    res = processar_video(a.weights, a.video, a.out, conf=a.conf, imgsz=a.imgsz,
                          usar_ocr=not a.sem_ocr, max_frames=a.max_frames, csv_out=a.csv,
                          pesos_numero=a.pesos_numero, limiares_classe={"referee": a.conf_arbitro},
                          max_arbitros=a.max_arbitros)
    print("Quadros:", res["quadros"], "| números finais:", res["numeros_finais"], "| eventos:", len(res["eventos"]))


if __name__ == "__main__":
    _main()
