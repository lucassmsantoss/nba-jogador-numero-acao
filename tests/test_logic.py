import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import pipeline_basquete as pb

# --- ligação número -> jogador
players = [(1, [100, 100, 200, 400]), (2, [150, 120, 260, 420]), (3, [500, 100, 600, 400])]
numbers = [[170, 160, 190, 200],   # dentro de 1 e 2 -> vence o menor (1: 100x300=30000 vs 110x300=33000)
           [550, 150, 570, 190],   # dentro de 3
           [550, 380, 570, 399],   # fora da região do tronco do 3 (parte baixa) -> sem ligação
           [900, 100, 920, 130]]   # fora de todos
links = pb.link_numbers_to_players(numbers, players)
assert links == [(0, 1), (1, 3)], links

# --- limpeza de dígitos
assert pb.clean_digits("3 0") == "30"
assert pb.clean_digits("123") is None
assert pb.clean_digits("abc") is None
assert pb.clean_digits("00") == "00"

# --- votação
v = pb.NumberVoter(min_votes=2, settle_votes=4)
v.add(7, "30", 0.9); assert v.best(7) is None          # só 1 voto
v.add(7, "38", 0.4); v.add(7, "30", 0.8)
assert v.best(7) == "30"
assert not v.settled(7)
v.add(7, "30", 0.7); v.add(7, "30", 0.7)
assert v.settled(7)
assert v.best(99) is None

# --- suavização de ação
s = pb.ActionSmoother(window=5, min_hits=3, hold=4)
seq = [None, "arremesso", None, "arremesso", "arremesso", None, None, None, None, None, None, None]
out = [s.update(1, a, i) for i, a in enumerate(seq)]
assert out[:3] == [None, None, None]
assert out[4] == "arremesso"            # 3 detecções na janela
assert out[5] == "arremesso" and out[8] == "arremesso"  # mantida (hold=4 a partir do quadro 4)
assert out[9] == "arremesso" and out[10] is None   # hold estendido até o ultimo quadro com 3 acertos (5) + 4
# ação isolada (1 detecção) não aparece
s2 = pb.ActionSmoother(window=5, min_hits=3, hold=4)
assert all(s2.update(2, a, i) is None for i, a in enumerate([None, "toco", None, None, None]))
print("lógica OK")

# --- silhueta: ligação caixa -> máscara pelo maior IoU, uma máscara por caixa
caixas = [[100, 100, 200, 400], [500, 100, 600, 400], [900, 100, 950, 200]]
seg = [[505, 110, 600, 395], [98, 95, 205, 405]]
assert pb.ligar_silhuetas(caixas, seg) == {0: 1, 1: 0}

# --- cor da camisa e separação em 2 times
import numpy as np
img = np.zeros((400, 400, 3), np.uint8)
img[:, :200] = (240, 240, 240)        # camisa branca
img[:, 200:] = (90, 40, 10)           # camisa azul-marinho (BGR)
img[60:90, 260:300] = (0, 120, 255)   # número laranja: não pode mudar a cor dominante
branco = pb.cor_camisa(img, [20, 0, 180, 400])
marinho = pb.cor_camisa(img, [220, 0, 380, 400])
assert branco[0] > 200 and marinho[0] < 80, (branco, marinho)
times, cores = pb.separar_times({1: [branco] * 4, 2: [branco] * 3, 3: [marinho] * 5, 4: [marinho] * 3, 5: [branco]})
assert times[1] == times[2] == times[5] == 0 and times[3] == times[4] == 1   # time 0 = camisa mais clara
assert cores[1][0] > cores[1][2]                                             # time 1 continua azul (B > R)

# --- desenho sem caixas roda com e sem silhueta
q = np.zeros((720, 1280, 3), np.uint8)
recs = [{"box": [100, 200, 180, 400], "name": "player", "conf": 0.9, "id": 1, "action": None,
         "contorno": np.array([[110, 205], [170, 205], [175, 395], [105, 395]], np.float32)},
        {"box": [300, 5, 380, 200], "name": "player-in-possession", "conf": 0.8, "id": 3, "action": None},
        {"box": [600, 300, 620, 320], "name": "ball", "conf": 0.7, "id": None}]
pb._draw_frame(q, recs, pb.NumberVoter(), numeros={1: "9"}, times={1: 0, 3: 1},
               cores_time=[(255, 255, 255), (200, 80, 20)])
assert q.any()
print("silhueta e times OK")

# --- jogadores sobrepostos: cada contorno fica na própria caixa e o de trás perde a parte encoberta
H, W = 300, 300
m_tras = np.zeros((H, W), bool); m_tras[40:200, 100:160] = True     # jogador de trás (pé em y=200)
m_frente = np.zeros((H, W), bool); m_frente[80:260, 140:200] = True  # jogador da frente (pé em y=260)
m_frente[90:110, 60:100] = True                                      # "vazamento" da máscara para fora da caixa
cx_tras, cx_frente = [100, 40, 160, 200], [140, 80, 200, 260]
lig = pb.ligar_silhuetas([cx_tras, cx_frente], [cx_tras, [60, 80, 200, 260]], mascaras=[m_tras, m_frente])
assert lig == {0: 0, 1: 1}, lig
conts = pb.recortar_contornos([cx_tras, cx_frente], lig, [m_tras, m_frente])
assert conts[1][:, 0].min() >= 140 - 4            # vazamento cortado pela caixa (com folga de 6%)
import cv2
pint = [cv2.fillPoly(np.zeros((H, W), np.uint8), [np.round(conts[k]).astype(np.int32)], 1) for k in (0, 1)]
assert (pint[0] & pint[1]).sum() < 0.03 * pint[1].sum()   # o de trás praticamente não invade o da frente
assert pint[0][50, 130] == 1 and pint[1][200, 170] == 1
print("sobreposição OK")
