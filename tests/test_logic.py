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
