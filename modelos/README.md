# Pesos finais

| Arquivo | Modelo | Entrada | Classes | Origem |
|---|---|---|---|---|
| `detector_yolo26s_640.pt` | YOLO26s | 640 px | 10 (jogador, ações, árbitro, bola, aro, número...) | notebook 04, experimento `s_640` (melhor época) |
| `numero_yolo26n_320.pt` | YOLO26n | 320 px | 1 (`number`, dentro do recorte de uma pessoa) | notebook 07, treino `numero_n320` |

Uso no pipeline:

```powershell
python src/pipeline_basquete.py --weights modelos/detector_yolo26s_640.pt --pesos-numero modelos/numero_yolo26n_320.pt --video <clipe>.mp4 --out <saida>.mp4
```
