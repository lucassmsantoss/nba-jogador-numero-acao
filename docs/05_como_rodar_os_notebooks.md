# Como rodar os notebooks

Abra o Jupyter pela raiz do projeto (veja `04_ambiente_windows.md`) e abra os notebooks pela pasta `notebooks/`,
para os caminhos relativos funcionarem. Rode as células de cima para baixo.

```powershell
cd "C:\Users\lucas\Saida one drive\Documentos\Mestrado\Visão Computacional\Trabalho1_NBA_Deteccao"
python -m jupyterlab
```

## Ordem

| Notebook | O que faz | Tempo aproximado (GTX 1650) |
|---|---|---|
| `01_treino_yolo_basketball.ipynb` | Explora o dataset (contagem por classe) e treina o baseline `yolo26n` 640 px | ~25 min |
| `03_avaliar_baseline.ipynb` | Avalia o baseline em validação e teste, por classe, com matriz de confusão | ~5 min |
| `04_experimentos.ipynb` | Treina `yolo26s` 640 px e `yolo26n` 960 px e compara com o baseline | ~2 h 40 min |
| `07_correcoes_numero_e_arbitro.ipynb` | Gera os recortes de pessoas, treina o detector de número (2ª etapa) e mede o filtro de árbitros | ~70 min |
| `06_avaliar_ocr.ipynb` | Recorta números, você anota à mão, e mede a acurácia do OCR | ~30 min de anotação |
| `08_video_final.ipynb` | Monta o vídeo de demonstração com os 3 trechos do teste (detector final `yolo26s`) | ~5–10 min |
| `09_video_continuo.ipynb` | Vídeo contínuo em tempo real (~40 s) com um clipe do SportsMOT e teste de generalização. Precisa do `val.tar` (6,59 GB) em `Downloads` | ~10–20 min |

O `04` é o mais demorado. Deixe o notebook na tomada e pause a sincronização do OneDrive. Se o Jupyter fechar no
meio, rode de novo: o que já terminou é pulado.

## O que cada notebook gera

- **01** → `runs/baseline_n/`, `runs/best_baseline.pt`, exemplos em `runs/exemplos_teste/`.
- **03** → `runs/baseline_n_por_classe_{valid,test}.csv` e `.png`, `runs/baseline_n_resumo.csv`.
- **04** → `runs/s_640/`, `runs/n_960/`, `runs/resultados_experimentos.{csv,md}`, `runs/resultados_por_classe.csv`,
  `runs/comparacao_experimentos.png`.
- **07** → `data_numeros/` (recortes), `runs/numero_n320/`, `runs/best_numero.pt`, `runs/comparacao_numero_v1_v2.csv`,
  `runs/comparacao_filtro_arbitro.csv`, `runs/hist_conf_arbitro.png`.
- **06** → `ocr/recortes/*.png`, `ocr/gabarito.csv` (anotação manual) e `ocr/resultado_ocr.csv`.
- **09** → `videos/saida/video_continuo.mp4`, `videos/saida/resumo_video_continuo.csv`, `videos/saida/generalizacao_sportsmot.csv`;
  o clipe extraído fica em `Downloads/sportsmot_extraido/` (fora do OneDrive).
- **08** → `videos/saida/video_final.mp4`, `videos/saida/resumo_video_final.csv` e os trechos em `videos/saida/segmentos/`.

Cada notebook termina com uma seção "Anotações para o relatório".

## Anotando o gabarito do OCR (notebook 06)

Há uma célula interativa: aparece um recorte por vez e você digita o número que enxerga.
- Número visível (`7`, `23`, `0`, `00`) + Enter.
- `?` se não der para ler nem a olho nu (fica fora da conta, mas é contado).
- Enter vazio pula; `s` salva e sai. Rodar a célula de novo continua de onde parou.

## Problemas comuns

| Sintoma | O que fazer |
|---|---|
| `CUDA out of memory` | O `04` e o `07` já reduzem o batch sozinhos. No `03`, troque `BATCH = 8` por `4` |
| Perda `nan` no treino | Troque `AMP = True` por `AMP = False` |
| Treino travado ou muito lento | Pause o OneDrive; confira `nvidia-smi` para ver se a GPU está em uso |
| Mudança no `src/` não aparece no notebook | Reinicie o kernel (Kernel → Restart) |

## Como ler os resultados

- Validação e teste têm só **3 trechos de vídeo cada**. Diferenças pequenas de mAP entre modelos
  (por exemplo 0,01 a 0,03) podem ser só ruído.
- Classe com poucas instâncias no teste dá mAP instável; classe com 0 instâncias não aparece.
- Todos os experimentos usam a mesma semente (42).
