# Verificação de viabilidade do dataset

Dataset: **basketball-player-detection-3** (Roboflow Universe, fork próprio exportado em 14/11/2026)
Link: https://universe.roboflow.com/roboflow-jvuqo/basketball-player-detection-3-ycjdo

Status: **viável**. Conferido a partir dos arquivos extraídos em `data/`.

## Checklist

- [x] Dataset baixado e extraído (formato YOLO26, sem augmentation)
- [x] Licença: **CC BY 4.0** (campo `license` do `data.yaml`)
- [x] Imagens por conjunto: train 464 / valid 96 / test 94 (total 654, PNG, cerca de 760 MB)
- [x] Classes (10): ball, ball-in-basket, number, player, player-in-possession, player-jump-shot, player-layup-dunk, player-shot-block, referee, rim
- [x] Sem vazamento entre conjuntos: nenhum trecho de vídeo aparece em mais de um conjunto (conferido pelos nomes dos arquivos)
- [ ] Contagem **exata** de instâncias por classe e conjunto: sai da etapa 3 do notebook 01
- [x] Origem: 21 trechos curtos de jogos do Boston Celtics (Knicks e Magic); imagens de transmissão, uso acadêmico com citação da fonte
- [ ] Confirmar com o professor se dataset do Roboflow é aceito (o Capítulo 5 do curso ensina esse fluxo)

## Achados

- Amostra aleatória de 44 arquivos de rótulos (cerca de 7% do total): 420 `player`, 269 `number`, 124 `referee`, 43 `rim`, 41 `ball`,
  e só 8 `player-in-possession`, 6 `player-jump-shot`, 4 `ball-in-basket`, 3 `player-shot-block` e 1 `player-layup-dunk`.
  As classes de ação têm poucos exemplos. Isso é amostra, não contagem final.
- Os quadros do mesmo trecho são muito parecidos, então a diversidade real é de cerca de 21 cenas.
- Validação e teste têm só 3 trechos cada: o mAP vai oscilar e algumas classes de ação podem nem aparecer no teste.

## Decisão

- [x] Seguir com este dataset (fase 1)
- [ ] Fase 2 (opcional): reforçar com o subconjunto de números do E-BARD, depois de confirmar licença e tamanho

Observações:
