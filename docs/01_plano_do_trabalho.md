# Plano do trabalho

## Objetivo

Treinar e avaliar um detector YOLO (família YOLO26, conforme o Capítulo 5 do curso) para localizar jogadores, número de camisa e ações em partidas de basquete, e usá-lo num pipeline de vídeo (rastreamento + leitura do número + ação suavizada) que gera ao final um vídeo anotado de uma jogada.

## Perguntas que o trabalho responde

1. Qual o desempenho (mAP50 e mAP50-95) de um YOLO pequeno treinado com apenas 654 imagens?
2. Quais classes são fáceis (`player`, `referee`) e quais são difíceis (`ball`, `number`, classes de ação raras)?
3. Comparar tamanhos de modelo (n vs s) e, se der tempo, com RF-DETR.

## Método

- **Dados:** exportar do Roboflow em formato YOLO (train/valid/test já definidos pelo autor). Não aplicar augmentation antes de dividir, para não vazar dados entre treino e teste.
- **Modelos:** `yolo26n` e `yolo26s` com pesos pré-treinados (transfer learning). Se a versão não existir na sua instalação do `ultralytics`, usar `yolo11n`/`yolo11s` e registrar isso no relatório.
- **Treino:** 50 a 100 épocas, imagem 640, early stopping, mesma semente para comparação justa.
- **Métricas:** precisão, recall, mAP50, mAP50-95 geral e por classe, matriz de confusão, exemplos de acertos e erros.
- **Análise:** impacto do desbalanceamento (classes de ação são raras), objetos pequenos (bola), oclusão.

## Pipeline do vídeo final

Detector → ByteTrack (ID por jogador) → número ligado ao jogador → OCR com votação por jogador → ação suavizada no tempo → vídeo anotado. Código em `src/pipeline_basquete.py`, uso em `notebooks/02_pipeline_video.ipynb`.

## Entregáveis

- Notebooks reprodutíveis (`01_treino_yolo_basketball.ipynb` e `02_pipeline_video.ipynb`) e o módulo `src/pipeline_basquete.py`.
- Vídeo final de uma jogada com jogador, número e ação.
- Repositório no GitHub/GitLab com README, link do dataset e resultados.
- Texto curto de escrita (`relatorio/`) e apresentação.

## Cronograma sugerido

| Etapa | Prazo sugerido |
|---|---|
| Verificar dataset e licença | 1 dia |
| Preencher a planilha com título, tipo e link | 1 dia |
| Treino baseline (yolo26n) e primeiras métricas | 2 a 3 dias |
| Experimentos (modelo s, hiperparâmetros, RF-DETR opcional) | 3 a 4 dias |
| Escrita e slides | 3 a 4 dias |

Ajuste as datas conforme o dia de apresentação definido pelo professor.

## Riscos e plano B

| Risco | Plano B |
|---|---|
| Licença do dataset restritiva ou não clara | Citar a fonte, usar só para fins acadêmicos, ou trocar por "Basketball Detection" (yolo-bvles) ou "Basketball Players" (roboflow-universe-projects) |
| Classes de ação com poucas amostras | Agrupar classes de ação ou reportar mAP por classe e discutir a limitação |
| Dataset pequeno demais | Fine-tuning com pesos pré-treinados; augmentation só no treino |
| OCR erra muitos números | Votação por jogador já reduz o erro; se ainda ficar fraco, fase 2 com dados de número do E-BARD ou um classificador de dígitos próprio |
| GPU de 4 GB insuficiente | Reduzir batch, desligar AMP, ou treinar no Colab (ver `04_ambiente_windows.md`) |
| Download pelo Roboflow indisponível | Exportar manualmente pelo site (botão Download Dataset, formato YOLO) e colocar em `data/` |
| Quiser outro tipo de tarefa | SpaceJam (classificação de ações) ou NFL Helmets, ambos na lista da pesquisa |
