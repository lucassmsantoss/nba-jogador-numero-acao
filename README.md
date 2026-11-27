# Jogador, número da camisa e ação em partidas de basquete com YOLO26

**Trabalho Final – Visão Computacional (PPGTI3007), PPGTI/UFRN, 2026.2**
Prof. Helton Maia · Aluno: Lucas Medeiros dos Santos

Categoria do trabalho: **Detecção de Objetos** (com rastreamento e leitura de texto no pós-processamento).

| | |
|---|---|
| Dataset de treino | [basketball-player-detection-3](https://universe.roboflow.com/roboflow-jvuqo/basketball-player-detection-3-ycjdo) (Roboflow Universe, CC BY 4.0) |
| Dataset de generalização | [SportsMOT](https://huggingface.co/datasets/MCG-NJU/SportsMOT) (Cui et al., ICCV 2023, CC BY-NC 4.0) |
| Vídeos de demonstração | [`videos/saida/video_final.mp4`](videos/saida/video_final.mp4) (trechos do teste) · [`videos/saida/video_continuo.mp4`](videos/saida/video_continuo.mp4) (40 s contínuos, jogo inédito) |
| Modelos finais | [`modelos/`](modelos/) |
| Como reproduzir | [Apêndice B](#apêndice-b--como-reproduzir) |

**Sumário:** [Resumo](#resumo) · [1. Introdução](#1-introdução) ·
[2. Desenvolvimento / Técnicas Utilizadas](#2-desenvolvimento--técnicas-utilizadas) · [3. Resultados](#3-resultados) ·
[Referências](#referências) · [Apêndices](#apêndice-a--estrutura-do-repositório)

---

## Resumo

Este trabalho desenvolve um sistema que, a partir de vídeo de transmissão de basquete, localiza jogadores, árbitros, bola
e aro, reconhece a **ação** do jogador (posse de bola, arremesso, toco), lê o **número da camisa** e gera um vídeo anotado
da jogada. O detector principal é um YOLO26 ajustado (*fine-tuning*) em 654 imagens de jogos da NBA. O diagnóstico do
primeiro modelo mostrou que ele **não encontrava nenhum número de camisa** (mAP = 0) e confundia torcedores com árbitros.
Para o número, foi proposta uma **detecção em duas etapas** (pessoa → recorte em resolução cheia → detector de número),
que encontrou 93% dos números do teste; para os árbitros, um filtro de confiança e de quantidade eliminou os falsos
positivos. Entre os experimentos, o **YOLO26s a 640 px** foi o melhor detector (mAP50-95 de 0,60 no teste, contra 0,43 do
baseline). Em vídeos contínuos de jogos **nunca vistos no treino** (basquete feminino da FIBA e universitário da NCAA, do
dataset SportsMOT), a detecção de jogadores manteve precisão e recall entre 0,93 e 0,96. O ponto fraco do sistema é a
**identidade ao longo do tempo** (troca de IDs e leitura do número), discutido na análise crítica.

---

## 1. Introdução

### 1.1 Problema abordado

Em análise esportiva, saber **quem** é cada jogador e **o que** ele está fazendo em cada momento é a base para estatísticas
automáticas (arremessos por jogador, tempo de posse, tocos), para gerar destaques e para apoiar a arbitragem. Hoje esse
levantamento é, em grande parte, manual. Fazê-lo automaticamente a partir do vídeo de transmissão é difícil por quatro
motivos:

- **a câmera é aberta e se move**, então cada jogador ocupa uma área pequena da imagem;
- **os jogadores se sobrepõem o tempo todo**, o que provoca oclusões e troca de identidade;
- **o número da camisa ocupa poucos pixels** (~25 px de altura em 1080p) e muitas vezes está de lado, borrado ou
  encoberto;
- **as ações são breves e raras**: um toco ou um arremesso dura poucos quadros e se parece muito com um jogador comum.

### 1.2 Aplicação desenvolvida

A aplicação é um pipeline de visão computacional em Python que recebe um **vídeo de transmissão de basquete** e devolve:

1. um **vídeo anotado**, em que cada pessoa recebe uma caixa e uma etiqueta com o tipo (jogador, árbitro), o **ID** de
   rastreamento, o **número da camisa** (`#31` quando confirmado, `#31?` quando provável) e a **ação** em curso (com a
   bola, arremesso, toco); bola, aro e cesta convertida também são marcados;
2. uma **tabela de eventos** (CSV) com o quadro, o instante, o ID, o número e a ação de cada evento (início de ação ou
   troca de posse);
3. um **resumo** do vídeo: quantos jogadores foram rastreados, quantos tiveram o número identificado e quais números.

Para cada quadro, o sistema:

1. detecta jogadores, árbitros, bola, aro e cesta convertida;
2. reconhece a ação do jogador (posse de bola, arremesso, bandeja/enterrada, toco);
3. identifica o jogador pelo **número da camisa**;
4. mantém a identidade de cada jogador ao longo do tempo (rastreamento).

![Quadro do vídeo contínuo gerado pela aplicação (NCAA, jogo inédito)](relatorio/figuras/10_video_continuo_ncaa.jpg)

A aplicação pode ser usada pelos notebooks (que também treinam e avaliam os modelos) ou pela linha de comando
([Apêndice B](#apêndice-b--como-reproduzir)).

### 1.3 Perguntas investigadas

- Qual o desempenho de um YOLO pequeno treinado com apenas 654 imagens, e quais classes são fáceis ou difíceis?
- Um modelo maior ou uma resolução de entrada maior melhoram objetos pequenos (bola, número)?
- Como detectar e ler um número de ~25 px em imagens 1920x1080 com uma GPU de 4 GB?
- O sistema generaliza para jogos, ligas e arenas que não estavam no treino?

As respostas estão resumidas nas conclusões (seção 3.3).

---

## 2. Desenvolvimento / Técnicas Utilizadas

### 2.1 Dados

**Treino e teste.** O dataset **basketball-player-detection-3** (Roboflow Universe, CC BY 4.0) tem **654 imagens**
1920x1080 tiradas de 21 trechos curtos de transmissões de jogos dos playoffs do Boston Celtics (contra New York Knicks e
Orlando Magic), anotadas com caixas em 10 classes. A divisão do autor é feita **por trecho de vídeo**, então nenhum trecho
aparece em mais de um conjunto (sem vazamento): **464 treino, 96 validação e 94 teste** (o teste tem 3 trechos).

| Classe | Treino | Validação | Teste | Total | Área média da caixa (% da imagem) |
|---|---:|---:|---:|---:|---:|
| `player` | 4301 | 908 | 896 | 6105 | 1,36% |
| `number` | 2855 | 522 | 567 | 3944 | **0,03%** |
| `referee` | 1221 | 287 | 280 | 1788 | 0,95% |
| `rim` | 455 | 96 | 93 | 644 | 0,07% |
| `ball` | 432 | 88 | 88 | 608 | **0,05%** |
| `player-in-possession` | 86 | 17 | 18 | 121 | 1,39% |
| `player-jump-shot` | 72 | 17 | 16 | 105 | 1,40% |
| `player-shot-block` | 64 | 9 | 14 | 87 | 2,21% |
| `ball-in-basket` | 33 | 9 | 8 | 50 | 0,21% |
| `player-layup-dunk` | 33 | **0** | **0** | 33 | 1,90% |

Características que orientaram as escolhas técnicas:

- **Objetos muito pequenos:** o número da camisa ocupa em média 0,03% da imagem (~25 px de altura) e a bola 0,05%.
- **Classes de ação raras:** de 33 a 121 exemplos, contra 6105 de `player`. A classe `player-layup-dunk` não tem nenhum
  exemplo na validação nem no teste e **não pode ser avaliada**.
- **Pouca diversidade:** 21 cenas de um único time mandante, com quadros muito parecidos dentro de cada trecho.
- **Quadros amostrados:** cada trecho cobre no máximo ~9 s de jogo, com no máximo ~5 s de quadros consecutivos; o dataset
  não contém vídeo contínuo.
- **O dataset marca onde está o número, mas não qual é o número.** Para medir a leitura foi preciso anotar uma amostra
  à mão (seção 2.6).

**Generalização.** Para testar o sistema em vídeo contínuo e em jogos inéditos foi usado o **SportsMOT** (Cui et al.,
ICCV 2023; CC BY-NC 4.0): clipes de transmissão em **720p a 25 quadros/s** com o gabarito das caixas dos **jogadores em
quadra** (sem árbitros, bola, número ou ações). Foram usados 40 s de dois clipes do conjunto de validação:

| Clipe | Jogo | Diferenças em relação ao treino |
|---|---|---|
| `v_5ekaksddqrc_c005` | Copa do Mundo de basquete feminino FIBA 2018, Austrália x EUA | outra liga, jogadoras, uniformes, 720p |
| `v_00HRwkvvjtQ_c001` | NCAA 2014 (3ª rodada), Kentucky x Wichita State | basquete universitário, **árbitros de camisa listrada**, 720p |

### 2.2 Visão geral do pipeline

```mermaid
flowchart LR
    A["Quadro de vídeo"] --> B["Detector YOLO26s<br/>640 px, 10 classes"]
    B --> C["Filtro de árbitros<br/>conf ≥ 0,45 e máx. 3"]
    C --> D["ByteTrack<br/>ID por jogador"]
    D --> E["Recorte do jogador<br/>em resolução cheia"]
    E --> F["Detector de número<br/>YOLO26n 320 px"]
    F --> G["EasyOCR<br/>só dígitos"]
    G --> H["Votação por ID<br/>confirmado / provável"]
    D --> I["Ações: suavização,<br/>posse estável, toco confirmado"]
    H --> J["Vídeo anotado<br/>e tabela de eventos"]
    I --> J
```

O vídeo é processado em **duas passadas**. Na primeira, cada quadro passa pela detecção, pelo filtro de árbitros, pelo
rastreamento e pela leitura do número, e o resultado de cada quadro é guardado. Entre as passadas, as decisões que
dependem do vídeo inteiro são tomadas: o número final de cada ID, a confirmação dos tocos e a lista de eventos. Na segunda
passada o vídeo é desenhado com essas decisões, de modo que o número de um jogador aparece desde o primeiro quadro em que
ele surge, e não só depois de ter sido lido.

O código está em [`src/pipeline_basquete.py`](src/pipeline_basquete.py) e
[`src/numero_cascata.py`](src/numero_cascata.py); o treino e os experimentos, nos notebooks de [`notebooks/`](notebooks/).

### 2.3 Detecção de objetos: YOLO26 com *fine-tuning*

**Algoritmo.** O YOLO (*You Only Look Once*) é um detector de **um estágio**: uma única passada da rede convolucional
prevê, para cada região da imagem, as caixas e as probabilidades das classes, sem uma etapa separada de propostas de
região. A rede tem três partes: o *backbone* extrai características em várias escalas, o *neck* combina essas escalas
(útil para objetos de tamanhos muito diferentes, como um jogador e a bola) e a *head* faz as previsões. Foi usada a versão
**YOLO26** da Ultralytics (Jocher et al., 2026), que traz quatro mudanças em relação às anteriores:

- **inferência sem NMS** (*end-to-end*): uma cabeça treinada com atribuição um-para-um já entrega uma única caixa por
  objeto, dispensando a supressão de não-máximos no pós-processamento;
- **remoção da DFL** (*Distribution Focal Loss*), o que simplifica a regressão das caixas;
- **ProgLoss**, que ajusta ao longo do treino o peso de cada termo da função de perda;
- **STAL** (*Small-Target-Aware Label Assignment*), que garante exemplos positivos para objetos pequenos durante o treino,
  relevante aqui para bola e número; e o otimizador **MuSGD**.

**Transferência de aprendizado.** Os modelos partem de pesos pré-treinados no COCO (80 classes do cotidiano, incluindo
`person` e `sports ball`) e são ajustados às 10 classes do basquete. Com só 464 imagens de treino, aproveitar o que a rede
já sabe sobre pessoas e bordas é o que torna o treino viável.

**Configuração**, comum a todos os treinos e escolhida para caber nos 4 GB de uma NVIDIA GTX 1650:

| Parâmetro | Valor |
|---|---|
| Épocas | até 80, com parada antecipada (*patience* = 20) |
| Batch | 8 (4 no modelo a 960 px) |
| Otimizador e taxa de aprendizado | automáticos da Ultralytics (lr0 = 0,01) |
| Aumento de dados | padrão da Ultralytics (mosaico, espelhamento horizontal, variação de cor) |
| Precisão mista (AMP) | ligada |
| Semente | 42 (mesma em todos os experimentos) |

**Experimentos.** Foram comparadas três configurações: **`yolo26n` a 640 px** (baseline), **`yolo26s` a 640 px** (modelo
maior, cerca de 4 vezes mais parâmetros) e **`yolo26n` a 960 px** (resolução maior). A comparação separa o efeito da capacidade
do modelo do efeito da resolução de entrada.

### 2.4 Número da camisa em duas etapas (cascata)

O baseline não detectou nenhum número (seção 3.1.1). Ao reduzir uma imagem 1920x1080 para 640 px, um número de 25 px fica
com ~8 px, pequeno demais para o detector leve. A solução foi dividir o problema:

1. o detector principal encontra a **pessoa** (jogador em qualquer ação ou árbitro);
2. a pessoa é **recortada da imagem original em resolução cheia**, com 10% de margem;
3. um **segundo detector** (`yolo26n`, 320 px, uma classe), treinado só em recortes de pessoas, encontra o número dentro
   do recorte, onde ele ocupa ~10–15% da altura.

O dataset da segunda etapa foi **gerado automaticamente a partir dos rótulos existentes**, sem anotação nova: cada pessoa
rotulada vira um recorte com as caixas de número cujo centro está dentro dela, com as coordenadas convertidas para o
recorte; recortes sem número entram como **exemplos negativos**, para o detector aprender que nem toda pessoa mostra o
número. A divisão treino/validação/teste original é mantida.

| Conjunto | Recortes | Números | Recortes sem número |
|---|---:|---:|---:|
| Treino | 5775 | 3559 | 2606 |
| Validação | 1238 | 615 | 657 |
| Teste | 1223 | 708 | 579 |

![Recortes de treino com a caixa do número](relatorio/figuras/03_recortes_treino_numero.png)

### 2.5 Rastreamento: ByteTrack

O **ByteTrack** (Zhang et al., 2022), integrado à Ultralytics, atribui um ID a cada pessoa e o mantém entre quadros. Para
cada trilha, um **filtro de Kalman** prevê onde a caixa estará no quadro seguinte; as detecções novas são associadas às
previsões pela sobreposição (IoU), com o **algoritmo húngaro**. O diferencial do ByteTrack é associar em duas rodadas:
primeiro as detecções de alta confiança e depois as de **baixa confiança**, que costumam ser jogadores parcialmente
encobertos e que outros rastreadores descartariam.

Como o número é procurado dentro do recorte de cada jogador rastreado, a associação número → jogador é direta. No vídeo
contínuo foram feitos dois ajustes:

- o rastreador espera até **75 quadros (3 s)** por um jogador encoberto antes de descartar o ID (o padrão é 30);
- um ID novo que surge até 2 s depois, perto de onde um ID numerado sumiu, **herda o número**.

### 2.6 Leitura do número: OCR com votação em dois níveis

**OCR.** O recorte do número é ampliado para 64 px de altura, convertido para tons de cinza e lido pelo **EasyOCR**, que
combina o detector de texto **CRAFT** (Baek et al., 2019) com o reconhecedor **CRNN** (Shi et al., 2017): uma rede
convolucional extrai características, uma LSTM bidirecional lê a sequência e a decodificação CTC produz o texto. A leitura
é restrita aos dígitos 0–9, e leituras com mais de 2 dígitos são descartadas.

**Votação temporal.** Uma leitura isolada é pouco confiável (seção 3.1.3). Por isso cada ID acumula leituras ao longo do
vídeo, ponderadas pela confiança do OCR, e o número exibido sai de uma votação com dois níveis:

- **confirmado** (`#31`): 2 leituras iguais com confiança do OCR ≥ 0,6;
- **provável** (`#31?`): 2 leituras iguais com confiança entre 0,3 e 0,6, explicadas por uma legenda no vídeo.

O número decidido fica **fixo no ID durante todo o vídeo**, e dois IDs visíveis ao mesmo tempo não recebem o mesmo número
(prevalece o confirmado e, entre iguais, o de mais votos).

**Gabarito manual.** Para medir o OCR isoladamente, foram sorteadas 150 caixas `number` reais e o número de cada uma foi
anotado à mão. Foram usadas caixas do gabarito (e não do detector) para medir só a leitura; como o OCR é pré-treinado,
usar recortes do conjunto de treino não causa vazamento.

### 2.7 Regras de domínio

Algumas regras simples, tiradas do conhecimento do jogo, corrigem erros que o detector sozinho comete:

- **Filtro de falsos árbitros:** limiar de confiança próprio para `referee` (0,45; o padrão das outras classes é 0,25) e
  **no máximo 3 árbitros por quadro**, o número de árbitros em um jogo da NBA.
- **Suavização das ações:** uma ação só é mostrada se aparecer em pelo menos 3 dos últimos 7 quadros daquele jogador, e
  fica na tela por mais 12 quadros.
- **Posse de bola estável:** um único jogador com a bola por vez. A posse não cai durante o drible (quando a classe some
  por alguns quadros) e só passa para outro jogador quando ele aparece com a bola em pelo menos 3 dos últimos 8 quadros
  **e** mais vezes que o dono atual (histerese).
- **Toco confirmado:** o detector marca `player-shot-block` sempre que um defensor salta contra o arremessador. Como a
  caixa não mostra o toque na bola, o toco só é mantido se **a bola aparecer perto das mãos do defensor** durante o lance
  e **não houver cesta** nos 2 s seguintes.

### 2.8 Métricas e protocolo de avaliação

**Métricas de detecção.** Uma caixa prevista é um acerto (verdadeiro positivo, VP) quando cobre um objeto do gabarito da
mesma classe com **IoU** (área da interseção dividida pela área da união das duas caixas) acima de um limiar. A partir
disso:

- **precisão** = VP / (VP + FP): das caixas previstas, quantas estão certas;
- **recall** = VP / (VP + FN): dos objetos do gabarito, quantos foram encontrados;
- **AP** (*average precision*): área sob a curva precisão × recall de uma classe, variando o limiar de confiança;
- **mAP50**: média do AP de todas as classes com IoU ≥ 0,5;
- **mAP50-95**: média do mAP para IoU de 0,50 a 0,95, de 0,05 em 0,05. É a **métrica principal**, porque também cobra a
  precisão da localização da caixa.

**Protocolo.**

- **Seleção de modelo** pela validação; **resultados reportados no teste**, não usado para treinar nem escolher a época.
- **Número, ponta a ponta:** um número do gabarito conta como encontrado se alguma caixa prevista o cobre com IoU ≥ 0,3.
- **OCR:** acurácia exata (número inteiro correto) nos 136 recortes anotados.
- **Árbitro:** uma detecção é verdadeira se cobre um árbitro do gabarito com IoU ≥ 0,5.
- **Generalização (SportsMOT):** caixas de jogador previstas comparadas com o gabarito quadro a quadro (IoU ≥ 0,5).
- **Velocidade:** quadros por segundo processados na GTX 1650, pipeline completo.

### 2.9 Ferramentas e ambiente

| Ferramenta | Uso |
|---|---|
| Python 3.14, ambiente `venv` | linguagem e isolamento das dependências |
| Ultralytics 8.4 (YOLO26) e PyTorch com CUDA 12.6 | treino, avaliação, inferência e rastreamento (ByteTrack) |
| EasyOCR | leitura do número |
| OpenCV, NumPy, pandas, Matplotlib | leitura e escrita de vídeo, desenho, tabelas e gráficos |
| Jupyter | notebooks de treino, avaliação e geração dos vídeos |
| NVIDIA GeForce GTX 1650 (4 GB), Windows | hardware de treino e inferência |

---

## 3. Resultados

Resumo dos principais resultados (detalhes nas subseções):

| O que foi medido | Antes | Depois |
|---|---:|---:|
| Detector, mAP50-95 no teste | 0,427 (baseline `yolo26n`) | **0,603** (`yolo26s`) |
| Números de camisa encontrados no teste | 0 / 567 | **528 / 567** (cascata) |
| Falsos árbitros no teste | 18 | **0** (filtro) |
| Acurácia do OCR quando lê algo | – | **83,8%** |
| Jogadores em jogos inéditos (SportsMOT), precisão / recall | – | **0,94–0,96 / 0,93–0,95** |
| Velocidade do pipeline completo | – | **~15 quadros/s** |

### 3.1 Métricas de desempenho

#### 3.1.1 Baseline (`yolo26n`, 640 px) e diagnóstico

No teste, o baseline teve **mAP50 de 0,61 e mAP50-95 de 0,43** (precisão 0,60, recall 0,58). As classes grandes e bem
representadas foram bem: `player` 0,75 e `referee` 0,78 de mAP50-95. Dois problemas ficaram claros:

1. **Nenhum número foi detectado:** mAP = 0 e, na matriz de confusão, todos os 567 números do teste foram perdidos. Sem
   caixa de número, o OCR nunca roda, e nenhum número aparecia no vídeo.
2. **Falsos árbitros:** pessoas de roupa escura fora da quadra eram marcadas como `referee`.

![Predições do baseline em uma imagem do teste](relatorio/figuras/01_baseline_exemplo_teste.jpg)

![mAP50-95 por classe do baseline no teste](relatorio/figuras/02_baseline_por_classe_teste.png)

#### 3.1.2 Experimentos: tamanho do modelo e resolução

| Experimento | Modelo | Entrada | Épocas | Treino | Precisão | Recall | mAP50 | **mAP50-95** | Inferência |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | yolo26n | 640 | 80 | 25 min | 0,597 | 0,578 | 0,609 | 0,427 | 8,7 ms |
| **s_640** | **yolo26s** | **640** | 61 | 104 min | 0,790 | **0,763** | **0,806** | **0,603** | 12,0 ms |
| n_960 | yolo26n | 960 | 79 | 58 min | **0,831** | 0,698 | 0,802 | 0,581 | 14,4 ms |

*Conjunto de teste. Inferência na GTX 1650.*

![Comparação dos experimentos](relatorio/figuras/04_comparacao_experimentos.png)

mAP50-95 por classe no teste:

| Classe | Instâncias no teste | baseline | s_640 | n_960 |
|---|---:|---:|---:|---:|
| `player` | 896 | 0,750 | 0,801 | **0,810** |
| `referee` | 280 | 0,779 | 0,831 | **0,834** |
| `rim` | 93 | 0,603 | **0,715** | 0,660 |
| `number` | 567 | 0,000 | 0,524 | **0,553** |
| `ball` | 88 | 0,245 | 0,458 | **0,519** |
| `player-shot-block` | 14 | 0,472 | **0,703** | 0,558 |
| `player-jump-shot` | 16 | 0,551 | **0,658** | 0,636 |
| `player-in-possession` | 18 | 0,332 | **0,452** | 0,395 |
| `ball-in-basket` | 8 | 0,108 | **0,285** | 0,265 |
| `player-layup-dunk` | 0 | – | – | – |

As duas variações melhoraram muito sobre o baseline (+0,15 a +0,18 de mAP50-95). O **`yolo26s` a 640 px** teve o melhor
resultado geral e foi escolhido como **detector final**. O `yolo26n` a 960 px ficou próximo, foi melhor nos objetos
pequenos (`ball`, `number`) e treinou em metade do tempo. As ações se beneficiaram mais da capacidade do modelo do que
da resolução.

![Matriz de confusão normalizada do yolo26s no teste](relatorio/figuras/05_matriz_confusao_s640_teste.png)

A matriz de confusão do `yolo26s` mostra que as **ações são confundidas com "jogador" comum**: 56% da posse de bola, 44%
dos arremessos e 64% dos tocos foram previstos como `player`. A ação é uma distinção fina sobre a mesma pessoa, com
pouquíssimos exemplos. Já a `ball` é perdida como fundo em 20% dos casos.

#### 3.1.3 Número da camisa

**Detecção (duas etapas).** Comparação ponta a ponta no teste, com as pessoas encontradas pelo detector principal:

| Versão | Números encontrados | Recall | Precisão |
|---|---:|---:|---:|
| v1: classe `number` do detector baseline (imagem inteira a 640 px) | 0 / 567 | 0,00 | – |
| **v2: duas etapas (recorte da pessoa em resolução cheia)** | **528 / 567** | **0,93** | **0,91** |

Nos recortes de teste, o detector da segunda etapa teve precisão 0,91, recall 0,96, mAP50 0,98 e mAP50-95 0,70, com
2,3 ms por recorte.

![Números encontrados pela cascata (verde) em uma imagem do teste](relatorio/figuras/06_cascata_numero_exemplo.png)

Os modelos maiores da seção 3.1.2 também aprenderam a classe `number` (mAP50 de 0,91 no `yolo26s` e 0,93 no `yolo26n` a
960 px). A falha do baseline vinha, portanto, da combinação de modelo pequeno com resolução baixa, e não só do tamanho do
número em pixels. A cascata continua vantajosa: com um detector leve (5 MB) encontra 93% dos números e entrega ao OCR o
recorte em resolução cheia.

**Leitura (OCR).** Dos 150 recortes sorteados, 136 foram anotados (mediana de 35 px de altura):

| Medida | Resultado |
|---|---:|
| Acurácia exata (número inteiro correto) | **45,6%** (62/136) |
| Recortes sem nenhuma leitura | 45,6% (62/136) |
| Leituras erradas | 8,8% (12/136) |
| Acurácia quando o OCR lê algo | **83,8%** (62/74) |
| Acurácia em números de 1 dígito / 2 dígitos | 49,4% (89) / 39,1% (46) |

O OCR raramente inventa um número; o problema principal é **não ler nada** em recortes borrados, inclinados ou
encobertos. O erro típico é ler só um dos dois dígitos (23 → 3, 42 → 6). Por isso a votação ao longo do vídeo é essencial.

![Exemplos de erros do OCR](relatorio/figuras/08_ocr_erros.png)

#### 3.1.4 Filtro de árbitros

| Versão | Árbitros verdadeiros | Falsos árbitros |
|---|---:|---:|
| Antes (confiança ≥ 0,25) | 266 de 280 | 18 |
| **Depois (confiança ≥ 0,45 e máx. 3 por quadro)** | **262 de 280** | **0** |

O filtro eliminou todos os falsos árbitros ao custo de perder 4 árbitros verdadeiros.

![Confiança das detecções de árbitro](relatorio/figuras/07_hist_conf_arbitro.png)

#### 3.1.5 Vídeo dos trechos de teste

O vídeo [`video_final.mp4`](videos/saida/video_final.mp4) junta os três trechos do conjunto de teste (69 quadros,
exibidos a 5 quadros/s), processados com o detector final (`yolo26s`):

| Trecho | Quadros | IDs rastreados | Com número | Números lidos | Ações confirmadas |
|---|---:|---:|---:|---|---:|
| Celtics x Knicks, jogo 4, Q1 | 30 | 8 | 7 | 3, 4, 8, 9, 32 | 1 |
| Celtics x Knicks, jogo 1, Q1 | 25 | 8 | 6 | 1, 3, 7, 8, 9 | 2 |
| Celtics x Magic, jogo 4, Q1 | 14 | 9 | 7 | 0, 5, 7, 8, 10, 34, 42 | 0 |

![Quadro do vídeo dos trechos de teste](relatorio/figuras/09_video_final_trecho3.png)

Na conferência visual, os números correspondem aos jogadores reais da série (por exemplo, 42, 34, 10, 8, 7 e 5 no quadro
acima). Com o baseline, o #4 do primeiro trecho era exibido como #32; com o `yolo26s` o #4 passou a aparecer.

#### 3.1.6 Vídeo contínuo e generalização para jogos inéditos

Com o SportsMOT foram processados **40 s contínuos (1.000 quadros, 25 quadros/s, em tempo real)** de cada jogo. O vídeo
entregue é o da NCAA, com todas as regras das seções 2.5 a 2.7.

**Detecção de jogadores contra o gabarito do SportsMOT** (IoU ≥ 0,5):

| Jogo | Jogadores no gabarito | Precisão | Recall | Velocidade do pipeline |
|---|---:|---:|---:|---:|
| FIBA feminino 2018, Austrália x EUA | 9.383 | **0,958** | **0,927** | 14,3 quadros/s |
| NCAA 2014, Kentucky x Wichita State | 9.656 | **0,942** | **0,946** | 14,7 quadros/s |

A detecção de jogadores **generalizou bem** para outra liga, outro gênero, outros uniformes e 720p. O pipeline completo
processa cerca de 15 quadros/s na GTX 1650, ~0,6 vez o tempo real.

![Generalização no jogo da FIBA (Austrália x EUA)](relatorio/figuras/11_generalizacao_fiba.jpg)

**Identidade e ações no vídeo da NCAA:**

- **Número:** 27 IDs receberam número (25 confirmados e 2 prováveis). Os números confirmados conferidos visualmente
  correspondem às camisas (#3, #20, #30, #31, #32, entre outros).
- **Árbitros de camisa listrada:** na maior parte dos quadros foram detectados como `referee` (confiança de 0,55 a 0,93),
  mas houve quadros em que o árbitro ficou sem caixa ou foi marcado como jogador.
- **Posse de bola:** a regra de histerese reduziu as trocas de posse registradas de 43 para 32 nos mesmos 40 s.
- **Toco:** com a confirmação pela bola, 1 toco foi mantido e 2 foram descartados (sem a bola perto das mãos ou com
  cesta logo depois). No vídeo da FIBA, processado antes dessa regra, foram marcados 6 tocos em 40 s, a maioria apenas
  defensoras saltando.
- **IDs:** o rastreador criou **49 IDs para cerca de 13 pessoas**. Parte vem de oclusões e parte de **duas caixas na mesma
  pessoa** (uma `player` e outra `player-in-possession`), que viram dois IDs. Nesses casos a posse ainda alterna entre as
  duas caixas.

### 3.2 Análise crítica

**O que funcionou**

- *Fine-tuning* com poucos dados funciona bem para as classes grandes e frequentes: `player`, `referee` e `rim` passam de
  0,7 de mAP50-95 com o `yolo26s`, e a detecção de jogadores manteve precisão e recall entre 0,93 e 0,96 em jogos inéditos.
- A **análise de erro do baseline** apontou onde agir. As correções (cascata, filtro de árbitros) são simples, não
  exigiram anotação nova e tiveram efeito grande: o recall de número foi de 0 para 0,93 e os falsos árbitros de 18 para 0.
- A **votação temporal** transforma um OCR fraco por quadro (46%) em uma identificação utilizável no vídeo, e o marcador
  `#N?` deixa explícito quando o sistema não tem certeza.

**Limitações**

- **Pouca diversidade de dados de treino:** 21 trechos de um único time mandante. A falha com árbitros de camisa listrada
  na NCAA mostra o limite: o modelo só conhece o uniforme cinza dos árbitros da NBA.
- **Teste pequeno:** só 3 trechos de vídeo. Diferenças pequenas de mAP (como os 0,02 entre `s_640` e `n_960`) estão dentro
  do ruído esperado, e as classes de ação têm de 8 a 18 instâncias no teste.
- **Ações:** raras e confundidas com `player`; `player-layup-dunk` não pôde ser avaliada.
- **Identidade ao longo do tempo:** muitos IDs por jogador (oclusões e caixas duplicadas na mesma pessoa) e números
  iguais nos dois times disputando o mesmo número.
- **Regras sem gabarito:** a posse estável e a confirmação do toco foram avaliadas apenas visualmente e por contagem de
  eventos; não há gabarito de posse ou de toque na bola. A confirmação do toco depende da detecção da bola, que é a classe
  mais difícil (mAP50-95 de 0,46), então tocos verdadeiros também podem ser descartados.
- **Limiar do árbitro escolhido olhando o teste.** O correto seria escolhê-lo na validação; o resultado da seção 3.1.4 é,
  portanto, otimista.
- **Vídeo dos trechos de teste** montado com quadros amostrados (~10 por segundo no jogo real), e não com o vídeo original.

**Dificuldades encontradas na construção**

- **Ambiente.** O projeto foi desenvolvido no Windows, numa pasta do OneDrive com acento no caminho ("Visão
  Computacional"). `cv2.imread` e `cv2.VideoWriter` falham nesses caminhos, o que exigiu leitura por bytes
  (`np.fromfile` + `cv2.imdecode`) e gravação de vídeo em pasta temporária. A GPU de 4 GB limitou o tamanho dos modelos e
  do batch, e o treino do `yolo26s` levou 104 minutos.
- **Número invisível para o detector.** A primeira versão não encontrava nenhum número, e o OCR nunca era acionado. Foi
  preciso diagnosticar pela matriz de confusão e criar a cascata em duas etapas. A primeira hipótese (o número tem poucos
  pixels) era só parte da explicação, como mostraram os experimentos.
- **Gabarito do número inexistente.** O dataset não informa qual é o número, então a acurácia da leitura só pôde ser
  medida depois de anotar 150 recortes manualmente.
- **Falta de vídeo contínuo.** O dataset tem só quadros amostrados. Foi necessário buscar um dataset acadêmico com vídeo
  contínuo e licença compatível (SportsMOT, 6,6 GB). O arquivo, empacotado em macOS, trazia arquivos ocultos `._*` que
  dobravam a contagem de quadros e quebravam a leitura das imagens.
- **Identidade instável no vídeo.** As primeiras versões mostravam números pulando entre jogadores, posse de bola
  "piscando" a cada drible e tocos em todo salto defensivo. Cada problema exigiu uma regra específica (número fixo por ID
  com votação em dois níveis, posse com histerese, toco confirmado pela bola), ajustada em várias rodadas.
- **Mudança de domínio.** Nos jogos do SportsMOT apareceram situações que não existem no treino: árbitros de camisa
  listrada, jogadoras, resolução 720p.

### 3.3 Conclusões

Com 654 imagens e uma GPU de 4 GB foi possível construir um pipeline que detecta jogadores, árbitros, bola e aro
(mAP50-95 de 0,60 no teste com o YOLO26s), generaliza a detecção de jogadores para jogos inéditos (precisão e recall de
0,93 a 0,96), identifica o número da camisa e mostra a jogada anotada em vídeo contínuo a ~15 quadros/s.

Respostas às perguntas da seção 1.3:

- **Desempenho com poucos dados:** o *fine-tuning* do YOLO26 funcionou bem para classes grandes e frequentes (jogador,
  árbitro, aro, acima de 0,7 de mAP50-95), mas não para as ações, que são raras e se confundem com o jogador comum.
- **Modelo maior ou resolução maior:** os dois melhoraram de 0,15 a 0,18 o mAP50-95. A resolução maior favoreceu bola e
  número; o modelo maior favoreceu as ações e teve o melhor resultado geral.
- **Número de ~25 px com 4 GB:** a detecção em duas etapas, sobre o recorte em resolução cheia, levou o recall de 0 para
  0,93 com um detector de 5 MB. A leitura continua sendo o elo fraco (46% por recorte) e depende da votação ao longo do
  vídeo.
- **Generalização:** a detecção de jogadores generalizou para outra liga, outro gênero e outra resolução; árbitros com
  uniforme diferente e a identidade dos jogadores, não.

O principal aprendizado foi que **objetos muito pequenos exigem tratamento específico**: com o modelo leve, a detecção em
duas etapas resolveu um problema que o detector sozinho não resolvia. Regras simples de domínio (no máximo 3 árbitros, um
dono da bola por vez) também eliminaram classes inteiras de erros. O gargalo que permanece é a **identidade ao longo do
tempo**, e não a detecção.

**Pontos de melhoria e trabalhos futuros**, em ordem de prioridade:

1. **Uma caixa por pessoa.** Eliminar a sobreposição entre caixas de classes diferentes na mesma pessoa (uma `player` e
   outra `player-in-possession`), por exemplo com o NMS agnóstico à classe (opção `nms_agnostico`, já implementada no
   pipeline mas não usada no vídeo entregue). Isso reduz os IDs duplicados e o revezamento da posse.
2. **Separar os times pela cor do uniforme** (agrupamento das cores do tronco dos jogadores), para que dois jogadores com
   o mesmo número em times diferentes não disputem o número.
3. **Reidentificação de jogadores** por aparência (cor, número, posição), para unir IDs fragmentados por oclusão.
4. **Classificador próprio de números** (0–99), treinado nos recortes da cascata no lugar do OCR genérico; o tutorial da
   Roboflow com dados do mesmo tipo relata 93% de acurácia com uma ResNet ajustada.
5. **Mais dados anotados de outros domínios** (NCAA, FIBA, árbitros de camisa listrada) e de ações, ou um modelo temporal
   que use vários quadros para classificar a ação.
6. **Avaliação quantitativa do rastreamento** com as identidades do gabarito do SportsMOT (métricas como IDF1 e HOTA) e
   escolha de todos os limiares na validação.
7. **Desempenho:** o pipeline roda a ~0,6 vez o tempo real; exportar o modelo (ONNX/TensorRT) ou usar uma GPU maior
   (como a do NPAD/UFRN) permitiria tempo real.

---

## Referências

1. Roboflow. *basketball-player-detection-3* (dataset). Roboflow Universe, licença CC BY 4.0.
   https://universe.roboflow.com/roboflow-jvuqo/basketball-player-detection-3-ycjdo
2. Cui, Y.; Zeng, C.; Zhao, X.; Yang, Y.; Wu, G.; Wang, L. *SportsMOT: A Large Multi-Object Tracking Dataset in Multiple
   Sports Scenes*. ICCV, 2023. Dataset: https://huggingface.co/datasets/MCG-NJU/SportsMOT (CC BY-NC 4.0).
3. Jocher, G.; Qiu, J.; Liu, M.; Lyu, S.; Akyon, F. C.; Kalfaoglu, M. E. *Ultralytics YOLO26: Unified Real-Time
   End-to-End Vision Models*. arXiv:2606.03748, 2026. Documentação: https://docs.ultralytics.com/models/yolo26/
4. Zhang, Y. et al. *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*. ECCV, 2022.
5. JaidedAI. *EasyOCR*. https://github.com/JaidedAI/EasyOCR
6. Baek, Y. et al. *Character Region Awareness for Text Detection (CRAFT)*. CVPR, 2019.
7. Shi, B.; Bai, X.; Yao, C. *An End-to-End Trainable Neural Network for Image-Based Sequence Recognition and Its
   Application to Scene Text Recognition (CRNN)*. IEEE TPAMI, 2017.
8. Roboflow Blog. *How to Detect, Track, and Identify Basketball Players with Computer Vision*.
   https://blog.roboflow.com/identify-basketball-players/
9. Maia, H. *Curso de Visão Computacional*, Capítulo 5. https://heltonmaia.com/computervision/chapters/ch5/ch5.html

---

## Apêndice A – Estrutura do repositório

```
├── README.md                  este texto (trabalho escrito)
├── requirements.txt
├── src/
│   ├── pipeline_basquete.py   pipeline de vídeo (detecção, filtros, rastreamento, OCR, votação, ações, desenho)
│   └── numero_cascata.py      dataset e inferência do detector de número em duas etapas
├── notebooks/
│   ├── 01_treino_yolo_basketball.ipynb      exploração do dataset e treino do baseline
│   ├── 03_avaliar_baseline.ipynb            avaliação por classe em validação e teste
│   ├── 04_experimentos.ipynb                yolo26s 640 e yolo26n 960
│   ├── 06_avaliar_ocr.ipynb                 anotação manual e acurácia do OCR
│   ├── 07_correcoes_numero_e_arbitro.ipynb  cascata do número e filtro de árbitros
│   ├── 08_video_final.ipynb                 vídeo com os trechos do teste
│   └── 09_video_continuo.ipynb              vídeo contínuo (SportsMOT) e teste de generalização
├── modelos/                   pesos finais (detector yolo26s e detector de número)
├── ocr/                       gabarito manual e resultado do OCR
├── relatorio/figuras/         figuras usadas neste texto
├── videos/saida/              vídeos de demonstração e resumos em CSV
├── docs/                      plano, verificação do dataset, ambiente Windows, guia dos notebooks
└── tests/test_logic.py        testes da lógica do pipeline
```

O dataset (`data/`), os recortes gerados (`data_numeros/`), os clipes do SportsMOT e as pastas de treino (`runs/`) não
vão para o repositório por causa do tamanho; o dataset pode ser baixado no Roboflow e os demais são recriados pelos
notebooks.

## Apêndice B – Como reproduzir

1. **Ambiente** (detalhes para Windows e GPU em [`docs/04_ambiente_windows.md`](docs/04_ambiente_windows.md)):
   ```powershell
   python -m venv C:\venvs\bball
   C:\venvs\bball\Scripts\Activate.ps1
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
   pip install -r requirements.txt
   ```
2. **Dataset:** baixar o [basketball-player-detection-3](https://universe.roboflow.com/roboflow-jvuqo/basketball-player-detection-3-ycjdo)
   no formato YOLO e extrair em `data/`. Para o notebook 09, baixar o `dataset/val.tar` do
   [SportsMOT](https://huggingface.co/datasets/MCG-NJU/SportsMOT) (6,59 GB) para a pasta `Downloads`.
3. **Notebooks**, nesta ordem (abrir pela pasta `notebooks/`): 01 → 03 → 04 → 07 → 06 → 08 → 09. O guia completo está em
   [`docs/05_como_rodar_os_notebooks.md`](docs/05_como_rodar_os_notebooks.md).
4. **Só a demonstração**, com os pesos já treinados:
   ```powershell
   python src/pipeline_basquete.py --weights modelos/detector_yolo26s_640.pt --pesos-numero modelos/numero_yolo26n_320.pt --video <clipe>.mp4 --out videos/saida/demo.mp4 --csv videos/saida/eventos.csv
   ```
